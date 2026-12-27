"""Delivery policy shared by standard and advanced logging handlers."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from datetime import timezone
from email.utils import parsedate_to_datetime
import math
import re
from typing import Final, Protocol

import aiohttp
import msgspec

from mm_toolbox.rate_limiter import (
    RateLimiter,
    RateLimiterConfig,
    RateLimitBurstConfig,
    RateLimitStateConfig,
    SubBucketStrategy,
)
from mm_toolbox.time import time_monotonic_ns, time_ns

DELIVERY_BUDGET_S: Final = 10.0
HTTP_TIMEOUT_S: Final = 3.0
SHUTDOWN_TIMEOUT_S: Final = 2.0
CLEANUP_TIMEOUT_S: Final = 0.25
MAX_PENDING_DELIVERIES: Final = 256
MAX_ATTEMPTS: Final = 3
MAX_ERROR_BODY_BYTES: Final = 65536
DISCORD_CHUNK_CHARS: Final = 1800
TELEGRAM_CHUNK_CHARS: Final = 3500

_DISCORD_WEBHOOK_TOKEN_RE = re.compile(r"(/webhooks/[^/\s?#\"'<>)]+/)([^/\s?#\"'<>)]+)")
_TELEGRAM_PATH_TOKEN_RE = re.compile(r"(/bot)([^/\s?#\"'<>)]+)")
_TELEGRAM_INLINE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(bot)([0-9]+:[A-Za-z0-9_-]+)")


def redact_secrets(text: str) -> str:
    """Redact Discord webhook tokens and Telegram bot tokens from error text."""
    redacted = _DISCORD_WEBHOOK_TOKEN_RE.sub(r"\1[REDACTED]", text)
    redacted = _TELEGRAM_PATH_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _TELEGRAM_INLINE_TOKEN_RE.sub(r"\1[REDACTED]", redacted)
    return redacted


def _extract_url_secrets(url: str) -> tuple[str, ...]:
    secrets: list[str] = []
    for pattern in (_DISCORD_WEBHOOK_TOKEN_RE, _TELEGRAM_PATH_TOKEN_RE):
        for match in pattern.finditer(url):
            token = match.group(2)
            if token:
                secrets.append(token)
    return tuple(secrets)


def _redact_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    redacted = redact_secrets(text)
    for secret in extra_secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


def _sanitize_client_error(
    exc: aiohttp.ClientError, extra_secrets: tuple[str, ...] = ()
) -> tuple[aiohttp.ClientError, bool]:
    """Return a secret-redacted ClientError and whether it was replaced."""
    raw = str(exc)
    redacted = _redact_text(raw, extra_secrets)
    cause_dirty = exc.__cause__ is not None and _redact_text(
        str(exc.__cause__), extra_secrets
    ) != str(exc.__cause__)
    context_dirty = exc.__context__ is not None and _redact_text(
        str(exc.__context__), extra_secrets
    ) != str(exc.__context__)
    if redacted == raw and not cause_dirty and not context_dirty:
        return exc, False
    return aiohttp.ClientError(redacted), True


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    """Look up an HTTP header case-insensitively."""
    value = headers.get(name)
    if value is not None:
        return value
    lower = name.lower()
    for key, val in headers.items():
        if key.lower() == lower:
            return val
    return None


async def _read_bounded_body(
    response: HTTPResponse, max_bytes: int = MAX_ERROR_BODY_BYTES
) -> bytes:
    """Read at most ``max_bytes`` from an error response body."""
    content = getattr(response, "content", None)
    if isinstance(content, aiohttp.StreamReader):
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            chunk = await content.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
    body = await response.read()
    return body[:max_bytes]


class HTTPResponse(Protocol):
    @property
    def status(self) -> int: ...
    @property
    def headers(self) -> Mapping[str, str]: ...
    async def read(self) -> bytes: ...


class HTTPSession(Protocol):
    @property
    def closed(self) -> bool: ...
    def post(
        self, url: str, *, headers: dict[str, str], data: bytes
    ) -> AbstractAsyncContextManager[HTTPResponse]: ...
    async def close(self) -> None: ...


def make_rate_limiter(capacity: int, window_s: int) -> RateLimiter:
    """Use the full fixed-window allowance without warning/burst policies.

    Handlers consume only on their owned event loop. A synchronous reservation
    has no suspension point, so competing coroutines cannot spend the same slot.
    """
    return RateLimiter(
        RateLimiterConfig(
            capacity=capacity,
            window_s=window_s,
            state_config=RateLimitStateConfig(False, 0.75, 0.95),
            burst_config=RateLimitBurstConfig.default(),
            sub_bucket_strategy=SubBucketStrategy.DISABLED,
        )
    )


def chunk_messages(messages: Iterable[str], max_chars: int) -> list[str]:
    """Pack lines in order, splitting long messages without dropping characters."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for message in messages:
        for start in range(0, max(1, len(message)), max_chars):
            piece = message[start : start + max_chars]
            if current and current_len + 1 + len(piece) > max_chars:
                if (packed := "\n".join(current)) and packed.strip():
                    chunks.append(packed)
                current = []
                current_len = 0
            current_len += (1 if current else 0) + len(piece)
            current.append(piece)
    if current:
        if (packed := "\n".join(current)) and packed.strip():
            chunks.append(packed)
    return chunks


def _nonnegative_seconds(value: object) -> float | None:
    # Decode protocol data at this boundary; application types are checked by ty.
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        try:
            seconds = float(value)
        except (ValueError, OverflowError):
            return None
        if math.isfinite(seconds):
            return max(0.0, seconds)
    return None


def retry_after_seconds(value: str | None, body: bytes = b"") -> float | None:
    """Parse seconds or HTTP dates, retaining subsecond wall-clock precision."""
    if value:
        seconds = _nonnegative_seconds(value)
        if seconds is not None:
            return seconds
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            retry_at_ns = int(parsed.timestamp()) * 1_000_000_000
            return max(0.0, (retry_at_ns - time_ns()) / 1e9)
        except (TypeError, ValueError, OverflowError):
            pass
    try:
        payload = msgspec.json.decode(body)
    except msgspec.DecodeError:
        return None
    if isinstance(payload, dict):
        top_level = _nonnegative_seconds(payload.get("retry_after"))
        if top_level is not None:
            return top_level
        parameters = payload.get("parameters")
        if isinstance(parameters, dict):
            return _nonnegative_seconds(parameters.get("retry_after"))
    return None


async def post_json_with_retries(
    session: HTTPSession,
    url: str,
    payload: Mapping[str, object],
    *,
    headers: dict[str, str],
    limiter: RateLimiter | None,
    service: str,
) -> None:
    """Deliver within one budget, including rate waits, requests and backoff."""
    encoded = msgspec.json.encode(payload)
    extra_secrets = _extract_url_secrets(url)
    deadline = time_monotonic_ns() + int(DELIVERY_BUDGET_S * 1e9)
    for attempt in range(MAX_ATTEMPTS):
        remaining = (deadline - time_monotonic_ns()) / 1e9
        if remaining <= 0:
            raise TimeoutError(
                f"{service} delivery exceeded its {DELIVERY_BUDGET_S:g}-second budget"
            )
        error_sanitized = False
        try:
            async with asyncio.timeout(remaining):
                if limiter is not None:
                    while not limiter.try_consume().allowed:
                        await asyncio.sleep(0.01)
                async with session.post(url, headers=headers, data=encoded) as response:
                    if 200 <= response.status < 300:
                        return
                    body = await _read_bounded_body(response)
                    error: BaseException = RuntimeError(
                        f"{service} returned {response.status}"
                    )
                    retryable = response.status == 429 or 500 <= response.status < 600
                    retry_after = retry_after_seconds(
                        _get_header_ci(response.headers, "Retry-After"), body
                    )
        except aiohttp.ClientError as exc:
            error, error_sanitized = _sanitize_client_error(exc, extra_secrets)
            retryable = True
            retry_after = None
        except (TimeoutError, OSError) as exc:
            error = exc
            retryable = True
            retry_after = None
        if not retryable or attempt == MAX_ATTEMPTS - 1:
            if isinstance(error, TimeoutError):
                if (deadline - time_monotonic_ns()) <= 0:
                    raise TimeoutError(
                        f"{service} delivery exceeded its {DELIVERY_BUDGET_S:g}-second budget"
                    ) from None
                if not str(error):
                    raise TimeoutError(f"{service} delivery timed out") from None
            if error_sanitized:
                raise error from None
            raise error
        remaining = (deadline - time_monotonic_ns()) / 1e9
        delay = retry_after if retry_after is not None else 0.1 * (2**attempt)
        if delay >= remaining:
            if retry_after is not None:
                raise RuntimeError(
                    f"{service} Retry-After of {delay:.3f}s exceeds the remaining delivery budget"
                ) from (None if error_sanitized else error)
            raise TimeoutError(
                f"{service} delivery exceeded its {DELIVERY_BUDGET_S:g}-second budget"
            ) from (None if error_sanitized else error)
        await asyncio.sleep(delay)
