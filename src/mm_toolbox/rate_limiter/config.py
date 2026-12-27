"""Configuration structs and enums for the token-bucket rate limiter.

Provides ``RateLimiterConfig`` and its sub-configs for state thresholds,
burst handling, and sub-bucket strategies.
"""

from __future__ import annotations

from enum import StrEnum
from math import isfinite
from typing import Self

from msgspec import Struct

_I64_MAX = (1 << 63) - 1
_I64_MIN = -(1 << 63)
_MAX_WINDOW_S = _I64_MAX // 1000


class SubBucketStrategy(StrEnum):
    """How per-second buckets apply within the window."""

    DISABLED = "disabled"
    PER_SECOND = "per_second"


class RateLimitStateConfig(Struct):
    """State thresholds for warning and blocking."""

    is_enabled: bool
    warning_threshold: float
    block_threshold: float

    def __post_init__(self) -> None:
        """Validate that thresholds are in (0, 1) and ordered."""
        if not isinstance(self.is_enabled, bool):
            raise TypeError(
                f"is_enabled must be bool, got {type(self.is_enabled).__name__}"
            )
        if isinstance(self.warning_threshold, bool) or not isinstance(
            self.warning_threshold, (int, float)
        ):
            raise TypeError(
                "warning_threshold must be a real number, "
                f"got {type(self.warning_threshold).__name__}"
            )
        if isinstance(self.block_threshold, bool) or not isinstance(
            self.block_threshold, (int, float)
        ):
            raise TypeError(
                "block_threshold must be a real number, "
                f"got {type(self.block_threshold).__name__}"
            )
        if not isfinite(self.warning_threshold) or not (
            0.0 < self.warning_threshold < 1.0
        ):
            raise ValueError("warning_threshold must be in (0, 1)")
        if not isfinite(self.block_threshold) or not (0.0 < self.block_threshold < 1.0):
            raise ValueError("block_threshold must be in (0, 1)")
        if self.warning_threshold >= self.block_threshold:
            raise ValueError("warning_threshold must be less than block_threshold")

    @classmethod
    def default(cls) -> Self:
        """Return enabled thresholds: warn at 75%, block at 95%."""
        return cls(
            is_enabled=True,
            warning_threshold=0.75,
            block_threshold=0.95,
        )


class RateLimitBurstConfig(Struct):
    """Optional per-window burst budget, limiting request size and attempt count."""

    is_enabled: bool
    max_tokens: int
    max_burst_attempts: int

    def __post_init__(self) -> None:
        """Validate burst settings when enabled."""
        if not isinstance(self.is_enabled, bool):
            raise TypeError(
                f"is_enabled must be bool, got {type(self.is_enabled).__name__}"
            )
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise TypeError(
                f"max_tokens must be int, got {type(self.max_tokens).__name__}"
            )
        if isinstance(self.max_burst_attempts, bool) or not isinstance(
            self.max_burst_attempts, int
        ):
            raise TypeError(
                "max_burst_attempts must be int, "
                f"got {type(self.max_burst_attempts).__name__}"
            )
        if not (_I64_MIN <= self.max_tokens <= _I64_MAX):
            raise ValueError("max_tokens must fit within signed 64-bit integer range")
        if not (_I64_MIN <= self.max_burst_attempts <= _I64_MAX):
            raise ValueError(
                "max_burst_attempts must fit within signed 64-bit integer range"
            )
        if self.is_enabled:
            if self.max_tokens <= 0:
                raise ValueError(
                    "Invalid max_tokens; must be greater than 0 when burst handling is enabled"
                )
            if self.max_burst_attempts <= 0:
                raise ValueError(
                    "Invalid max_burst_attempts; must be greater than 0 when burst handling is enabled"
                )

    @classmethod
    def default(cls) -> Self:
        """Return disabled burst handling."""
        return cls(
            is_enabled=False,
            max_tokens=0,
            max_burst_attempts=0,
        )


class RateLimiterConfig(Struct):
    """Top-level limiter configuration with optional per-second buckets."""

    capacity: int
    window_s: int
    state_config: RateLimitStateConfig
    burst_config: RateLimitBurstConfig
    sub_bucket_strategy: SubBucketStrategy

    def __post_init__(self) -> None:
        """Validate core capacities, duration, and nested policy configs."""
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError(f"capacity must be int, got {type(self.capacity).__name__}")
        if isinstance(self.window_s, bool) or not isinstance(self.window_s, int):
            raise TypeError(f"window_s must be int, got {type(self.window_s).__name__}")
        if self.capacity <= 0:
            raise ValueError("Invalid capacity; must be greater than 0")
        if self.capacity > _I64_MAX:
            raise ValueError(
                f"Invalid capacity; must be <= {_I64_MAX} (signed 64-bit integer max)"
            )
        if self.window_s <= 0:
            raise ValueError("Invalid window_s; must be greater than 0")
        if self.window_s > _MAX_WINDOW_S:
            raise ValueError(
                f"Invalid window_s; must be <= {_MAX_WINDOW_S} to prevent millisecond overflow"
            )
        if not isinstance(self.state_config, RateLimitStateConfig):
            raise TypeError(
                "state_config must be RateLimitStateConfig, "
                f"got {type(self.state_config).__name__}"
            )
        if not isinstance(self.burst_config, RateLimitBurstConfig):
            raise TypeError(
                "burst_config must be RateLimitBurstConfig, "
                f"got {type(self.burst_config).__name__}"
            )
        if not isinstance(self.sub_bucket_strategy, SubBucketStrategy):
            raise TypeError(
                "sub_bucket_strategy must be SubBucketStrategy, "
                f"got {type(self.sub_bucket_strategy).__name__}"
            )
        RateLimitStateConfig.__post_init__(self.state_config)
        RateLimitBurstConfig.__post_init__(self.burst_config)

    @classmethod
    def default(cls, capacity: int, window_s: int) -> Self:
        """Return config with default state, burst settings, and per-second bucketing."""
        return cls(
            capacity=capacity,
            window_s=window_s,
            state_config=RateLimitStateConfig.default(),
            burst_config=RateLimitBurstConfig.default(),
            sub_bucket_strategy=SubBucketStrategy.PER_SECOND,
        )
