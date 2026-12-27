"""Layer 2 — Component tests for standard logger handler infrastructure.

Covers ``BaseLogHandler`` lifecycle (open/close), error handling (stderr +
custom callback), and concrete subclasses: ``FileLogHandler`` (creation,
append, multi-flush), ``DiscordLogHandler`` (webhook URL validation),
chunking, push delivery, and error handling), and
``TelegramLogHandler`` (config storage, chunking, push delivery, and
error handling).
"""

import asyncio
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from typing import cast
from unittest.mock import patch

import pytest

from mm_toolbox.time import time_monotonic_ns

from mm_toolbox.logging.standard.handlers import (
    BaseLogHandler,
    DiscordLogHandler,
    FileLogHandler,
    TelegramLogHandler,
)


class _FakeResponse:
    def __init__(self, status: int = 200, headers: dict[str, str] | None = None):
        self.status = status
        self.headers = headers or {}

    async def read(self) -> bytes:
        return b"{}"


class _FakeRequestContext:
    def __init__(self, response: _FakeResponse):
        self.response = response

    async def __aenter__(self) -> _FakeResponse:
        return self.response

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeClientSession:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.closed = False
        self.close_calls = 0
        self.request_loops: list[asyncio.AbstractEventLoop] = []
        self.close_loop: asyncio.AbstractEventLoop | None = None
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def post(self, url: str, **kwargs):
        self.request_loops.append(asyncio.get_running_loop())
        self.calls.append((url, kwargs))
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        return _FakeRequestContext(response)

    async def close(self) -> None:
        self.close_calls += 1
        self.close_loop = asyncio.get_running_loop()
        self.closed = True


class DummyPayloadHandler(BaseLogHandler):
    """A test-double handler that records every pushed buffer for assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.received: list[tuple[str, ...]] = []
        self.closed = False

    def push(self, buffer: list[str]) -> None:
        """Store the buffer so tests can inspect it later."""
        self.received.append(tuple(buffer))

    def close(self, timeout_s: float = 2.0) -> None:
        """Mark as closed and delegate to the base implementation."""
        self.closed = True
        super().close(timeout_s=timeout_s)


class TestBaseLogHandler:
    """Layer 1 — ``BaseLogHandler`` primitive lifecycle tests."""

    def test_open_sets_flag(self):
        """Given a fresh handler, ``open()`` sets the internal ``_is_open`` flag."""
        handler = DummyPayloadHandler()
        assert not handler._is_open
        handler.open()
        assert handler._is_open

    def test_close_sets_flag(self):
        """Given an open handler, ``close()`` clears ``_is_open`` and marks the handler closed."""
        handler = DummyPayloadHandler()
        handler.open()
        handler.close()
        assert handler.closed
        assert not handler._is_open

    def test_push_receives_buffer(self):
        """Given an open handler, ``push()`` delivers the exact buffer contents."""
        handler = DummyPayloadHandler()
        handler.open()
        handler.push(["msg1", "msg2"])
        assert handler.received == [("msg1", "msg2")]


class TestBaseLogHandlerErrorHandling:
    """Layer 2 — Error-handling behaviour of the base handler."""

    def test_handle_exception_writes_to_stderr(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        """Given no custom error handler, an exception is written to stderr with context."""
        handler = DummyPayloadHandler()
        exc = RuntimeError("test error")
        handler._handle_exception(exc, "push")

        captured = capsys.readouterr()
        assert "DummyPayloadHandler" in captured.err
        assert "push" in captured.err
        assert "test error" in captured.err

    def test_handle_exception_calls_custom_callback(self) -> None:
        """Given a custom error handler, it is invoked with the exception and context string."""
        handler = DummyPayloadHandler()
        called_with = []
        handler.set_error_handler(lambda exc, ctx: called_with.append((exc, ctx)))

        exc = ValueError("custom error")
        handler._handle_exception(exc, "flush")

        assert len(called_with) == 1
        assert called_with[0][0] is exc
        assert called_with[0][1] == "flush"

    def test_handle_exception_callback_failure_fallback(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        """Given a custom handler that itself raises, the original exception still reaches stderr."""
        handler = DummyPayloadHandler()
        handler.set_error_handler(
            lambda exc, ctx: (_ for _ in ()).throw(RuntimeError("callback fail"))
        )

        exc = ValueError("original error")
        handler._handle_exception(exc, "push")

        captured = capsys.readouterr()
        assert "DummyPayloadHandler" in captured.err
        assert "original error" in captured.err


class TestFileLogHandler:
    """Layer 2 — ``FileLogHandler`` concrete behaviour."""

    def test_file_handler_requires_txt_extension(self, tmp_path: Path) -> None:
        """Given a non-``.txt`` path, construction raises ValueError."""
        with pytest.raises(ValueError):
            FileLogHandler(str(tmp_path / "log.dat"))

    def test_file_handler_creates_file(self, tmp_path: Path) -> None:
        """Given ``create=True`` and a missing file, the file is created on ``open()``."""
        path = tmp_path / "created.txt"

        handler = FileLogHandler(str(path), create=True)
        try:
            handler.open()
            assert path.exists()
        finally:
            handler.close()

    def test_file_handler_create_false_missing_raises(self, tmp_path: Path) -> None:
        """Given ``create=False`` and a missing file, ``open()`` raises FileNotFoundError."""
        path = tmp_path / "missing.txt"
        handler = FileLogHandler(str(path), create=False)
        with pytest.raises(FileNotFoundError):
            handler.open()
        assert not handler._is_open
        assert handler._file is None
        assert not path.exists()

    def test_file_handler_create_true_never_truncates_existing_file(
        self, tmp_path: Path
    ) -> None:
        """Opening an existing file with ``create=True`` appends without any 'w' open."""
        path = tmp_path / "existing.txt"
        path.write_text("existing content\n", encoding="utf-8")

        orig_open = open
        modes_seen: list[str] = []

        def tracked_open(file, mode="r", *args, **kwargs):
            if str(file) == str(path):
                modes_seen.append(mode)
            return orig_open(file, mode, *args, **kwargs)

        handler = FileLogHandler(str(path), create=True)
        try:
            with patch("builtins.open", side_effect=tracked_open):
                handler.open()
                handler.push(["new line"])
        finally:
            handler.close()

        assert modes_seen == ["a"]
        assert path.read_text(encoding="utf-8").splitlines() == [
            "existing content",
            "new line",
        ]

    def test_file_handler_open_is_idempotent(self, tmp_path: Path) -> None:
        """Calling ``open()`` twice retains the same file handle without leaking an FD."""
        path = tmp_path / "idempotent.txt"
        handler = FileLogHandler(str(path), create=True)
        orig_open = open
        try:
            with patch("builtins.open", wraps=orig_open) as mock_open:
                handler.open()
                first_handle = handler._file
                handler.open()
                assert handler._file is first_handle
                assert mock_open.call_count == 1
        finally:
            handler.close()

    def test_file_handler_push_on_unopened_or_closed_raises(
        self, tmp_path: Path
    ) -> None:
        """Pushing non-empty logs before open or after close raises RuntimeError."""
        path = tmp_path / "lifecycle.txt"
        handler = FileLogHandler(str(path), create=True)
        with pytest.raises(RuntimeError, match="not open"):
            handler.push(["before open"])

        handler.open()
        handler.push(["while open"])
        handler.close()

        with pytest.raises(RuntimeError, match="closed"):
            handler.push(["after close"])
        assert path.read_text(encoding="utf-8").splitlines() == ["while open"]

    def test_file_handler_utf8_under_lc_all_c(self, tmp_path: Path) -> None:
        """UTF-8 log messages write cleanly even under ``LC_ALL=C``."""
        path = tmp_path / "utf8.txt"
        script = (
            "import sys\n"
            "from mm_toolbox.logging.standard.handlers import FileLogHandler\n"
            "h = FileLogHandler(sys.argv[1], create=True)\n"
            "try:\n"
            "    h.open()\n"
            "    h.push(['caf\\u00e9 \\u65e5\\u672c\\u8a9e \\U0001f680'])\n"
            "finally:\n"
            "    h.close()\n"
        )
        env = dict(os.environ)
        env["LC_ALL"] = "C"
        env["LANG"] = "C"
        env["PYTHONUTF8"] = "0"
        env["PYTHONCOERCECLOCALE"] = "0"
        result = subprocess.run(
            [sys.executable, "-c", script, str(path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert not result.stderr
        assert path.read_text(encoding="utf-8").splitlines() == ["café 日本語 🚀"]

    def test_file_handler_appends_to_file(self, tmp_path: Path) -> None:
        """Given an existing file with content, new logs are appended without truncation."""
        path = tmp_path / "append.txt"
        path.write_text("existing line\n", encoding="utf-8")

        handler = FileLogHandler(str(path))
        try:
            handler.open()
            handler.push(["msg1", "msg2"])
        finally:
            handler.close()

        content = path.read_text(encoding="utf-8")
        assert "existing line" in content
        assert "msg1" in content
        assert "msg2" in content

    def test_file_handler_multiple_flushes(self, tmp_path: Path) -> None:
        """Given multiple ``push()`` calls, each batch appears as a separate line."""
        path = tmp_path / "multi.txt"
        path.touch()

        handler = FileLogHandler(str(path))
        try:
            handler.open()
            handler.push(["batch1"])
            handler.push(["batch2", "batch3"])
        finally:
            handler.close()

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert lines == ["batch1", "batch2", "batch3"]

    def test_file_handler_open_close_lifecycle(self, tmp_path: Path) -> None:
        """Given a handler, ``open()`` acquires the file handle and ``close()`` releases it."""
        path = tmp_path / "open_close.txt"
        path.touch()

        handler = FileLogHandler(str(path))
        assert not handler._is_open
        try:
            handler.open()
            assert handler._is_open
            assert handler._file is not None
        finally:
            handler.close()
        assert not handler._is_open
        assert handler._file is None


class TestDiscordLogHandler:
    """Layer 1 — ``DiscordLogHandler`` primitive validation tests."""

    def test_discord_validates_webhook_url(self) -> None:
        """Given an invalid or non-Discord URL, construction raises ValueError without echoing secrets."""
        with pytest.raises(ValueError) as exc_info:
            DiscordLogHandler(
                "http://discord.com/api/webhooks/12345/SUPER_SECRET_TOKEN"
            )
        assert "SUPER_SECRET_TOKEN" not in str(exc_info.value)

        with pytest.raises(ValueError):
            DiscordLogHandler("https://example.com/webhook")

        with pytest.raises(ValueError):
            DiscordLogHandler("not-a-url")

        with pytest.raises(ValueError):
            DiscordLogHandler("https://discord.com/api/webhooks/")

        handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        assert handler.url == "https://discord.com/api/webhooks/123/abc"


class TestDiscordChunking:
    """Layer 1 — ``DiscordLogHandler._chunk_messages`` primitive tests."""

    @pytest.fixture
    def discord_handler(self):
        """Return a configured DiscordLogHandler.

        Returns:
            DiscordLogHandler: Handler instance for chunking tests.
        """
        return DiscordLogHandler("https://discord.com/api/webhooks/123/abc")

    def test_chunk_empty_input(self, discord_handler):
        """Given an empty list, ``_chunk_messages`` returns an empty list."""
        chunks = discord_handler._chunk_messages([], max_chars=2000)
        assert chunks == []

    def test_chunk_single_message(self, discord_handler):
        """Given a single message, it is returned as one chunk."""
        chunks = discord_handler._chunk_messages(["hello"], max_chars=2000)
        assert chunks == ["hello"]

    def test_chunk_exact_boundary(self, discord_handler):
        """Given messages that exactly fit the limit, they form a single chunk."""
        msg1 = "a" * 999
        msg2 = "b" * 1000
        # 999 + 1 (newline) + 1000 = 2000
        chunks = discord_handler._chunk_messages([msg1, msg2], max_chars=2000)
        assert len(chunks) == 1
        assert chunks[0] == f"{msg1}\n{msg2}"

    def test_chunk_boundary_plus_one(self, discord_handler):
        """Given messages that exceed the limit by one char, they split into two chunks."""
        msg1 = "a" * 999
        msg2 = "b" * 1001
        # 999 + 1 + 1001 = 2001 > 2000
        chunks = discord_handler._chunk_messages([msg1, msg2], max_chars=2000)
        assert len(chunks) == 2
        assert chunks[0] == msg1
        assert chunks[1] == msg2

    def test_chunk_multi_chunk(self, discord_handler):
        """Given many messages, they are grouped into multiple chunks."""
        messages = [f"message_number_{i}_with_some_padding" for i in range(100)]
        chunks = discord_handler._chunk_messages(messages, max_chars=2000)
        assert len(chunks) > 1
        # Reconstruct and verify all messages are preserved
        reconstructed = []
        for chunk in chunks:
            reconstructed.extend(chunk.split("\n"))
        assert reconstructed == messages

    def test_chunk_single_message_over_max(self, discord_handler):
        """Given a single message exceeding max_chars, it is split safely."""
        msg = "x" * 3000
        chunks = discord_handler._chunk_messages([msg], max_chars=2000)
        assert [len(chunk) for chunk in chunks] == [2000, 1000]


class TestDiscordPush:
    """Layer 2 — bounded, async-safe Discord delivery tests."""

    def test_push_success(self, capsys):
        session = _FakeClientSession([_FakeResponse()])
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
            handler.open()
            handler.push(["test message"])
            handler.close()

        assert len(session.calls) == 1
        assert json.loads(cast(bytes, session.calls[0][1]["data"])) == {
            "content": "test message"
        }
        assert "Discord webhook returned" not in capsys.readouterr().err

    def test_push_retries_429_then_delivers(self):
        session = _FakeClientSession(
            [
                _FakeResponse(429, {"Retry-After": "0"}),
                _FakeResponse(),
            ]
        )
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
            handler.push(["test message"])
            handler.close()
        assert len(session.calls) == 2

    def test_push_http_error_retries_are_bounded_and_observable(self):
        session = _FakeClientSession([_FakeResponse(500) for _ in range(3)])
        errors = []
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
            handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
            handler.push(["test message"])
            handler.close()

        assert len(session.calls) == 3
        assert isinstance(errors[0][0], RuntimeError)
        assert "returned 500" in str(errors[0][0])
        assert errors[0][1] == "remote delivery"

    @pytest.mark.asyncio
    async def test_push_from_running_event_loop_is_nonblocking(self):
        session = _FakeClientSession([_FakeResponse()])
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
            handler.open()
            started = time_monotonic_ns() / 1e9
            handler.push(["async-loop message"])
            elapsed = (time_monotonic_ns() / 1e9) - started
            assert elapsed < 0.1
            handler.close()
        assert len(session.calls) == 1

    def test_delivery_queue_is_bounded(self, monkeypatch):
        handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        handler._delivery_queue = queue.Queue(maxsize=1)
        started = threading.Event()
        release = threading.Event()
        errors = []

        async def blocked_delivery(item):
            started.set()
            await asyncio.to_thread(release.wait)

        monkeypatch.setattr(handler, "_deliver_chunk", blocked_delivery)
        monkeypatch.setattr(
            handler,
            "_chunk_messages",
            lambda messages, max_chars: ["one", "two", "three"],
        )
        handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
        try:
            handler.push(["batch"])
            assert started.wait(1.0)
            assert any(isinstance(exc, OverflowError) for exc, _ in errors)
        finally:
            release.set()
            handler.close()


class TestTelegramLogHandler:
    """Layer 1 — ``TelegramLogHandler`` primitive storage and validation tests."""

    def test_telegram_stores_config(self) -> None:
        """Given a token and chat ID, both are retained and the URL contains the token."""
        handler = TelegramLogHandler("my-token", "my-chat-id")
        assert handler.chat_id == "my-chat-id"
        assert "my-token" in handler.url

    @pytest.mark.parametrize(
        "bad_token",
        ["", "   ", "token with space", "token\nnewline", "token/slash", "tok\ttab"],
    )
    def test_telegram_rejects_invalid_bot_token(self, bad_token: str) -> None:
        """Invalid bot tokens are rejected without echoing the token value."""
        with pytest.raises(ValueError) as exc_info:
            TelegramLogHandler(bad_token, "valid-chat")
        if bad_token.strip():
            assert bad_token not in str(exc_info.value)

    @pytest.mark.parametrize("bad_chat_id", ["", "   ", "\t\n"])
    def test_telegram_rejects_invalid_chat_id(self, bad_chat_id: str) -> None:
        """Empty or whitespace-only chat IDs are rejected."""
        with pytest.raises(ValueError):
            TelegramLogHandler("valid-token", bad_chat_id)


class TestTelegramChunking:
    """Layer 1 — ``TelegramLogHandler._chunk_messages`` primitive tests."""

    @pytest.fixture
    def telegram_handler(self):
        """Return a configured TelegramLogHandler.

        Returns:
            TelegramLogHandler: Handler instance for chunking tests.
        """
        return TelegramLogHandler("my-token", "my-chat-id")

    def test_chunk_empty_input(self, telegram_handler):
        """Given an empty list, ``_chunk_messages`` returns an empty list."""
        chunks = telegram_handler._chunk_messages([], max_chars=4096)
        assert chunks == []

    def test_chunk_single_message(self, telegram_handler):
        """Given a single message, it is returned as one chunk."""
        chunks = telegram_handler._chunk_messages(["hello"], max_chars=4096)
        assert chunks == ["hello"]

    def test_chunk_exact_boundary(self, telegram_handler):
        """Given messages that exactly fit the limit, they form a single chunk."""
        msg1 = "a" * 2047
        msg2 = "b" * 2048
        # 2047 + 1 + 2048 = 4096
        chunks = telegram_handler._chunk_messages([msg1, msg2], max_chars=4096)
        assert len(chunks) == 1
        assert chunks[0] == f"{msg1}\n{msg2}"

    def test_chunk_boundary_plus_one(self, telegram_handler):
        """Given messages that exceed the limit by one char, they split into two chunks."""
        msg1 = "a" * 2047
        msg2 = "b" * 2049
        # 2047 + 1 + 2049 = 4097 > 4096
        chunks = telegram_handler._chunk_messages([msg1, msg2], max_chars=4096)
        assert len(chunks) == 2
        assert chunks[0] == msg1
        assert chunks[1] == msg2

    def test_chunk_multi_chunk(self, telegram_handler):
        """Given many messages, they are grouped into multiple chunks."""
        messages = [f"message_number_{i}_with_some_padding" for i in range(200)]
        chunks = telegram_handler._chunk_messages(messages, max_chars=4096)
        assert len(chunks) > 1
        reconstructed = []
        for chunk in chunks:
            reconstructed.extend(chunk.split("\n"))
        assert reconstructed == messages

    def test_chunk_single_message_over_max(self, telegram_handler):
        """Given a single message exceeding max_chars, it is split safely."""
        msg = "x" * 5000
        chunks = telegram_handler._chunk_messages([msg], max_chars=4096)
        assert [len(chunk) for chunk in chunks] == [4096, 904]


class TestTelegramPush:
    """Layer 2 — bounded Telegram delivery and request errors."""

    def test_push_success_and_multiple_logs(self):
        session = _FakeClientSession([_FakeResponse(), _FakeResponse()])
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = TelegramLogHandler("my-token", "my-chat-id")
            handler.open()
            handler.push(["msg1", "msg2"])
            handler.close()

        assert [
            json.loads(cast(bytes, call[1]["data"]))["text"] for call in session.calls
        ] == ["msg1\nmsg2"]
        assert all(
            json.loads(cast(bytes, call[1]["data"]))["chat_id"] == "my-chat-id"
            for call in session.calls
        )

    def test_push_http_error_retries_are_bounded_and_observable(self):
        session = _FakeClientSession([_FakeResponse(500) for _ in range(3)])
        errors = []
        with patch(
            "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
            return_value=session,
        ):
            handler = TelegramLogHandler("my-token", "my-chat-id")
            handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
            handler.push(["test message"])
            handler.close(timeout_s=4.0)

        assert len(session.calls) == 3
        assert "returned 500" in str(errors[0][0])
        assert errors[0][1] == "remote delivery"


class _Standard(BaseLogHandler):
    def push(self, buffer):
        pass


def test_standard_immediate_close_drains_every_queued_delivery():
    handler = _Standard()
    delivered = []

    async def deliver(item):
        delivered.append(item)

    for item in range(20):
        assert handler._enqueue_delivery(item, deliver)
    handler.close()
    assert delivered == list(range(20))
    assert handler._delivery_thread is not None
    assert not handler._delivery_thread.is_alive()


def test_standard_close_has_one_deadline_and_reports_queued_loss():
    handler = _Standard()
    errors = []
    entered = threading.Event()
    cancelled = threading.Event()
    discarded = threading.Event()
    release_discard_callback = threading.Event()

    def on_error(error, context):
        errors.append(error)
        if "discarded" in str(error):
            discarded.set()
            release_discard_callback.wait(timeout=2.0)

    handler.set_error_handler(on_error)

    async def never(item):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    for item in range(20):
        handler._enqueue_delivery(item, never)
    assert entered.wait(timeout=1)
    thread = handler._delivery_thread
    assert thread is not None
    original_join = thread.join
    clock_reads = 0

    def monotonic_at_deadline():
        nonlocal clock_reads
        clock_reads += 1
        return 10.0 if clock_reads == 1 else 10.1

    with (
        patch(
            "mm_toolbox.logging.standard.handlers.base.time_monotonic_ns",
            new=lambda: int(monotonic_at_deadline() * 1e9),
        ),
        patch.object(thread, "join", wraps=original_join) as thread_join,
    ):
        try:
            handler.close(timeout_s=0.1)
            assert thread_join.call_args.kwargs["timeout"] == pytest.approx(0.0)
            assert cancelled.wait(timeout=2.0)
            assert discarded.wait(timeout=2.0)
        finally:
            release_discard_callback.set()
            original_join(timeout=2.0)

    assert handler._delivery_thread is not None
    assert not handler._delivery_thread.is_alive()
    assert errors
    assert any("discarded" in str(error) for error in errors)
    assert handler._delivery_queue.empty()
    assert cancelled.is_set()


@pytest.mark.parametrize("service", ["discord", "telegram"])
def test_remote_session_reused_until_close_and_recreated_on_reopen(service):
    sessions: list[_FakeClientSession] = []
    owner_loops: list[asyncio.AbstractEventLoop] = []

    def create_session(**kwargs):
        owner_loops.append(asyncio.get_running_loop())
        session = _FakeClientSession([_FakeResponse(), _FakeResponse()])
        sessions.append(session)
        return session

    handler = (
        DiscordLogHandler("https://discord.com/api/webhooks/test")
        if service == "discord"
        else TelegramLogHandler("token", "chat")
    )
    with patch(
        "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
        side_effect=create_session,
    ) as factory:
        for cycle in range(2):
            handler.open()
            handler.push([f"{cycle}:first"])
            handler.push([f"{cycle}:second"])
            handler.close(timeout_s=3.0)
            handler.close()
            assert factory.call_count == cycle + 1
            session = sessions[cycle]
            assert len(session.calls) == 2
            assert session.request_loops == [owner_loops[cycle]] * 2
            assert session.close_loop is owner_loops[cycle]
            assert session.closed
            assert session.close_calls == 1
            assert handler._http_session is None
            assert owner_loops[cycle].is_closed()
    assert owner_loops[0] is not owner_loops[1]


def test_remote_session_closed_after_delivery_deadline():
    entered = threading.Event()

    class StalledResponse(_FakeResponse):
        async def read(self) -> bytes:
            entered.set()
            await asyncio.Future()
            return b""

    session = _FakeClientSession([StalledResponse(status=500)])
    handler = DiscordLogHandler("https://discord.com/api/webhooks/test")
    errors: list[BaseException] = []
    handler.set_error_handler(lambda exc, context: errors.append(exc))
    with patch(
        "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
        return_value=session,
    ):
        handler.push(["blocked"])
        assert entered.wait(1.0)
        thread = handler._delivery_thread
        assert thread is not None
        try:
            handler.close(timeout_s=0.05)
        finally:
            thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert session.closed
    assert session.close_calls == 1
    assert session.close_loop is session.request_loops[0]
    assert session.close_loop.is_closed()
    assert handler._http_session is None
    assert any(isinstance(exc, TimeoutError) for exc in errors)


def test_remote_session_close_error_does_not_leave_loop_open():
    class BrokenCloseSession(_FakeClientSession):
        async def close(self) -> None:
            await super().close()
            raise OSError("injected session close failure")

    session = BrokenCloseSession([_FakeResponse()])
    handler = DiscordLogHandler("https://discord.com/api/webhooks/test")
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, context: errors.append((exc, context)))
    with patch(
        "mm_toolbox.logging.standard.handlers.base.aiohttp.ClientSession",
        return_value=session,
    ):
        handler.push(["message"])
        handler.close()
        handler.close()
    assert len(session.calls) == 1
    assert session.close_calls == 1
    assert session.close_loop is not None
    assert session.close_loop.is_closed()
    assert handler._http_session is None
    assert len(errors) == 1
    assert str(errors[0][0]) == "injected session close failure"
    assert errors[0][1] == "session close"


def test_close_with_zero_remaining_reports_timeout_error():
    """An in-flight delivery cancelled with remaining == 0 still reports TimeoutError."""
    handler = _Standard()
    entered = threading.Event()
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))

    async def blocked(item):
        entered.set()
        await asyncio.Future()

    try:
        assert handler._enqueue_delivery("item", blocked)
        assert entered.wait(1.0)
        handler.close(timeout_s=0.0)
        if handler._delivery_thread is not None:
            handler._delivery_thread.join(timeout=2.0)
    finally:
        if handler._delivery_thread is not None and handler._delivery_thread.is_alive():
            handler._delivery_thread.join(timeout=2.0)

    assert any(
        isinstance(exc, TimeoutError)
        and "exceeded handler close deadline" in str(exc)
        and ctx == "close"
        for exc, ctx in errors
    )


def test_idle_close_wakes_immediately_without_spurious_timeout():
    """Closing an idle delivery worker with a short timeout does not wait 10ms or error."""
    handler = _Standard()
    delivered = threading.Event()
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))

    async def deliver(item):
        delivered.set()

    try:
        assert handler._enqueue_delivery("ping", deliver)
        assert delivered.wait(1.0)
        # Allow the worker to enter the idle wait branch cleanly
        started = time_monotonic_ns() / 1e9
        handler.close(timeout_s=0.005)
        elapsed = (time_monotonic_ns() / 1e9) - started
    finally:
        if handler._delivery_thread is not None and handler._delivery_thread.is_alive():
            handler._delivery_thread.join(timeout=2.0)

    assert elapsed < 0.1
    assert handler._delivery_thread is not None
    assert not handler._delivery_thread.is_alive()
    assert not errors


def test_close_during_delivery_loop_startup_race():
    """Calling close() before loop.run_until_complete starts still wakes shutdown_event."""
    handler = _Standard()
    before_run = threading.Event()
    release_run = threading.Event()
    entered = threading.Event()
    cancelled = threading.Event()
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))

    orig_new_event_loop = asyncio.new_event_loop

    def wrapped_new_event_loop():
        loop = orig_new_event_loop()
        orig_run = loop.run_until_complete

        def paused_run(coro):
            # Only pause on the first run_until_complete (_consume_deliveries),
            # after _delivery_loop has registered the loop under _delivery_lock
            # but while loop.is_running() is still False.
            if not before_run.is_set():
                before_run.set()
                release_run.wait(timeout=2.0)
            return orig_run(coro)

        loop.run_until_complete = paused_run  # ty: ignore[invalid-assignment]
        return loop

    async def stalled(item):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    with patch(
        "mm_toolbox.logging.standard.handlers.base.asyncio.new_event_loop",
        side_effect=wrapped_new_event_loop,
    ):
        assert handler._enqueue_delivery("stalled", stalled)
        assert before_run.wait(timeout=2.0)
        close_done = threading.Event()

        def do_close():
            handler.close(timeout_s=0.05)
            close_done.set()

        closer = threading.Thread(target=do_close)
        closer.start()
        try:
            deadline = (time_monotonic_ns() / 1e9) + 2.0
            while (
                not handler._delivery_stop.is_set()
                and (time_monotonic_ns() / 1e9) < deadline
            ):
                pass
            assert handler._delivery_stop.is_set()
            release_run.set()
            closer.join(timeout=2.0)
        finally:
            release_run.set()
            closer.join(timeout=2.0)
            if handler._delivery_thread is not None:
                handler._delivery_thread.join(timeout=1.0)

    assert close_done.is_set()
    assert entered.is_set()
    assert cancelled.is_set()
    assert handler._delivery_thread is not None
    assert not handler._delivery_thread.is_alive()
