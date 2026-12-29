"""Layer 2 — Component tests for advanced logger handlers.

Covers ``BaseLogHandler`` abstract enforcement, lazy initialisation (JSON
encoder, HTTP session, event loop), future lifecycle and trimming, error
handling, thread-safe event-loop access, and concrete subclasses:
``FileLogHandler`` (creation, append, permission errors, disk-full handling),
``DiscordLogHandler`` (chunking, rate limiting, POST payload), and
``TelegramLogHandler`` (chunking, per-message POST). The shared remote-delivery contract covers pacing and retries.
"""

import asyncio
import gc
import json
import os
from pathlib import Path
import threading
import weakref
from concurrent.futures import Future
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from mm_toolbox.logging._remote import MAX_PENDING_DELIVERIES
from mm_toolbox.logging.advanced.config import LoggerConfig
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.handlers.discord import DiscordLogHandler
from mm_toolbox.logging.advanced.handlers.file import FileLogHandler
from mm_toolbox.logging.advanced.handlers.telegram import TelegramLogHandler
from mm_toolbox.logging.advanced.pylog import PyLog, PyLogLevel


def _request_context(status: int = 200, headers: dict[str, str] | None = None):
    response = MagicMock()
    response.status = status
    response.headers = headers or {}
    response.read = AsyncMock(return_value=b"{}")
    request = MagicMock()
    request.__aenter__ = AsyncMock(return_value=response)
    request.__aexit__ = AsyncMock(return_value=False)
    return request


async def _wait_for_handler(handler: BaseLogHandler) -> None:
    futures = list(handler._futures)
    await asyncio.wait_for(
        asyncio.gather(*(asyncio.wrap_future(fut) for fut in futures)), timeout=2.0
    )


class TestBaseLogHandler:
    """Layer 1 — ``BaseLogHandler`` primitive tests."""

    def test_abstract_push(self):
        """Given direct instantiation of the abstract base, ``TypeError`` is raised."""
        with pytest.raises(TypeError):
            BaseLogHandler()  # type: ignore[abstract]

    def test_format_log_requires_config(self, tmp_path: Path):
        """Given a handler without a primary config, ``format_log`` raises ``RuntimeError``."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            with pytest.raises(RuntimeError):
                handler.format_log(PyLog(1234567890, b"name", PyLogLevel.INFO, b"msg"))
        finally:
            handler.close()

    def test_format_log_accepts_memoryview_fields(self, tmp_path: Path):
        """Given ``memoryview`` name and message fields, formatting succeeds."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            config = LoggerConfig(str_format="%(name)s %(message)s")
            handler.add_primary_config(config)
            log = PyLog(
                1234567890,
                memoryview(b"name"),
                PyLogLevel.INFO,
                memoryview(b"msg"),
            )
            assert handler.format_log(log) == "name msg"
        finally:
            handler.close()

    def test_lazy_encode_json(self, tmp_path: Path):
        """Given first use of ``encode_json``, the encoder is created lazily and works."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            assert handler._encode_json is None
            encoder = handler.encode_json
            assert callable(encoder)
            assert handler._encode_json is not None
            assert encoder({"test": 1}) == b'{"test":1}'
        finally:
            handler.close()

    def test_lazy_http_session(self, tmp_path: Path):
        """Given first use of ``http_session``, an ``aiohttp.ClientSession`` is created lazily."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            assert handler._http_session is None
            session = handler.http_session
            assert isinstance(session, aiohttp.ClientSession)
            assert handler._http_session is not None
        finally:
            handler.close()

    def test_lazy_ev_loop(self, tmp_path: Path):
        """Given first use of ``ev_loop``, an asyncio event loop is created lazily."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            assert handler._ev_loop is None
            loop = handler.ev_loop
            assert isinstance(loop, asyncio.AbstractEventLoop)
            assert handler._ev_loop is not None
        finally:
            handler.close()

    def test_ev_loop_after_close_raises_without_spawning_thread(self, tmp_path: Path):
        """Accessing ``ev_loop`` after ``close()`` raises RuntimeError without spawning a thread."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        handler.close()
        with pytest.raises(RuntimeError, match="handler is closed"):
            _ = handler.ev_loop
        assert handler._loop_thread is None

    def test_unclosed_handler_gc_stops_daemon_thread(self, tmp_path: Path):
        """Dropping an unclosed handler lets GC stop its daemon loop thread and close the session."""

        def spawn():
            h = FileLogHandler(str(tmp_path / "gc.txt"))
            loop = h.ev_loop
            session = h.http_session
            thread = h._loop_thread
            return weakref.ref(h), loop, session, thread

        ref, loop, session, thread = spawn()
        assert thread is not None
        gc.collect()
        assert ref() is None
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert loop.is_closed()
        assert session is not None and session.closed

    def test_close_called_from_on_error_does_not_deadlock(self, tmp_path: Path):
        """Calling ``handler.close()`` inside ``_on_error`` on the loop thread never deadlocks."""
        handler = FileLogHandler(str(tmp_path / "reentrant.txt"))
        callback_finished = threading.Event()
        stalled_started = threading.Event()

        async def stalled():
            stalled_started.set()
            await asyncio.Future()

        async def failing():
            await handler._ensure_session()
            raise RuntimeError("boom on loop thread")

        def on_error(exc: BaseException, ctx: str) -> None:
            handler.close(timeout_s=2.0)
            callback_finished.set()

        handler.set_error_handler(on_error)
        stalled_fut = handler._submit_coro(stalled())
        assert stalled_fut is not None
        assert stalled_started.wait(timeout=1.0)
        thread = handler._loop_thread
        assert thread is not None
        loop = handler._ev_loop
        assert loop is not None

        fail_fut = handler._submit_coro(failing())
        assert fail_fut is not None

        assert callback_finished.wait(timeout=2.0)
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert loop.is_closed()
        assert stalled_fut.cancelled()

    def test_close_waits_for_futures(self, tmp_path: Path):
        """Given a pending future, ``close()`` waits for it to complete before returning."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            fut = handler._run_coro(asyncio.sleep(0.1))
            handler._track_future(fut)
        finally:
            handler.close(timeout_s=1.0)
        assert fut.done()
        assert handler._loop_thread is None or not handler._loop_thread.is_alive()

    def test_close_uses_one_bounded_deadline(self, tmp_path: Path):
        """Wait and loop-thread join share the remaining close timeout."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        started = threading.Event()
        cancelled = threading.Event()

        async def stalled():
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        fut = handler._run_coro(stalled())
        handler._track_future(fut)
        assert started.wait(1.0)
        thread = handler._loop_thread
        assert thread is not None

        timeout_s = 0.05
        wait_elapsed_s = 0.03
        clock = [10.0]
        wait_timeouts = []

        def wait_until_deadline(futures, timeout):
            wait_timeouts.append(timeout)
            clock[0] += wait_elapsed_s
            return set(), set(futures)

        original_join = thread.join
        try:
            with (
                patch(
                    "mm_toolbox.logging.advanced.handlers.base.wait",
                    side_effect=wait_until_deadline,
                ),
                patch(
                    "mm_toolbox.logging.advanced.handlers.base.time_monotonic_ns",
                    new=lambda: int(clock[0] * 1e9),
                ),
                # Exercise the join-budget branch even if the real loop thread
                # wins the shutdown race and exits before close checks it.
                patch.object(thread, "is_alive", return_value=True),
                patch.object(thread, "join", wraps=original_join) as thread_join,
            ):
                handler.close(timeout_s=timeout_s)

            assert wait_timeouts == [pytest.approx(timeout_s)]
            assert thread_join.call_count == 1
            assert thread_join.call_args.kwargs["timeout"] == pytest.approx(
                timeout_s - wait_elapsed_s
            )
            assert thread_join.call_args.kwargs["timeout"] < timeout_s
            assert fut.cancelled()
        finally:
            if thread.is_alive():
                handler.close(timeout_s=1.0)
                original_join(timeout=1.0)

        assert not thread.is_alive()
        assert cancelled.is_set()

    def test_completed_futures_are_removed_without_forgetting_pending_work(
        self, tmp_path: Path
    ):
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            pending: Future[object] = Future()
            handler._track_future(pending)
            for _ in range(5000):
                done: Future[object] = Future()
                handler._track_future(done)
                done.set_result(None)
            assert handler._futures == {pending}
            pending.set_result(None)
            assert not handler._futures
        finally:
            handler.close()

    def test_on_future_done_captures_exception(self, tmp_path: Path):
        """Given a future that raises, the error handler receives the exception and context."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            errors = []

            def callback(exc, ctx):
                errors.append((exc, ctx))

            handler.set_error_handler(callback)
            fut: Future[object] = Future()
            handler._track_future(fut)
            fut.set_exception(RuntimeError("test error"))
            assert len(errors) == 1
            assert isinstance(errors[0][0], RuntimeError)
            assert errors[0][1] == "handler task"
        finally:
            handler.close()

    def test_handle_exception_custom_callback(self, tmp_path: Path):
        """Given a custom error handler, it is invoked with the exception and context."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            errors = []

            def callback(exc, ctx):
                errors.append((exc, ctx))

            handler.set_error_handler(callback)
            exc = RuntimeError("test")
            handler._handle_exception(exc, "test_ctx")
            assert len(errors) == 1
            assert errors[0][0] is exc
            assert errors[0][1] == "test_ctx"
        finally:
            handler.close()

    def test_handle_exception_stderr_fallback(self, capsys, tmp_path: Path):
        """Given no custom error handler, exceptions are written to stderr with context."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        try:
            exc = RuntimeError("stderr test")
            handler._handle_exception(exc, "fallback")
            captured = capsys.readouterr()
            assert "stderr test" in captured.err
            assert "fallback" in captured.err
            assert "FileLogHandler" in captured.err
        finally:
            handler.close()

    def test_ev_loop_thread_safe(self, tmp_path: Path):
        """Given concurrent threads accessing ``ev_loop``, both receive the same loop instance."""
        handler = FileLogHandler(str(tmp_path / "test.txt"))
        loops = []

        def get_loop():
            loops.append(handler.ev_loop)

        t1 = threading.Thread(target=get_loop)
        t2 = threading.Thread(target=get_loop)
        try:
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            assert len(loops) == 2
            assert loops[0] is loops[1]
        finally:
            handler.close()


class TestFileLogHandler:
    """Layer 2 — ``FileLogHandler`` concrete behaviour tests."""

    @pytest.fixture
    def temp_file(self, tmp_path: Path) -> str:
        """Create and return a temporary ``.txt`` file path inside ``tmp_path``."""
        path = tmp_path / "handler_test.txt"
        path.touch()
        return str(path)

    def test_init_valid(self, temp_file):
        """Given a valid path, the handler stores it and does not auto-create."""
        handler = FileLogHandler(temp_file)
        try:
            assert handler.filepath == temp_file
            assert not handler.create
        finally:
            handler.close()

    def test_init_create(self, tmp_path: Path):
        """Given ``create=True`` and a missing file, the file is created immediately."""
        path = tmp_path / "created.txt"
        handler = FileLogHandler(str(path), create=True)
        try:
            assert path.exists()
        finally:
            handler.close()

    def test_init_create_preserves_existing_file(self, temp_file):
        with open(temp_file, "w", encoding="utf-8") as file:
            file.write("previous run\n")
        handler = FileLogHandler(temp_file, create=True)
        try:
            with open(temp_file, encoding="utf-8") as file:
                assert file.read() == "previous run\n"
        finally:
            handler.close()

    def test_init_invalid_extension(self, tmp_path: Path):
        """Given a non-``.txt`` extension, construction raises ``ValueError``."""
        with pytest.raises(ValueError):
            FileLogHandler(str(tmp_path / "invalid.log"))

    def test_push_writes_to_file(self, temp_file):
        """Given a handler with config, ``push()`` appends formatted logs to the file."""
        handler = FileLogHandler(temp_file)
        try:
            config = LoggerConfig()
            handler.add_primary_config(config)

            logs = [PyLog(1234567890, b"name", PyLogLevel.INFO, b"test message")]
            handler.push(logs)
        finally:
            handler.close()

        with open(temp_file, encoding="utf-8") as f:
            content = f.read()
            assert "test message" in content

    def test_push_multiple_logs(self, temp_file):
        """Given multiple logs, each appears on its own line."""
        handler = FileLogHandler(temp_file)
        try:
            config = LoggerConfig(str_format="%(message)s")
            handler.add_primary_config(config)

            logs = [
                PyLog(1, b"name", PyLogLevel.INFO, b"msg1"),
                PyLog(2, b"name", PyLogLevel.WARNING, b"msg2"),
            ]
            handler.push(logs)
        finally:
            handler.close()

        with open(temp_file, encoding="utf-8") as f:
            content = f.read().strip().split("\n")
            assert content == ["msg1", "msg2"]

    def test_create_false_file_missing(self, tmp_path: Path):
        """Given ``create=False`` and a missing file, ``push()`` reports FileNotFoundError and does not create it."""
        missing_path = tmp_path / "non_existent.txt"
        errors: list[tuple[BaseException, str]] = []
        handler = FileLogHandler(str(missing_path), create=False)
        try:
            handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
            config = LoggerConfig()
            handler.add_primary_config(config)
            handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"msg")])
        finally:
            handler.close()
        assert not missing_path.exists()
        assert len(errors) == 1
        assert isinstance(errors[0][0], FileNotFoundError)
        assert errors[0][1] == "push"

    def test_permission_denied(self, temp_file):
        """Given a ``PermissionError`` on open, the handler reports the error and skips writing."""
        errors: list[tuple[BaseException, str]] = []
        handler = FileLogHandler(temp_file)
        try:
            handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
            config = LoggerConfig()
            handler.add_primary_config(config)

            orig_open = open

            def deny_append(file: str, mode: str = "r", *args, **kwargs):
                if file == temp_file and mode == "a":
                    raise PermissionError("permission denied")
                return orig_open(file, mode, *args, **kwargs)

            with patch("builtins.open", side_effect=deny_append):
                handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"msg")])
        finally:
            handler.close()

        with open(temp_file, encoding="utf-8") as f:
            assert f.read() == ""
        assert len(errors) == 1
        assert isinstance(errors[0][0], PermissionError)
        assert errors[0][1] == "push"

    def test_create_with_directory(self, tmp_path: Path):
        """Given a nested path, missing parent directories are created automatically."""
        path = tmp_path / "nested" / "subdir" / "test.txt"
        handler = FileLogHandler(str(path), create=True)
        try:
            assert os.path.exists(os.path.dirname(path))
        finally:
            handler.close()

    def test_push_creates_file_if_missing(self, tmp_path: Path):
        """Given ``create=True``, ``push()`` writes cleanly to the newly created file."""
        path = tmp_path / "test.txt"
        handler = FileLogHandler(str(path), create=True)
        try:
            config = LoggerConfig(str_format="%(message)s")
            handler.add_primary_config(config)
            logs = [PyLog(1, b"name", PyLogLevel.INFO, b"msg")]
            handler.push(logs)
            assert path.exists()
            assert "msg" in path.read_text(encoding="utf-8")
        finally:
            handler.close()

    def test_push_disk_full(self, temp_file):
        """Given an ``OSError`` (disk full) during write, the handler reports the error and does not crash."""
        errors: list[tuple[BaseException, str]] = []
        handler = FileLogHandler(temp_file, create=True)
        try:
            handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
            config = LoggerConfig(str_format="%(message)s")
            handler.add_primary_config(config)
            handle = handler._file
            assert handle is not None
            with patch.object(handle, "write", side_effect=OSError("No space left")):
                handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"msg")])
        finally:
            handler.close()

        assert len(errors) == 1
        assert isinstance(errors[0][0], OSError)
        assert "No space left" in str(errors[0][0])
        assert errors[0][1] == "push"


class TestDiscordLogHandler:
    """Layer 2 — ``DiscordLogHandler`` concrete behaviour tests."""

    def test_init_valid(self):
        """Given a valid Discord webhook URL, construction succeeds."""
        url = "https://discord.com/api/webhooks/123/abc"
        handler = DiscordLogHandler(url)
        try:
            assert handler.url == url
        finally:
            handler.close()

    def test_init_invalid_url_does_not_leak_secret(self):
        """Given an invalid URL, construction raises ``ValueError`` without echoing secrets."""
        with pytest.raises(ValueError) as exc_info:
            DiscordLogHandler(
                "http://discord.com/api/webhooks/12345/SUPER_SECRET_DISCORD_TOKEN"
            )
        assert "SUPER_SECRET_DISCORD_TOKEN" not in str(exc_info.value)

        with pytest.raises(ValueError):
            DiscordLogHandler("invalid url")

        with pytest.raises(ValueError):
            DiscordLogHandler("https://discord.com/api/webhooks/")

    def test_push_after_close_reports_runtime_error(self):
        """Pushing to a closed Discord handler reports RuntimeError, not OverflowError."""
        handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        errors: list[tuple[BaseException, str]] = []
        handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
        handler.close()
        handler.push([PyLog(1, b"w", PyLogLevel.INFO, b"late")])
        assert len(errors) == 1
        assert isinstance(errors[0][0], RuntimeError)
        assert "handler is closed" in str(errors[0][0])
        assert errors[0][1] == "push"

    @pytest.mark.asyncio
    @patch("aiohttp.ClientSession.post", new_callable=MagicMock)
    async def test_push_multiple(self, mock_post):
        """Given two logs, one POST contains the joined batch."""
        url = "https://discord.com/api/webhooks/123/abc"
        mock_post.return_value = _request_context()
        handler = DiscordLogHandler(url)
        config = LoggerConfig(str_format="%(message)s")
        handler.add_primary_config(config)

        logs = [
            PyLog(1, b"name", PyLogLevel.INFO, b"msg1"),
            PyLog(2, b"name", PyLogLevel.INFO, b"msg2"),
        ]
        handler.push(logs)
        try:
            await _wait_for_handler(handler)
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert call_args[0][0] == url
            assert call_args[1]["headers"] == {"Content-Type": "application/json"}
            data = json.loads(call_args[1]["data"])
            assert data["content"] == "msg1\nmsg2"
        finally:
            handler.close()

    @pytest.mark.asyncio
    @patch("aiohttp.ClientSession.post", new_callable=MagicMock)
    async def test_http_status_retries_and_reports_failure(self, mock_post):
        mock_post.side_effect = [
            _request_context(500),
            _request_context(500),
            _request_context(500),
        ]
        handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        errors = []
        handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"failed")])
        try:
            with pytest.raises(RuntimeError, match="returned 500"):
                await _wait_for_handler(handler)
            assert mock_post.call_count == 3
            assert errors and errors[0][1] == "handler task"
        finally:
            handler.close()

    @pytest.mark.asyncio
    @patch("aiohttp.ClientSession.post", new_callable=MagicMock)
    async def test_retry_after_429_then_success(self, mock_post):
        mock_post.side_effect = [
            _request_context(429, {"Retry-After": "0"}),
            _request_context(204),
        ]
        handler = DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"retry")])
        try:
            await _wait_for_handler(handler)
            assert mock_post.call_count == 2
        finally:
            handler.close()

    def test_discord_chunking(self):
        """Given a 2500-character message, it is split into 1800-character chunks."""
        text = "a" * 2500
        chunks = DiscordLogHandler._chunk(text, 1800)
        assert len(chunks) == 2
        assert len(chunks[0]) == 1800
        assert len(chunks[1]) == 700


class TestTelegramLogHandler:
    """Layer 2 — ``TelegramLogHandler`` concrete behaviour tests."""

    def test_init_valid(self):
        """Given a token and chat ID, the URL and chat ID are stored correctly."""
        handler = TelegramLogHandler("bot_token", "chat_id")
        try:
            assert handler.chat_id == "chat_id"
            assert handler.url.startswith("https://api.telegram.org/bot")
        finally:
            handler.close()

    @pytest.mark.parametrize(
        "bad_token",
        ["", "   ", "tok en", "tok\nen", "tok/en", "tok\ten"],
    )
    def test_init_invalid_bot_token(self, bad_token):
        """Invalid bot tokens raise ValueError without leaking the token."""
        with pytest.raises(ValueError) as exc_info:
            TelegramLogHandler(bad_token, "chat_id")
        if bad_token.strip():
            assert bad_token not in str(exc_info.value)

    @pytest.mark.parametrize("bad_chat_id", ["", "   ", "\n\t"])
    def test_init_invalid_chat_id(self, bad_chat_id):
        """Empty or whitespace-only chat IDs raise ValueError."""
        with pytest.raises(ValueError):
            TelegramLogHandler("bot_token", bad_chat_id)

    def test_push_after_close_reports_runtime_error(self):
        """Pushing to a closed Telegram handler reports RuntimeError, not OverflowError."""
        handler = TelegramLogHandler("bot_token", "chat_id")
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        errors: list[tuple[BaseException, str]] = []
        handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
        handler.close()
        handler.push([PyLog(1, b"w", PyLogLevel.INFO, b"late")])
        assert len(errors) == 1
        assert isinstance(errors[0][0], RuntimeError)
        assert "handler is closed" in str(errors[0][0])
        assert errors[0][1] == "push"

    @pytest.mark.asyncio
    @patch("aiohttp.ClientSession.post", new_callable=MagicMock)
    async def test_push(self, mock_post):
        """A Telegram batch packs small messages into one POST."""
        handler = TelegramLogHandler("token", "chat")
        config = LoggerConfig(str_format="%(message)s")
        handler.add_primary_config(config)
        mock_post.side_effect = [_request_context(), _request_context()]

        logs = [
            PyLog(1, b"name", PyLogLevel.INFO, b"msg1"),
            PyLog(2, b"name", PyLogLevel.INFO, b"msg2"),
        ]
        handler.push(logs)
        try:
            await _wait_for_handler(handler)
            mock_post.assert_called_once()
            call = mock_post.call_args
            assert call[0][0] == handler.url
            data = json.loads(call[1]["data"])
            assert data["chat_id"] == "chat"
            assert data["text"] == "msg1\nmsg2"
        finally:
            handler.close()

    @pytest.mark.asyncio
    @patch("aiohttp.ClientSession.post", new_callable=MagicMock)
    async def test_http_error_is_observable_without_retrying_client_error(
        self, mock_post
    ):
        mock_post.return_value = _request_context(400)
        errors = []
        handler = TelegramLogHandler("token", "chat")
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))
        handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"bad request")])
        try:
            with pytest.raises(RuntimeError, match="returned 400"):
                await _wait_for_handler(handler)
            assert mock_post.call_count == 1
            assert errors and errors[0][1] == "handler task"
        finally:
            handler.close()

    def test_telegram_chunking(self):
        """Given a 4000-character message, it is split into 3500-character chunks."""
        text = "b" * 4000
        chunks = TelegramLogHandler._chunk(text, 3500)
        assert len(chunks) == 2
        assert len(chunks[0]) == 3500
        assert len(chunks[1]) == 500


class _Advanced(BaseLogHandler):
    def push(self, logs):
        pass


def test_advanced_close_bounds_total_wait_across_many_futures():
    handler = _Advanced()
    total_futures = 20
    started = threading.Event()
    cancelled = threading.Event()
    started_count = 0
    cancelled_count = 0
    count_lock = threading.Lock()

    async def never():
        nonlocal started_count, cancelled_count
        with count_lock:
            started_count += 1
            if started_count == total_futures:
                started.set()
        try:
            await asyncio.Future()
        finally:
            with count_lock:
                cancelled_count += 1
                if cancelled_count == total_futures:
                    cancelled.set()

    futures = [handler._submit_coro(never()) for _ in range(total_futures)]
    assert started.wait(timeout=1.0)
    thread = handler._loop_thread
    assert thread is not None

    timeout_s = 0.1
    wait_elapsed_s = 0.03
    clock = [10.0]
    wait_timeouts = []

    def wait_until_deadline(futures, timeout):
        wait_timeouts.append(timeout)
        clock[0] += wait_elapsed_s
        return set(), set(futures)

    original_join = thread.join
    try:
        with (
            patch(
                "mm_toolbox.logging.advanced.handlers.base.wait",
                side_effect=wait_until_deadline,
            ),
            patch(
                "mm_toolbox.logging.advanced.handlers.base.time_monotonic_ns",
                new=lambda: int(clock[0] * 1e9),
            ),
            # Exercise the join-budget branch even if the real loop thread
            # wins the shutdown race and exits before close checks it.
            patch.object(thread, "is_alive", return_value=True),
            patch.object(thread, "join", wraps=original_join) as thread_join,
        ):
            handler.close(timeout_s=timeout_s)

        assert wait_timeouts == [pytest.approx(timeout_s)]
        assert thread_join.call_count == 1
        assert thread_join.call_args.kwargs["timeout"] == pytest.approx(
            timeout_s - wait_elapsed_s
        )
        assert thread_join.call_args.kwargs["timeout"] < timeout_s
    finally:
        if thread.is_alive():
            handler.close(timeout_s=1.0)
            original_join(timeout=1.0)

    assert not thread.is_alive()
    assert cancelled.is_set()
    assert all(
        future is not None and future.done() and future.cancelled()
        for future in futures
    )
    assert handler._submit_coro(never()) is None


@pytest.mark.parametrize("create", [False, True])
def test_file_batches_share_one_handle_until_close(tmp_path, create):
    path = tmp_path / "persistent.txt"
    path.write_text("previous run\n")
    errors: list[tuple[BaseException, str]] = []
    original_open = open
    with patch("builtins.open", wraps=original_open) as file_open:
        handler = FileLogHandler(str(path), create=create)
        handler.set_error_handler(lambda exc, context: errors.append((exc, context)))
        handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
        try:
            handler.push([PyLog(1, b"name", PyLogLevel.INFO, b"first")])
            handle = handler._file
            assert handle is not None
            assert not handle.closed
            handler.push([])
            handler.push([PyLog(2, b"name", PyLogLevel.INFO, b"second")])
            assert handler._file is handle
            assert not handle.closed
            assert file_open.call_count == 1
        finally:
            handler.close()
        assert handle.closed
        assert handler._file is None
        handler.close()
        handler.push([PyLog(3, b"name", PyLogLevel.INFO, b"after close")])
        assert file_open.call_count == 1
    assert path.read_text().splitlines() == ["previous run", "first", "second"]
    assert len(errors) == 1
    assert str(errors[0][0]) == "handler is closed"


def test_retained_file_serializes_concurrent_batches(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "concurrent.txt"
    handler = FileLogHandler(str(path), create=True)
    handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
    errors: list[BaseException] = []
    handler.set_error_handler(lambda exc, context: errors.append(exc))
    handle = handler._file
    assert handle is not None

    def push_batch(index: int) -> None:
        handler.push(
            [
                PyLog(index, b"worker", PyLogLevel.INFO, f"{index}:first".encode()),
                PyLog(index, b"worker", PyLogLevel.INFO, f"{index}:second".encode()),
            ]
        )

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(push_batch, range(100)))
        assert handler._file is handle
        assert not handle.closed
    finally:
        handler.close()
    assert handle.closed
    assert not errors
    lines = path.read_text().splitlines()
    assert len(lines) == 200
    batches: set[int] = set()
    for index in range(0, len(lines), 2):
        number = int(lines[index].split(":")[0])
        assert lines[index : index + 2] == [f"{number}:first", f"{number}:second"]
        batches.add(number)
    assert batches == set(range(100))


def test_retained_file_close_failure_is_reported_once(tmp_path):
    path = tmp_path / "close_error.txt"
    handler = FileLogHandler(str(path), create=True)
    handle = handler._file
    assert handle is not None
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, context: errors.append((exc, context)))
    original_close = handle.close
    try:
        with patch.object(
            handle, "close", side_effect=OSError("close failed")
        ) as close:
            handler.close()
            handler.close()
            close.assert_called_once()
        assert handler._file is None
        assert len(errors) == 1
        assert str(errors[0][0]) == "close failed"
        assert errors[0][1] == "close"
    finally:
        original_close()


def test_file_close_waits_for_an_active_batch(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "close_during_write.txt"
    handler = FileLogHandler(str(path), create=True)
    handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
    handle = handler._file
    assert handle is not None
    entered, release, closing, closed = (threading.Event() for _ in range(4))
    errors: list[BaseException] = []
    handler.set_error_handler(lambda exc, context: errors.append(exc))
    original_write = handle.write

    def paused_write(payload: str) -> int:
        entered.set()
        assert release.wait(2.0)
        return original_write(payload)

    def close() -> None:
        closing.set()
        handler.close()
        closed.set()

    with patch.object(handle, "write", side_effect=paused_write):
        with ThreadPoolExecutor(max_workers=2) as pool:
            push = pool.submit(
                handler.push, [PyLog(1, b"worker", PyLogLevel.INFO, b"batch")]
            )
            try:
                assert entered.wait(1.0)
                close_future = pool.submit(close)
                assert closing.wait(1.0)
                assert not closed.wait(0.02)
            finally:
                release.set()
            push.result(timeout=1.0)
            close_future.result(timeout=1.0)
    assert handle.closed
    assert not errors
    assert path.read_text() == "batch\n"


@pytest.mark.parametrize("operation", ["write", "flush"])
def test_cached_file_reports_io_errors_and_still_closes(tmp_path, operation):
    handler = FileLogHandler(str(tmp_path / "io_error.txt"), create=True)
    handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
    handle = handler._file
    assert handle is not None
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, context: errors.append((exc, context)))
    with patch.object(handle, operation, side_effect=OSError("disk full")):
        handler.push([PyLog(1, b"worker", PyLogLevel.INFO, b"message")])
    handler.close()
    assert handle.closed
    assert handler._file is None
    assert len(errors) == 1
    assert str(errors[0][0]) == "disk full"
    assert errors[0][1] == "push"


@pytest.mark.parametrize("service", ["discord", "telegram"])
def test_max_pending_deliveries_saturation_reports_overflow(service, monkeypatch):
    """Exceeding MAX_PENDING_DELIVERIES drops excess chunks with OverflowError."""
    handler = (
        DiscordLogHandler("https://discord.com/api/webhooks/123/abc")
        if service == "discord"
        else TelegramLogHandler("token", "chat")
    )
    handler.add_primary_config(LoggerConfig(str_format="%(message)s"))
    errors: list[tuple[BaseException, str]] = []
    handler.set_error_handler(lambda exc, ctx: errors.append((exc, ctx)))

    async def stalled(text: str) -> None:
        await asyncio.Future()

    monkeypatch.setattr(handler, "_post", stalled)
    try:
        for i in range(MAX_PENDING_DELIVERIES + 2):
            handler.push([PyLog(i, b"w", PyLogLevel.INFO, f"msg-{i}".encode())])
        overflows = [
            exc
            for exc, ctx in errors
            if isinstance(exc, OverflowError) and ctx == "push"
        ]
        assert len(overflows) == 2
        assert all("delivery capacity reached" in str(exc) for exc in overflows)
    finally:
        handler.close(timeout_s=0.05)
