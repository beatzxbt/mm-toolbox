"""Layer 2 — Component tests for ``MasterLogger``.

Validates construction (config and handler validation), all severity-level
logging methods, graceful shutdown, idempotent double-shutdown, and the
no-op behaviour of logging after shutdown.
"""

from pathlib import Path
import threading
import time
from mm_toolbox.time import time_monotonic_ns
from types import SimpleNamespace

import pytest

from mm_toolbox.logging.advanced.config import LoggerConfig
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.handlers.file import FileLogHandler
from mm_toolbox.logging.advanced.master import MasterLogger
from mm_toolbox.logging.advanced.pylog import PyLog, PyLogLevel
from mm_toolbox.logging.advanced.worker import WorkerLogger
import mm_toolbox.logging.advanced.master as master_module

pytestmark = pytest.mark.timeout(10, method="thread")


class _CaptureHandler(BaseLogHandler):
    def __init__(self) -> None:
        super().__init__()
        self.logs: list[PyLog] = []
        self.closed = False
        self.errors: list[tuple[BaseException, str]] = []
        self.set_error_handler(lambda exc, ctx: self.errors.append((exc, ctx)))

    def push(self, logs: list[PyLog]) -> None:
        if self.closed:
            raise RuntimeError("pushed to closed handler")
        self.logs.extend(logs)

    def close(self, timeout_s: float = 2.0) -> None:
        self.closed = True
        super().close(timeout_s=timeout_s)


class TestMasterLogger:
    """Layer 2 — ``MasterLogger`` behaviour tests."""

    @pytest.fixture
    def default_config(self, tmp_path: Path):
        """Return a default ``LoggerConfig`` backed by a temporary shared-memory path."""
        return LoggerConfig(path=str(tmp_path / "test_master.shm"))

    def test_init_default(self, default_config):
        """Given a valid config, the master starts running and exposes the config."""
        logger = MasterLogger(config=default_config)
        try:
            assert logger.is_running()
            assert logger.get_config() == default_config
        finally:
            logger.shutdown()

    def test_init_with_handlers(self, default_config, tmp_path: Path):
        """Given a list of valid handlers, the master starts without error."""
        handlers = [FileLogHandler(str(tmp_path / "test.txt"))]
        logger = MasterLogger(config=default_config, log_handlers=handlers)
        try:
            assert logger.is_running()
        finally:
            logger.shutdown()

    def test_init_invalid_config_type(self):
        """Given a string instead of ``LoggerConfig``, construction raises ``TypeError``."""
        with pytest.raises(TypeError):
            MasterLogger(config="not a config")  # type: ignore

    def test_init_invalid_handlers_type(self, default_config):
        """Given a non-list for ``log_handlers``, construction raises ``TypeError``."""
        with pytest.raises(TypeError):
            MasterLogger(config=default_config, log_handlers="not a list")  # type: ignore

    def test_init_invalid_handler_class(self, default_config):
        """Given a handler that is not a ``BaseLogHandler`` subclass, construction raises ``TypeError``."""

        class InvalidHandler:
            pass

        with pytest.raises(TypeError):
            MasterLogger(config=default_config, log_handlers=[InvalidHandler()])  # type: ignore

    @pytest.mark.parametrize(
        "method, expected_level, msg",
        [
            ("trace", PyLogLevel.TRACE, b"trace bytes"),
            ("debug", PyLogLevel.DEBUG, b"debug bytes"),
            ("info", PyLogLevel.INFO, b"info bytes"),
            ("warning", PyLogLevel.WARNING, b"warning bytes"),
            ("error", PyLogLevel.ERROR, b"error bytes"),
        ],
    )
    def test_log_methods(self, tmp_path: Path, method, expected_level, msg):
        """Given any severity method, calling it on a running master delivers the expected record."""
        config = LoggerConfig(
            path=str(tmp_path / f"master_{method}.shm"),
            base_level=PyLogLevel.TRACE,
        )
        handler = _CaptureHandler()
        logger = MasterLogger(config=config, log_handlers=[handler])
        try:
            getattr(logger, method)(msg_bytes=msg)
        finally:
            logger.shutdown()

        assert len(handler.logs) == 1
        assert handler.logs[0].name == b"MASTER"
        assert handler.logs[0].level == expected_level
        assert bytes(handler.logs[0].message) == msg

    def test_shutdown(self, default_config):
        """Given a running master, ``shutdown()`` stops it and ``is_running()`` becomes False."""
        logger = MasterLogger(config=default_config)
        try:
            assert logger.is_running()
        finally:
            logger.shutdown()
        assert not logger.is_running()

    def test_double_shutdown(self, default_config):
        """Given a master already shut down, a second ``shutdown()`` is a no-op."""
        logger = MasterLogger(config=default_config)
        try:
            logger.shutdown()
            logger.shutdown()
            assert not logger.is_running()
        finally:
            logger.shutdown()

    def test_log_after_shutdown(self, tmp_path: Path):
        """Given a shut-down master, subsequent log calls emit nothing."""
        config = LoggerConfig(
            path=str(tmp_path / "master_after_shutdown.shm"),
            base_level=PyLogLevel.TRACE,
        )
        handler = _CaptureHandler()
        logger = MasterLogger(config=config, log_handlers=[handler])
        try:
            logger.info(msg_bytes=b"before shutdown")
        finally:
            logger.shutdown()
        assert [bytes(log.message) for log in handler.logs] == [b"before shutdown"]

        for method in ("trace", "debug", "info", "warning", "error"):
            getattr(logger, method)(msg_bytes=b"msg after shutdown")
        assert [bytes(log.message) for log in handler.logs] == [b"before shutdown"]
        assert not handler.errors

    def test_worker_starts_before_master_succeeds_and_unlinks_shm(self, tmp_path: Path):
        """An early worker can create the SHM ring before MasterLogger starts, and master cleans up."""
        path = tmp_path / "worker_first.shm"
        config = LoggerConfig(path=str(path), flush_interval_s=0.01)
        handler = _CaptureHandler()
        worker = WorkerLogger(config=config, name="early-worker")
        master = None
        try:
            assert path.exists()
            worker.info(b"before master starts")
            worker.shutdown()

            master = MasterLogger(config=config, log_handlers=[handler])
        finally:
            worker.shutdown()
            if master is not None:
                master.shutdown()

        assert [bytes(log.message) for log in handler.logs] == [b"before master starts"]
        assert handler.logs[0].name == b"early-worker"
        assert not path.exists()

    @pytest.mark.parametrize("mode", [0o600, 0o644])
    def test_master_rejects_corrupt_existing_shm_without_unlinking(
        self, tmp_path: Path, mode: int
    ):
        """MasterLogger rejects an existing invalid/corrupt file and leaves it intact."""
        path = tmp_path / f"corrupt_{oct(mode)}.shm"
        path.write_bytes(b"\x00" * 128)
        path.chmod(mode)
        config = LoggerConfig(path=str(path))
        with pytest.raises(RuntimeError):
            MasterLogger(config=config)
        assert path.exists()

    def test_consumer_attach_failure_marks_master_not_running(
        self, tmp_path: Path, monkeypatch, capsys
    ):
        """If ShmMpscConsumer fails to attach, is_running() becomes False and resources close."""
        path = tmp_path / "attach_fail.shm"

        def fail_consumer(**kwargs):
            raise RuntimeError("injected consumer attach error")

        monkeypatch.setattr(master_module, "ShmMpscConsumer", fail_consumer)
        handler = _CaptureHandler()
        config = LoggerConfig(path=str(path))
        master = MasterLogger(config=config, log_handlers=[handler])
        try:
            deadline = (time_monotonic_ns() / 1e9) + 2.0
            while master.is_running() and (time_monotonic_ns() / 1e9) < deadline:
                time.sleep(0.01)
            assert not master.is_running()
        finally:
            master.shutdown()

        assert handler.closed
        assert not path.exists()
        assert "injected consumer attach error" in capsys.readouterr().err

    def test_master_concurrent_log_direct_and_shutdown(self, tmp_path: Path):
        """Direct master logging racing with shutdown never pushes to a closed handler."""
        config = LoggerConfig(
            path=str(tmp_path / "concurrent_direct.shm"),
            base_level=PyLogLevel.TRACE,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        stop_writers = threading.Event()
        writer_errors: list[BaseException] = []

        def writer():
            try:
                while not stop_writers.is_set():
                    master.info(b"direct")
            except BaseException as exc:
                writer_errors.append(exc)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        try:
            for t in threads:
                t.start()
            time.sleep(0.02)
            master.shutdown()
        finally:
            stop_writers.set()
            for t in threads:
                t.join(timeout=2.0)
            master.shutdown()

        assert not writer_errors
        assert not handler.errors

    def test_master_concurrent_shutdown_waits_for_completion(self, tmp_path: Path):
        """Concurrent shutdown() callers wait for drain and handler close to finish."""
        close_started = threading.Event()
        release_close = threading.Event()
        close_finished = threading.Event()

        class SlowCloseHandler(BaseLogHandler):
            def push(self, logs):
                pass

            def close(self, timeout_s: float = 2.0) -> None:
                close_started.set()
                release_close.wait(timeout=2.0)
                super().close(timeout_s=timeout_s)
                close_finished.set()

        config = LoggerConfig(path=str(tmp_path / "concurrent_shutdown.shm"))
        master = MasterLogger(config=config, log_handlers=[SlowCloseHandler()])
        second_returned = threading.Event()

        t1 = threading.Thread(target=master.shutdown, kwargs={"timeout_s": 2.0})
        t2 = threading.Thread(
            target=lambda: (master.shutdown(timeout_s=2.0), second_returned.set())
        )
        try:
            t1.start()
            assert close_started.wait(timeout=2.0)
            t2.start()
            assert not second_returned.wait(timeout=0.05)
            release_close.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            assert close_finished.is_set()
            assert second_returned.is_set()
        finally:
            release_close.set()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)

    def test_master_rejects_none_message(self, tmp_path: Path):
        """Passing None to any MasterLogger log method or decoder raises TypeError."""
        config = LoggerConfig(
            path=str(tmp_path / "master_none.shm"),
            base_level=PyLogLevel.ERROR,
        )
        master = MasterLogger(config=config)
        try:
            for method in ("trace", "debug", "info", "warning", "error"):
                with pytest.raises(TypeError):
                    getattr(master, method)(None)
            with pytest.raises(TypeError):
                master._decode_worker_message(None)  # ty: ignore[invalid-argument-type]
        finally:
            master.shutdown()
        with pytest.raises(TypeError):
            master.info(None)  # ty: ignore[invalid-argument-type]

    def test_shutdown_deadline_keeps_transport_mapped_while_handler_is_active(
        self, tmp_path: Path, monkeypatch
    ):
        """A stalled dispatch cannot make shutdown unmap transport in use by its thread."""

        class BlockingHandler(BaseLogHandler):
            def __init__(self):
                super().__init__()
                self.started = threading.Event()
                self.release = threading.Event()

            def push(self, logs):
                self.started.set()
                self.release.wait(2.0)

        joined = []

        class ObservedThread(threading.Thread):
            def join(self, timeout=None):
                joined.append(timeout)
                # Keep the stalled drain alive without a wall-clock assertion.
                return super().join(timeout=0)

        monkeypatch.setattr(
            master_module,
            "threading",
            SimpleNamespace(Thread=ObservedThread, Event=threading.Event),
        )
        monkeypatch.setattr(master_module, "time_monotonic_ns", lambda: 10_000_000_000)

        path = tmp_path / "blocked_master.shm"
        config = LoggerConfig(path=str(path), flush_interval_s=0.01)
        handler = BlockingHandler()
        logger = MasterLogger(config=config, log_handlers=[handler])
        worker = WorkerLogger(config=config, name="blocked-worker")
        try:
            worker.info(msg_bytes=b"wait for blocking handler")
            worker.shutdown()
            assert handler.started.wait(2.0)
            assert path.exists()

            logger.shutdown(timeout_s=0.05)
            assert joined == [pytest.approx(0.05)]
            assert path.exists()
        finally:
            handler.release.set()
            worker.shutdown()

        cleanup_deadline = (time_monotonic_ns() / 1e9) + 2.0
        while path.exists() and (time_monotonic_ns() / 1e9) < cleanup_deadline:
            time.sleep(0.01)
        assert not path.exists()

    def test_receive_loss_before_consumer_attachment_is_reported(
        self, tmp_path, monkeypatch, capsys
    ):
        """The master starts its drop baseline at mapping creation, not attachment."""
        attached, release = threading.Event(), threading.Event()
        original_consumer = master_module.ShmMpscConsumer

        def delayed_consumer(**kwargs):
            attached.set()
            assert release.wait(2)
            return original_consumer(**kwargs)

        monkeypatch.setattr(master_module, "ShmMpscConsumer", delayed_consumer)
        config = LoggerConfig(
            path=str(tmp_path / "startup_loss.shm"),
            shm_capacity_bytes=4096,
            max_batch_messages=1,
        )
        logger = MasterLogger(config=config)
        worker = None
        try:
            assert attached.wait(1)
            worker = WorkerLogger(config=config, name="early-worker")
            for _ in range(100):
                worker.info(b"x" * 64)
            worker.shutdown()
            dropped = worker.get_transport_stats()["overwritten_batches"]
            assert dropped > 0
        finally:
            release.set()
            if worker is not None:
                worker.shutdown()
            logger.shutdown()
        assert (
            f"[MasterLogger] SHM transport dropped {dropped} log batches (cumulative {dropped})"
            in capsys.readouterr().err
        )


def test_stdout_receives_master_and_worker_logs(tmp_path, capsys):
    config = LoggerConfig(
        path=str(tmp_path / "stdout.shm"),
        do_stdout=True,
        str_format="%(name)s:%(message)s",
    )
    master = MasterLogger(config)
    worker = WorkerLogger(config, name="worker")
    try:
        master.info(b"direct")
        worker.info(b"via transport")
    finally:
        worker.shutdown()
        master.shutdown()
    assert capsys.readouterr().out.splitlines() == [
        "MASTER:direct",
        "worker:via transport",
    ]
