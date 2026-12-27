"""Layer 2 — Component tests for ``WorkerLogger``.

Validates construction (config type, name handling), all severity-level
logging methods, graceful shutdown, idempotent double-shutdown, and the
no-op behaviour of logging after shutdown.
"""

import os
from pathlib import Path
import threading
import time

import pytest

import mm_toolbox.logging.advanced.worker as worker_module
from mm_toolbox.logging.advanced.config import LoggerConfig
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.master import MasterLogger
from mm_toolbox.logging.advanced.pylog import PyLog, PyLogLevel
from mm_toolbox.logging.advanced.worker import WorkerLogger


class _CaptureHandler(BaseLogHandler):
    def __init__(self) -> None:
        super().__init__()
        self.logs: list[PyLog] = []

    def push(self, logs: list[PyLog]) -> None:
        self.logs.extend(logs)


class TestWorkerLogger:
    """Layer 2 — ``WorkerLogger`` behaviour tests."""

    @pytest.fixture
    def default_config(self, tmp_path: Path):
        """Return a default ``LoggerConfig`` backed by a temporary shared-memory path."""
        return LoggerConfig(path=str(tmp_path / f"test_worker_{os.getpid()}.shm"))

    def test_init_default(self, default_config):
        """Given a valid config, the worker starts running with an auto-generated name."""
        logger = WorkerLogger(config=default_config)
        try:
            assert logger.is_running()
            assert logger.get_name().startswith("WORKER")
            assert logger.get_config() == default_config
        finally:
            logger.shutdown()

    @pytest.mark.parametrize("name", ["test_logger", "custom_name", ""])
    def test_init_with_name(self, default_config, name):
        """Given a custom name, it is stored; an empty string falls back to ``WORKER<pid>``."""
        logger = WorkerLogger(config=default_config, name=name)
        try:
            expected_name = name if name else f"WORKER{os.getpid()}"
            assert logger.get_name() == expected_name
        finally:
            logger.shutdown()

    def test_init_invalid_config_type(self):
        """Given a string instead of ``LoggerConfig``, construction raises ``TypeError``."""
        with pytest.raises(TypeError):
            WorkerLogger(config="not a config")  # type: ignore

    def test_init_invalid_name_type(self, default_config):
        """Given an ``int`` for ``name``, construction raises ``TypeError``."""
        with pytest.raises(TypeError):
            WorkerLogger(config=default_config, name=123)  # type: ignore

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
        """Given any severity method, calling it delivers the expected record to MasterLogger."""
        config = LoggerConfig(
            path=str(tmp_path / f"worker_{method}.shm"),
            base_level=PyLogLevel.TRACE,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="method-worker")
            getattr(worker, method)(msg_bytes=msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert handler.logs[0].name == b"method-worker"
        assert handler.logs[0].level == expected_level
        assert bytes(handler.logs[0].message) == msg

    def test_shutdown(self, default_config):
        """Given a running worker, ``shutdown()`` stops it and ``is_running()`` becomes False."""
        logger = WorkerLogger(config=default_config)
        try:
            assert logger.is_running()
        finally:
            logger.shutdown()
        assert not logger.is_running()

    def test_double_shutdown(self, default_config):
        """Given a worker already shut down, a second ``shutdown()`` is a no-op."""
        logger = WorkerLogger(config=default_config)
        try:
            logger.shutdown()
            logger.shutdown()
            assert not logger.is_running()
        finally:
            logger.shutdown()

    def test_log_after_shutdown(self, tmp_path: Path):
        """Given a shut-down worker, subsequent log calls emit nothing."""
        config = LoggerConfig(
            path=str(tmp_path / "worker_after_shutdown.shm"),
            base_level=PyLogLevel.TRACE,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="stopped-worker")
            worker.info(msg_bytes=b"before shutdown")
            worker.shutdown()
            for method in ("trace", "debug", "info", "warning", "error"):
                getattr(worker, method)(msg_bytes=b"msg after shutdown")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert [bytes(log.message) for log in handler.logs] == [b"before shutdown"]

    def test_oversized_record_is_reported(self, tmp_path: Path, capsys):
        """A record that cannot fit the configured batch budget is explicitly reported."""
        config = LoggerConfig(
            path=str(tmp_path / "small_batch.shm"),
            max_batch_bytes=16,
        )
        logger = WorkerLogger(config=config, name="small-budget")
        try:
            logger.info(msg_bytes=b"x" * 16)
        finally:
            logger.shutdown()
        assert "dropped message of 16 bytes" in capsys.readouterr().err
        assert logger.get_transport_stats()["rejected_messages"] == 1

    def test_small_transport_reserves_a_worker_shard(self, tmp_path: Path):
        """The master and one worker can coexist even with a small mapping."""
        config = LoggerConfig(
            path=str(tmp_path / "small_transport.shm"),
            shm_capacity_bytes=4096,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config)
            worker.info(b"small transport")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()
        assert [bytes(log.message) for log in handler.logs] == [b"small transport"]

    def test_per_thread_singleton_enforcement(self, default_config):
        """Only one active WorkerLogger is permitted per thread; another thread or post-shutdown succeeds."""
        first = WorkerLogger(config=default_config, name="first")
        other_errors: list[BaseException] = []
        other_names: list[str] = []

        def other_thread():
            w = None
            try:
                w = WorkerLogger(config=default_config, name="other-thread")
                other_names.append(w.get_name())
            except BaseException as exc:
                other_errors.append(exc)
            finally:
                if w is not None:
                    w.shutdown()

        t = threading.Thread(target=other_thread)
        try:
            with pytest.raises(RuntimeError, match="Only one WorkerLogger allowed"):
                WorkerLogger(config=default_config, name="duplicate")
            t.start()
            t.join(timeout=2.0)
            assert not other_errors
            assert other_names == ["other-thread"]
        finally:
            first.shutdown()

        replacement = WorkerLogger(config=default_config, name="replacement")
        try:
            assert replacement.is_running()
            assert replacement.get_name() == "replacement"
        finally:
            replacement.shutdown()

    def test_cross_thread_shutdown_preserves_caller_singleton(self, tmp_path: Path):
        """Shutting down worker_a from thread B does not delete thread B's own singleton."""
        config = LoggerConfig(path=str(tmp_path / "cross_thread_shutdown.shm"))
        worker_a = WorkerLogger(config=config, name="worker-a")
        thread_b_ready = threading.Event()
        release_thread_b = threading.Event()
        thread_b_errors: list[BaseException] = []

        def thread_b():
            worker_b = None
            try:
                worker_b = WorkerLogger(config=config, name="worker-b")
                # Shut down thread A's worker from thread B
                worker_a.shutdown()
                # Thread B's own singleton must remain registered and enforced
                with pytest.raises(RuntimeError, match="worker-b"):
                    WorkerLogger(config=config, name="worker-b-dup")
                thread_b_ready.set()
                release_thread_b.wait(timeout=2.0)
            except BaseException as exc:
                thread_b_errors.append(exc)
                thread_b_ready.set()
            finally:
                if worker_b is not None:
                    worker_b.shutdown()

        t = threading.Thread(target=thread_b)
        try:
            t.start()
            assert thread_b_ready.wait(timeout=2.0)
            assert not thread_b_errors
            assert not worker_a.is_running()
            # Thread A can create a new worker because worker_a is no longer running
            worker_a2 = WorkerLogger(config=config, name="worker-a2")
            try:
                assert worker_a2.is_running()
            finally:
                worker_a2.shutdown()
        finally:
            release_thread_b.set()
            t.join(timeout=2.0)
            worker_a.shutdown()

    def test_worker_concurrent_info_and_shutdown(self, tmp_path: Path):
        """Concurrent info() and shutdown() never race on batch or closed transport."""
        config = LoggerConfig(
            path=str(tmp_path / "concurrent_worker.shm"),
            max_batch_messages=4,
            flush_interval_s=0.01,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = WorkerLogger(config=config, name="racy-worker")
        stop_writers = threading.Event()
        writer_errors: list[BaseException] = []

        def writer():
            try:
                while not stop_writers.is_set():
                    worker.info(b"concurrent")
            except BaseException as exc:
                writer_errors.append(exc)

        threads = [threading.Thread(target=writer) for _ in range(4)]
        try:
            for t in threads:
                t.start()
            time.sleep(0.02)
            worker.shutdown()
        finally:
            stop_writers.set()
            for t in threads:
                t.join(timeout=2.0)
            worker.shutdown()
            master.shutdown()

        assert not writer_errors
        assert worker.get_transport_stats()["transport_errors"] == 0

    def test_worker_concurrent_shutdown_waits_for_completion(
        self, tmp_path: Path, monkeypatch
    ):
        """A second concurrent shutdown() caller waits until transport close finishes."""
        close_started = threading.Event()
        release_close = threading.Event()
        close_finished = threading.Event()

        class SlowCloseTransport:
            num_rings = 2
            ring_capacity = 4096
            last_insert_dropped = 0
            failed_inserts = 0

            def insert(self, payload: bytes) -> bool:
                return True

            def close(self) -> None:
                close_started.set()
                release_close.wait(timeout=2.0)
                close_finished.set()

        monkeypatch.setattr(
            worker_module, "ShmMpscProducer", lambda **kwargs: SlowCloseTransport()
        )
        config = LoggerConfig(path=str(tmp_path / "slow_close.shm"))
        worker = WorkerLogger(config=config, name="slow-close")
        second_returned = threading.Event()

        t1 = threading.Thread(target=worker.shutdown)
        t2 = threading.Thread(target=lambda: (worker.shutdown(), second_returned.set()))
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
            worker.shutdown()

    def test_worker_rejects_none_message(self, tmp_path: Path):
        """Passing None to any WorkerLogger log method raises TypeError even when filtered."""
        config = LoggerConfig(
            path=str(tmp_path / "worker_none.shm"),
            base_level=PyLogLevel.ERROR,
        )
        worker = WorkerLogger(config=config, name="none-check")
        try:
            for method in ("trace", "debug", "info", "warning", "error"):
                with pytest.raises(TypeError):
                    getattr(worker, method)(None)
        finally:
            worker.shutdown()
        with pytest.raises(TypeError):
            worker.info(None)  # ty: ignore[invalid-argument-type]

    def test_worker_uses_attached_shm_actual_shard_capacity(
        self, tmp_path: Path, capsys
    ):
        """Attaching to a smaller existing SHM ring caps batch budget to the actual shard size."""
        path = str(tmp_path / "small_master_ring.shm")
        master_config = LoggerConfig(path=path, shm_capacity_bytes=4096)
        handler = _CaptureHandler()
        master = MasterLogger(config=master_config, log_handlers=[handler])
        worker = None
        try:
            # Worker passes a much larger shm_capacity_bytes than the actual attached ring
            worker_config = LoggerConfig(
                path=path,
                shm_capacity_bytes=64 * 1024 * 1024,
                max_batch_bytes=1024 * 1024,
            )
            worker = WorkerLogger(config=worker_config, name="attached")
            # A 3000-byte payload exceeds the real 2048-byte shard and must be
            # rejected by the budget check instead of overflowing SHM.
            worker.info(b"z" * 3000)
            worker.info(b"fits")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert worker is not None
        assert worker.get_transport_stats()["rejected_messages"] == 1
        assert "dropped message of 3000 bytes" in capsys.readouterr().err
        assert [bytes(log.message) for log in handler.logs] == [b"fits"]

    def test_worker_rejects_impossible_record_budget(self, tmp_path: Path):
        """A worker whose shard cannot hold even a 0-byte record raises ValueError cleanly."""
        config = LoggerConfig(
            path=str(tmp_path / "tiny_shard.shm"),
            shm_capacity_bytes=64,
        )
        with pytest.raises(ValueError, match="too small"):
            WorkerLogger(config=config, name="w")

        # Verify a long worker name exceeding a 4096-byte SHM's 2048-byte shard also fails
        config2 = LoggerConfig(
            path=str(tmp_path / "long_name_shard.shm"),
            shm_capacity_bytes=4096,
        )
        with pytest.raises(ValueError, match="too small"):
            WorkerLogger(config=config2, name="n" * 2040)

    def test_emit_internal_emits_startup_and_shutdown_logs(self, tmp_path: Path):
        """With emit_internal=True and DEBUG level, startup and shutdown logs reach MasterLogger."""
        config = LoggerConfig(
            path=str(tmp_path / "internal_logs.shm"),
            base_level=PyLogLevel.DEBUG,
            emit_internal=True,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="internal-w")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        messages = [bytes(log.message).decode() for log in handler.logs]
        assert any("WorkerLogger started; name: internal-w" in m for m in messages)
        assert any(
            "Shutting down worker logger; name: internal-w" in m for m in messages
        )

    @pytest.mark.parametrize("minimum", list(PyLogLevel))
    def test_worker_base_level_filtering_matrix(
        self, tmp_path: Path, minimum: PyLogLevel
    ):
        """WorkerLogger filters out severities below base_level and delivers all >= base_level."""
        config = LoggerConfig(
            path=str(tmp_path / f"filter_{minimum.name}.shm"),
            base_level=minimum,
        )
        handler = _CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="filter-w")
            for level in PyLogLevel:
                getattr(worker, level.name.lower())(level.name.encode())
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert [log.level for log in handler.logs] == [
            level for level in PyLogLevel if level >= minimum
        ]
