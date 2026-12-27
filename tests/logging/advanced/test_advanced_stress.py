"""Layer 3 — Stress tests for advanced logging handlers.

Exercises the handler subsystem under high load to verify throughput,
concurrency safety, and memory stability. Load tests are marked ``slow``; exact transport-accounting regressions also
run in the ordinary suite.
"""

from __future__ import annotations

import gc
from pathlib import Path
import resource
import threading

import pytest

import mm_toolbox.logging.advanced.worker as worker_module
from mm_toolbox.logging.advanced import MasterLogger, WorkerLogger
from mm_toolbox.logging.advanced.config import LoggerConfig
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.pylog import PyLog


class CountingHandler(BaseLogHandler):
    """Test-double handler that atomically counts received logs for stress testing."""

    def __init__(self):
        super().__init__()
        self.count = 0
        self.lock = threading.Lock()

    def push(self, logs: list[PyLog]) -> None:
        """Atomically increment the counter by the batch size.

        Args:
            logs: Batch of log entries.
        """
        with self.lock:
            self.count += len(logs)


def _worker_emit_logs(
    config: LoggerConfig,
    name: str,
    num_logs: int,
    stats_out: list[dict[str, int]],
    errors_out: list[BaseException],
    lock: threading.Lock,
) -> None:
    """Emit *num_logs* through a real ``WorkerLogger`` over SHM on its own thread."""
    worker = None
    try:
        worker = WorkerLogger(config=config, name=name)
        payload = b"stress-msg"
        for _ in range(num_logs):
            worker.info(payload)
    except BaseException as exc:
        with lock:
            errors_out.append(exc)
    finally:
        if worker is not None:
            worker.shutdown()
            with lock:
                stats_out.append(worker.get_transport_stats())


@pytest.mark.slow
class TestStressHandlers:
    """Layer 3 — Stress and load tests for the real Worker -> SHM -> Master -> Handler pipeline."""

    def test_high_throughput_single_worker(self, tmp_path: Path):
        """Given one worker emitting 50 000 logs over SHM, every single log is delivered."""
        config = LoggerConfig(
            path=str(tmp_path / "stress_single.shm"),
            flush_interval_s=0.01,
            max_batch_messages=2000,
        )
        handler = CountingHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        num_logs = 50_000
        stats: list[dict[str, int]] = []
        errors: list[BaseException] = []
        lock = threading.Lock()

        worker_thread = threading.Thread(
            target=_worker_emit_logs,
            args=(config, "single-worker", num_logs, stats, errors, lock),
        )
        try:
            worker_thread.start()
            worker_thread.join(timeout=30.0)
            assert not worker_thread.is_alive()
        finally:
            master.shutdown(timeout_s=5.0)

        assert not errors
        assert len(stats) == 1
        assert stats[0]["rejected_messages"] == 0
        assert stats[0]["transport_errors"] == 0
        assert stats[0]["overwritten_batches"] == 0
        assert handler.count == num_logs

    def test_high_throughput_multiple_workers(self, tmp_path: Path):
        """Given eight worker threads emitting 10 000 logs each over SHM, all 80 000 arrive."""
        config = LoggerConfig(
            path=str(tmp_path / "stress_multi.shm"),
            flush_interval_s=0.01,
            max_batch_messages=1000,
        )
        handler = CountingHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        num_workers = 8
        logs_per_worker = 10_000
        stats: list[dict[str, int]] = []
        errors: list[BaseException] = []
        lock = threading.Lock()
        workers: list[threading.Thread] = []

        try:
            for idx in range(num_workers):
                t = threading.Thread(
                    target=_worker_emit_logs,
                    args=(
                        config,
                        f"worker-{idx}",
                        logs_per_worker,
                        stats,
                        errors,
                        lock,
                    ),
                )
                workers.append(t)
                t.start()

            for t in workers:
                t.join(timeout=30.0)
                assert not t.is_alive()
        finally:
            master.shutdown(timeout_s=5.0)

        assert not errors
        assert len(stats) == num_workers
        assert all(s["rejected_messages"] == 0 for s in stats)
        assert all(s["transport_errors"] == 0 for s in stats)
        assert all(s["overwritten_batches"] == 0 for s in stats)
        assert handler.count == num_workers * logs_per_worker

    def test_burst_load(self, tmp_path: Path):
        """Given a 100 000-log burst through SHM, all records drain without error."""
        config = LoggerConfig(
            path=str(tmp_path / "stress_burst.shm"),
            flush_interval_s=0.01,
            max_batch_messages=5000,
        )
        handler = CountingHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        num_logs = 100_000
        try:
            worker = WorkerLogger(config=config, name="burst-worker")
            payload = b"burst"
            for _ in range(num_logs):
                worker.info(payload)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown(timeout_s=5.0)

        assert worker is not None
        stats = worker.get_transport_stats()
        assert stats["rejected_messages"] == 0
        assert stats["transport_errors"] == 0
        if stats["overwritten_batches"] == 0:
            assert handler.count == num_logs
        else:
            assert handler.count > 0

    def test_memory_stability(self, tmp_path: Path):
        """Given repeated 10 000-log rounds over SHM, RSS growth stays bounded."""
        config = LoggerConfig(
            path=str(tmp_path / "stress_memory.shm"),
            flush_interval_s=0.01,
            max_batch_messages=2000,
        )
        handler = CountingHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        rounds = 6
        logs_per_round = 10_000
        try:
            worker = WorkerLogger(config=config, name="mem-worker")
            for _ in range(logs_per_round):
                worker.info(b"warmup-payload")
            gc.collect()
            mem_after_warmup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

            for _ in range(rounds - 1):
                for _ in range(logs_per_round):
                    worker.info(b"steady-payload")
            gc.collect()
            mem_after_main = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown(timeout_s=5.0)

        assert worker is not None
        assert worker.get_transport_stats()["transport_errors"] == 0
        assert handler.count > 0
        if mem_after_warmup > 0:
            growth = (mem_after_main - mem_after_warmup) / mem_after_warmup
            assert growth < 5.0


class FakeTransport:
    num_rings = 2
    last_insert_dropped = 0
    failed_inserts = 0

    def __init__(self, mode):
        self.mode = mode
        self.closed = False

    def insert(self, payload):
        if self.mode == "error":
            raise OSError("injected insert error")
        if self.mode == "rejected":
            self.failed_inserts += 1
            return False
        self.last_insert_dropped = 3 if self.mode == "overwrite" else 0
        return True

    def close(self):
        self.closed = True
        if self.mode == "close_error":
            raise OSError("injected close error")


@pytest.mark.parametrize(
    "mode,rejected,errors",
    [("rejected", 1, 0), ("error", 1, 1), ("close_error", 0, 1), ("oversized", 1, 0)],
)
def test_worker_rejections_and_errors_remain_visible_after_shutdown(
    tmp_path, monkeypatch, mode, rejected, errors
):
    transport = FakeTransport(mode)
    monkeypatch.setattr(worker_module, "ShmMpscProducer", lambda **kwargs: transport)
    config = LoggerConfig(
        path=str(tmp_path / "worker.shm"),
        flush_interval_s=60,
        max_batch_messages=1,
        max_batch_bytes=16 if mode == "oversized" else 1024,
    )
    worker = WorkerLogger(config=config, name="fault-worker")
    try:
        worker.info(b"x" * 16)
    finally:
        worker.shutdown()
    expected = {
        "rejected_messages": rejected,
        "transport_errors": errors,
        "overwritten_batches": 0,
    }
    assert worker.get_transport_stats() == expected
    worker.shutdown()
    assert worker.get_transport_stats() == expected
    assert transport.closed


def test_sampled_overwrite_diagnostics_preserve_exact_batch_counts(
    tmp_path, monkeypatch, capsys
):
    transport = FakeTransport("overwrite")
    monkeypatch.setattr(worker_module, "ShmMpscProducer", lambda **kwargs: transport)
    config = LoggerConfig(
        path=str(tmp_path / "worker.shm"), flush_interval_s=60, max_batch_messages=1
    )
    worker = WorkerLogger(config=config, name="saturated-worker")
    try:
        for _ in range(16):
            worker.info(b"message")
    finally:
        worker.shutdown()
    assert worker.get_transport_stats() == {
        "rejected_messages": 0,
        "transport_errors": 0,
        "overwritten_batches": 48,
    }
    warnings = [
        line for line in capsys.readouterr().err.splitlines() if "SHM overwrite" in line
    ]
    assert len(warnings) == 5
    assert "dropped 48 older log batches" in warnings[-1]
