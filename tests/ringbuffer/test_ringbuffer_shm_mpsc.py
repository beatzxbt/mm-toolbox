"""MPSC shared-memory ring buffer tests.

Layer 3 tests: exercises multi-producer single-consumer behavior, batch semantics,
and header validation for the sharded sub-ring architecture.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import os as _os
import random
import struct
import subprocess
import sys
import threading
import time
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

import pytest

from mm_toolbox.ringbuffer.shm import (
    ShmMpscConsumer,
    ShmMpscProducer,
    ShmMpscConfig,
)

pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="Shared memory ringbuffer requires POSIX support",
)


@pytest.fixture()
def shm_path(tmp_path: Path) -> str:
    """Build a temporary backing file path for MPSC SHM ringbuffer tests.

    Args:
        tmp_path: pytest-provided temporary directory path.

    Returns:
        String path to the backing file.
    """
    return str(tmp_path / "shm_mpsc_ring.bin")


def _mpsc_producer_proc(
    path: str, capacity: int, num_rings: int, msgs: list[bytes]
) -> None:
    """Producer helper for multiprocess tests.

    Args:
        path: Filesystem path to the shared memory ringbuffer file.
        capacity: Capacity used at creation time.
        num_rings: Number of sub-rings used at creation time.
        msgs: List of byte messages to insert.
    """
    prod = ShmMpscProducer(path, capacity, num_rings=num_rings, create=False)
    try:
        for msg in msgs:
            prod.insert(msg)
    finally:
        prod.close()


def _mpsc_consumer_proc(path: str, n: int, q: mp.Queue) -> None:
    """Consumer helper for multiprocess tests returning exact messages or digest.

    Args:
        path: Filesystem path to the shared memory ringbuffer file.
        n: Number of messages to consume.
        q: Multiprocessing queue used to return results.
    """
    cons = ShmMpscConsumer(path, spin_wait=4096)
    try:
        got: list[bytes] = []
        for _ in range(n):
            got.append(cons.consume())
        q.put(got)
    finally:
        cons.close()


def _mpsc_overwrite_producer_proc(
    path: str, prod_id: int, ready: MpEvent, stop: MpEvent
) -> None:
    """Continuously insert tagged 24-byte payloads (32-byte span) into one MPSC shard."""
    prod = ShmMpscProducer(path, 512, num_rings=2, create=False)
    try:
        seq = 1
        for _ in range(4):
            payload = struct.pack(
                "<QQQ", prod_id, seq, (prod_id << 32) ^ seq ^ 0xA5A5A5A5A5A5A5A5
            )
            assert prod.insert(payload)
            seq += 1
        ready.set()
        while not stop.is_set():
            payload = struct.pack(
                "<QQQ", prod_id, seq, (prod_id << 32) ^ seq ^ 0xA5A5A5A5A5A5A5A5
            )
            assert prod.insert(payload)
            seq += 1
    finally:
        prod.close()


class TestMpscSharedBytesRingBuffer:
    """Layer 3: Tests for MpscSharedBytesRingBuffer implementation."""

    # --- Basic functionality ---

    def test_basic_send_receive(self, shm_path: str) -> None:
        """Given one payload, When sent and received, Then round-trips correctly."""
        prod = ShmMpscProducer(
            shm_path, 1 << 16, num_rings=4, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            payload = b"hello-world"
            assert prod.insert(payload)
            got = cons.consume()
            assert got == payload
        finally:
            cons.close()
            prod.close()
            assert not os.path.exists(shm_path)

    def test_multiple_producers_single_consumer(self, shm_path: str) -> None:
        """Given two producers, When both insert, Then consumer receives both."""
        prod1 = ShmMpscProducer(
            shm_path, 1 << 16, num_rings=4, create=True, unlink_on_close=False
        )
        prod2 = ShmMpscProducer(shm_path, 1 << 16, num_rings=4, create=False)
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod1.insert(b"from-prod1")
            assert prod2.insert(b"from-prod2")
            msgs = {cons.consume(), cons.consume()}
            assert msgs == {b"from-prod1", b"from-prod2"}
        finally:
            cons.close()
            prod1.close()
            prod2.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_message_ordering_within_subring(self, shm_path: str) -> None:
        """Given single ring, When messages inserted, Then ordering preserved like SPSC."""
        prod = ShmMpscProducer(
            shm_path, 1 << 14, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msgs = [f"m{i}".encode() for i in range(100)]
            for m in msgs:
                assert prod.insert(m)
            got = cons.consume_all()
            assert got == msgs
        finally:
            cons.close()
            prod.close()

    def test_batch_and_drain(self, shm_path: str) -> None:
        """Given batch insert on single sub-ring, When drained, Then order preserved."""
        prod = ShmMpscProducer(
            shm_path, 1 << 15, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msgs = [f"m{i}".encode() for i in range(1000)]
            assert prod.insert_batch(msgs)
            got = cons.consume_all()
            assert got == msgs
        finally:
            cons.close()
            prod.close()

    # --- Edge cases ---

    def test_empty_payload_insert(self, shm_path: str) -> None:
        """Given empty payload, When inserted, Then round-trips correctly."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.insert(b"")
            got = cons.consume()
            assert got == b""
        finally:
            cons.close()
            prod.close()

    def test_exact_capacity_message(self, shm_path: str) -> None:
        """Given message of exactly capacity - 8 bytes, When inserted, Then accepted."""
        capacity = 1 << 12
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msg = b"x" * (capacity - 8)
            assert prod.insert(msg)
            got = cons.consume()
            assert got == msg
        finally:
            cons.close()
            prod.close()

    def test_oversize_rejected(self, shm_path: str) -> None:
        """Given oversized message, When inserted, Then rejected."""
        capacity = 1 << 12
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        try:
            oversize = b"z" * (capacity - 7)
            assert not prod.insert(oversize)
        finally:
            prod.close()

    def test_insert_overwrites_oldest(self, shm_path: str) -> None:
        """Given capacity exceeded, When unique payloads inserted, Then oldest overwritten."""
        capacity = 1 << 12
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            pad = b"x" * (capacity // 8 - 16)
            total = 500
            msgs = [f"{i:08d}".encode() + pad for i in range(total)]
            for msg in msgs:
                assert prod.insert(msg)
            drained = cons.consume_all()
            assert len(drained) > 0
            assert prod.dropped_count > 0
            assert len(drained) + prod.dropped_count == total
            assert drained == msgs[-len(drained) :]
        finally:
            cons.close()
            prod.close()

    def test_insert_batch_empty_list(self, shm_path: str) -> None:
        """Given empty list, When insert_batch called, Then returns True."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        try:
            assert prod.insert_batch([])
        finally:
            prod.close()

    def test_consume_all_empty(self, shm_path: str) -> None:
        """Given empty buffer, When consume_all called, Then returns empty list."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert cons.consume_all() == []
        finally:
            cons.close()
            prod.close()

    def test_peekleft_empty_returns_none(self, shm_path: str) -> None:
        """Given empty buffer, When peekleft called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert cons.peekleft() is None
        finally:
            cons.close()
            prod.close()

    def test_peekright_empty_returns_none(self, shm_path: str) -> None:
        """Given empty buffer, When peekright called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert cons.peekright() is None
        finally:
            cons.close()
            prod.close()

    def test_peekleft_nonempty(self, shm_path: str) -> None:
        """Given populated buffer, When peekleft called, Then returns item without consuming.

        Uses a single ring so ordering is deterministic.
        """
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.insert(b"first")
            assert prod.insert(b"second")
            assert cons.peekleft() == b"first"
            assert cons.consume() == b"first"
            assert cons.consume() == b"second"
        finally:
            cons.close()
            prod.close()

    def test_peekright_nonempty(self, shm_path: str) -> None:
        """Given populated buffer, When peekright called, Then returns last item without consuming.

        Uses a single ring so ordering is deterministic.
        """
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.insert(b"first")
            assert prod.insert(b"second")
            assert cons.peekright() == b"second"
            assert cons.consume() == b"first"
            assert cons.consume() == b"second"
        finally:
            cons.close()
            prod.close()

    # --- Config validation ---

    def test_config_validation_empty_path(self) -> None:
        """Given empty path, When creating ShmMpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmMpscConfig(path="", capacity_bytes=1024)

    def test_config_validation_zero_capacity(self) -> None:
        """Given zero capacity, When creating ShmMpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmMpscConfig(path="/tmp/x", capacity_bytes=0)

    def test_config_validation_negative_num_rings(self) -> None:
        """Given negative num_rings, When creating ShmMpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmMpscConfig(path="/tmp/x", capacity_bytes=1024, num_rings=-1)

    def test_config_validation_zero_spin_wait(self) -> None:
        """Given spin_wait=0, When creating ShmMpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmMpscConfig(path="/tmp/x", capacity_bytes=1024, spin_wait=0)

    def test_config_validation_unlink_without_create(self) -> None:
        """Given unlink_on_close=True and create=False, When creating ShmMpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmMpscConfig(
                path="/tmp/x",
                capacity_bytes=1024,
                create=False,
                unlink_on_close=True,
            )

    def test_config_default(self) -> None:
        """Given ShmMpscConfig.default(), When called, Then returns valid config."""
        cfg = ShmMpscConfig.default()
        assert cfg.path == "/tmp/shm_mpsc_ring.bin"
        assert cfg.capacity_bytes == 1 << 20
        assert cfg.num_rings == 0
        assert cfg.create is True
        assert cfg.unlink_on_close is False
        assert cfg.spin_wait == 1024

    def test_config_kwargs(self) -> None:
        """Given config, When producer_kwargs/consumer_kwargs called, Then correct dicts."""
        cfg = ShmMpscConfig(
            path="/tmp/x", capacity_bytes=2048, num_rings=2, spin_wait=512
        )
        pkw = cfg.producer_kwargs()
        assert pkw["path"] == "/tmp/x"
        assert pkw["capacity_bytes"] == 2048
        assert pkw["num_rings"] == 2
        assert pkw["spin_wait"] == 512
        ckw = cfg.consumer_kwargs()
        assert ckw["path"] == "/tmp/x"
        assert ckw["spin_wait"] == 512
        assert "capacity_bytes" not in ckw

    def test_num_rings_auto_detects(self, shm_path: str) -> None:
        """Given num_rings=0, When creating producer, Then auto-detects CPU count."""
        prod = ShmMpscProducer(
            shm_path, 1 << 16, num_rings=0, create=True, unlink_on_close=True
        )
        try:
            expected = _os.cpu_count() or 4
            assert prod.num_rings == expected
        finally:
            prod.close()

    def test_num_rings_one(self, shm_path: str) -> None:
        """Given num_rings=1, When creating producer, Then degrades to SPSC-like behavior."""
        prod = ShmMpscProducer(
            shm_path, 1 << 16, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.insert(b"solo")
            assert cons.consume() == b"solo"
        finally:
            cons.close()
            prod.close()

    # --- Resource management ---

    def test_idempotent_close(self, shm_path: str) -> None:
        """Given closed producer, When close called again, Then no crash."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        prod.close()
        prod.close()
        assert not os.path.exists(shm_path)

    def test_context_manager_producer(self, shm_path: str) -> None:
        """Given producer as context manager, When exited, Then auto-closed."""
        with ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        ) as prod:
            assert prod.insert(b"ctx")
        assert not os.path.exists(shm_path)

    def test_context_manager_consumer(self, shm_path: str) -> None:
        """Given consumer as context manager, When exited, Then auto-closed."""
        prod = ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=True)
        try:
            prod.insert(b"ctx")
            with ShmMpscConsumer(shm_path) as cons:
                assert cons.consume() == b"ctx"
        finally:
            prod.close()

    def test_len_property(self, shm_path: str) -> None:
        """Given various operations, When len checked, Then reflects state."""
        capacity = 1 << 12
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert len(prod) == 0
            assert prod.insert(b"a")
            assert len(prod) == 1
            assert prod.insert(b"b")
            assert len(prod) == 2
            cons.consume()
            assert len(prod) == 1
            cons.consume()
            assert len(prod) == 0
        finally:
            cons.close()
            prod.close()

    def test_unlink_on_close_false(self, shm_path: str) -> None:
        """Given unlink_on_close=False, When closed, Then file persists."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=False
        )
        prod.close()
        assert os.path.exists(shm_path)
        os.unlink(shm_path)

    # --- Error handling ---

    def test_invalid_path_oserror(self) -> None:
        """Given invalid path, When creating producer, Then raises OSError."""
        with pytest.raises(OSError):
            ShmMpscProducer("/nonexistent/dir/file", 1 << 12, create=True)

    def test_truncated_file_rejected(self, shm_path: str) -> None:
        """Given file smaller than 64 bytes, When consumer attaches, Then rejected."""
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * 32)
        with pytest.raises(RuntimeError):
            ShmMpscConsumer(shm_path)

    def test_corrupted_header_rejected(self, shm_path: str) -> None:
        """Given corrupted header, When consumer attaches, Then raises RuntimeError."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=False
        )
        prod.close()
        try:
            with open(shm_path, "r+b") as f:
                f.seek(8)
                f.write(struct.pack("Q", 0))
            with pytest.raises(RuntimeError):
                ShmMpscConsumer(shm_path)
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_create_false_attach(self, shm_path: str) -> None:
        """Given existing buffer, When attaching with create=False, Then works."""
        prod1 = ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=True)
        try:
            prod2 = ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=False)
            try:
                assert prod2.insert(b"attached")
                cons = ShmMpscConsumer(shm_path)
                try:
                    assert cons.consume() == b"attached"
                finally:
                    cons.close()
            finally:
                prod2.close()
        finally:
            prod1.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_capacity_bytes_zero_handled(self, shm_path: str) -> None:
        """Given capacity_bytes=0, When creating producer, Then Format 2 clamps per-ring capacity to 8 bytes."""
        prod = ShmMpscProducer(
            shm_path, 0, num_rings=1, create=True, unlink_on_close=False
        )
        try:
            assert prod.ring_capacity == 8
            prod.close()
            # Format 2: global header (64) + align_up(sub-ring header 128 + 8, 64) = 64 + 192 = 256
            assert os.path.getsize(shm_path) == 256
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    # --- Timestamp properties ---

    def test_timestamp_properties(self, shm_path: str) -> None:
        """Given various operations, When timestamps checked, Then monotonic."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.latest_insert_time_ns == 0
            assert prod.latest_consume_time_ns == 0
            prod.insert(b"first")
            t1 = prod.latest_insert_time_ns
            assert t1 > 0
            time.sleep(0.001)
            prod.insert(b"second")
            t2 = prod.latest_insert_time_ns
            assert t2 > t1
            cons.consume()
            c1 = cons.latest_consume_time_ns
            assert c1 > 0
            time.sleep(0.001)
            cons.consume()
            c2 = cons.latest_consume_time_ns
            assert c2 > c1
        finally:
            cons.close()
            prod.close()

    # --- Multi-producer scenarios ---

    def test_two_producers_in_threads(self, shm_path: str) -> None:
        """Given two threads producing via separate instances, Then consumer receives all in per-producer FIFO order."""
        n = 500
        expected_p1 = [f"p1-{i}".encode() for i in range(n)]
        expected_p2 = [f"p2-{i}".encode() for i in range(n)]
        prod1 = ShmMpscProducer(
            shm_path, 1 << 18, num_rings=4, create=True, unlink_on_close=False
        )
        prod2 = ShmMpscProducer(shm_path, 1 << 18, num_rings=4, create=False)
        cons = ShmMpscConsumer(shm_path)
        received: list[bytes] = []

        def p1() -> None:
            for msg in expected_p1:
                assert prod1.insert(msg)

        def p2() -> None:
            for msg in expected_p2:
                assert prod2.insert(msg)

        def c() -> None:
            for _ in range(2 * n):
                received.append(cons.consume())

        try:
            tc = threading.Thread(target=c)
            tc.start()
            t1 = threading.Thread(target=p1)
            t2 = threading.Thread(target=p2)
            t1.start()
            t2.start()
            t1.join(timeout=30)
            t2.join(timeout=30)
            tc.join(timeout=30)
            assert not t1.is_alive() and not t2.is_alive() and not tc.is_alive()
            assert prod1.dropped_count == 0
            assert len(received) == 2 * n
            p1_msgs = [m for m in received if m.startswith(b"p1-")]
            p2_msgs = [m for m in received if m.startswith(b"p2-")]
            assert p1_msgs == expected_p1
            assert p2_msgs == expected_p2
        finally:
            cons.close()
            prod1.close()
            prod2.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_different_message_sizes(self, shm_path: str) -> None:
        """Given different message sizes, When inserted, Then all roundtrip."""
        prod = ShmMpscProducer(
            shm_path, 1 << 16, num_rings=4, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msgs = [b"a", b"b" * 10, b"c" * 100, b"d" * 1000]
            for m in msgs:
                assert prod.insert(m)
            got = cons.consume_all()
            assert set(got) == set(msgs)
        finally:
            cons.close()
            prod.close()

    def test_four_producers_multiprocess(self, shm_path: str) -> None:
        """Given four producers in separate processes, Then consumer receives exact payloads in per-producer FIFO order."""
        n_per_prod = 500
        num_prods = 4
        total = n_per_prod * num_prods
        prod_init = ShmMpscProducer(shm_path, 1 << 20, num_rings=4, create=True)
        prod_init.close()

        expected_by_pid = {
            pid: [f"p{pid}-{i}".encode() for i in range(n_per_prod)]
            for pid in range(num_prods)
        }
        procs = []
        for pid in range(num_prods):
            p = mp.Process(
                target=_mpsc_producer_proc,
                args=(shm_path, 1 << 20, 4, expected_by_pid[pid]),
            )
            p.start()
            procs.append(p)

        cons = ShmMpscConsumer(shm_path, spin_wait=4096)
        try:
            received: list[bytes] = []
            for _ in range(total):
                received.append(cons.consume())
            assert cons.dropped_count == 0
            assert len(received) == total
            assert len(set(received)) == total
            for pid in range(num_prods):
                prefix = f"p{pid}-".encode()
                per_prod = [m for m in received if m.startswith(prefix)]
                assert per_prod == expected_by_pid[pid]
        finally:
            cons.close()

        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0

        if os.path.exists(shm_path):
            os.unlink(shm_path)

    def test_eight_producers_stress(self, shm_path: str) -> None:
        """Given eight producers in separate processes, Then consumer receives exact unique payloads in per-producer FIFO order."""
        n_per_prod = 1000
        num_prods = 8
        total = n_per_prod * num_prods
        cons = None
        procs = []
        try:
            prod_init = ShmMpscProducer(shm_path, 1 << 22, num_rings=8, create=True)
            prod_init.close()

            rng = random.Random(1337)
            expected_by_pid: dict[int, list[bytes]] = {}
            for pid in range(num_prods):
                msgs = [
                    struct.pack("<HH", pid, seq)
                    + bytes(rng.randrange(0, 256) for _ in range(rng.randint(1, 124)))
                    for seq in range(n_per_prod)
                ]
                expected_by_pid[pid] = msgs
                p = mp.Process(
                    target=_mpsc_producer_proc,
                    args=(shm_path, 1 << 22, 8, msgs),
                )
                p.start()
                procs.append(p)

            cons = ShmMpscConsumer(shm_path, spin_wait=4096)
            got_by_pid: dict[int, list[bytes]] = {pid: [] for pid in range(num_prods)}
            for _ in range(total):
                msg = cons.consume()
                pid, _ = struct.unpack_from("<HH", msg, 0)
                got_by_pid[pid].append(msg)
            assert cons.dropped_count == 0
            for pid in range(num_prods):
                assert got_by_pid[pid] == expected_by_pid[pid]

            for p in procs:
                p.join(timeout=60)
                assert p.exitcode == 0
        finally:
            if cons is not None:
                cons.close()
            for p in procs:
                if p.is_alive():
                    p.join(timeout=5)
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    # --- Multi-process scenarios ---

    def test_multiprocess_consumer_producers_main(self, shm_path: str) -> None:
        """Given consumer in separate process, Then receives exact messages in FIFO order."""
        n = 1000
        expected = [str(i).encode() for i in range(n)]
        prod = ShmMpscProducer(shm_path, 1 << 20, num_rings=4, create=True)
        try:
            q: mp.Queue = mp.Queue()
            p = mp.Process(target=_mpsc_consumer_proc, args=(shm_path, n, q))
            p.start()

            for msg in expected:
                assert prod.insert(msg)

            p.join(timeout=30)
            assert p.exitcode == 0
            assert prod.dropped_count == 0
            got: list[bytes] = q.get(timeout=5)
            assert got == expected
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_all_separate_processes(self, shm_path: str) -> None:
        """Given all producers and consumer in separate processes, Then exact per-producer FIFO order preserved."""
        n_per_prod = 250
        num_prods = 4
        total = n_per_prod * num_prods
        prod_init = ShmMpscProducer(shm_path, 1 << 20, num_rings=4, create=True)
        prod_init.close()

        expected_by_pid = {
            pid: [f"p{pid}-{i}".encode() for i in range(n_per_prod)]
            for pid in range(num_prods)
        }
        procs = []
        for pid in range(num_prods):
            p = mp.Process(
                target=_mpsc_producer_proc,
                args=(shm_path, 1 << 20, 4, expected_by_pid[pid]),
            )
            p.start()
            procs.append(p)

        q: mp.Queue = mp.Queue()
        cons_p = mp.Process(target=_mpsc_consumer_proc, args=(shm_path, total, q))
        cons_p.start()

        for p in procs:
            p.join(timeout=30)
            assert p.exitcode == 0

        cons_p.join(timeout=30)
        assert cons_p.exitcode == 0
        got: list[bytes] = q.get(timeout=5)
        assert len(got) == total
        assert len(set(got)) == total
        for pid in range(num_prods):
            prefix = f"p{pid}-".encode()
            per_prod = [m for m in got if m.startswith(prefix)]
            assert per_prod == expected_by_pid[pid]

        if os.path.exists(shm_path):
            os.unlink(shm_path)

    # --- Performance / stress ---

    def test_high_throughput_100k(self, shm_path: str) -> None:
        """Given 100K messages across 4 producers, Then exact per-producer FIFO order and counts hold."""
        n = 100_000
        num_prods = 4
        per_prod = n // num_prods
        prod_init = ShmMpscProducer(shm_path, 1 << 22, num_rings=4, create=True)
        prod_init.close()

        procs = []
        for pid in range(num_prods):
            msgs = [struct.pack("<II", pid, seq) for seq in range(per_prod)]
            p = mp.Process(
                target=_mpsc_producer_proc,
                args=(shm_path, 1 << 22, 4, msgs),
            )
            p.start()
            procs.append(p)

        cons = ShmMpscConsumer(shm_path, spin_wait=4096)
        try:
            next_seq = [0] * num_prods
            for _ in range(n):
                raw = cons.consume()
                assert len(raw) == 8
                pid, seq = struct.unpack("<II", raw)
                assert 0 <= pid < num_prods
                assert seq == next_seq[pid]
                next_seq[pid] += 1
            assert cons.dropped_count == 0
            assert next_seq == [per_prod] * num_prods
        finally:
            cons.close()

        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0

        if os.path.exists(shm_path):
            os.unlink(shm_path)

    def test_large_messages_16kb(self, shm_path: str) -> None:
        """Given 16KB messages, When inserted, Then roundtrip correctly."""
        capacity = 1 << 16
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msg = b"x" * (16 * 1024)
            assert prod.insert(msg)
            got = cons.consume()
            assert got == msg
        finally:
            cons.close()
            prod.close()

    def test_insert_batch_exceeds_capacity(self, shm_path: str) -> None:
        """Given batch exceeding capacity, When inserted, Then returns False."""
        capacity = 1 << 8
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        try:
            msgs = [b"x" * (capacity - 7)]
            assert not prod.insert_batch(msgs)
        finally:
            prod.close()

    def test_spin_wait_small(self, shm_path: str) -> None:
        """Given spin_wait=1 and consumer started first, Then yields and consumes cleanly."""
        prod = ShmMpscProducer(
            shm_path,
            1 << 12,
            num_rings=2,
            create=True,
            spin_wait=1,
            unlink_on_close=True,
        )
        cons = ShmMpscConsumer(shm_path, spin_wait=1)
        got: list[bytes] = []
        started = threading.Event()

        def waiter() -> None:
            started.set()
            got.append(cons.consume())

        try:
            t = threading.Thread(target=waiter)
            t.start()
            assert started.wait(timeout=2.0)
            time.sleep(0.01)
            assert prod.insert(b"small")
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert got == [b"small"]
        finally:
            cons.close()
            prod.close()

    def test_spin_wait_large(self, shm_path: str) -> None:
        """Given spin_wait=65536 and consumer started first, Then spins and consumes cleanly."""
        prod = ShmMpscProducer(
            shm_path,
            1 << 12,
            num_rings=2,
            create=True,
            spin_wait=65536,
            unlink_on_close=True,
        )
        cons = ShmMpscConsumer(shm_path, spin_wait=65536)
        got: list[bytes] = []
        started = threading.Event()

        def waiter() -> None:
            started.set()
            got.append(cons.consume())

        try:
            t = threading.Thread(target=waiter)
            t.start()
            assert started.wait(timeout=2.0)
            time.sleep(0.01)
            assert prod.insert(b"large")
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert got == [b"large"]
        finally:
            cons.close()
            prod.close()

    def test_mismatched_spin_wait(self, shm_path: str) -> None:
        """Given mismatched spin_wait and consumer started first, Then interoperate cleanly."""
        prod = ShmMpscProducer(
            shm_path,
            1 << 12,
            num_rings=2,
            create=True,
            spin_wait=100,
            unlink_on_close=True,
        )
        cons = ShmMpscConsumer(shm_path, spin_wait=10000)
        got: list[bytes] = []
        started = threading.Event()

        def waiter() -> None:
            started.set()
            got.append(cons.consume())

        try:
            t = threading.Thread(target=waiter)
            t.start()
            assert started.wait(timeout=2.0)
            time.sleep(0.01)
            assert prod.insert(b"mismatch")
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert got == [b"mismatch"]
        finally:
            cons.close()
            prod.close()

    def test_insert_roundtrip(self, shm_path: str) -> None:
        """Given insert data, When consumed, Then roundtrips correctly."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.insert(b"hello")
            got = cons.consume()
            assert got == b"hello"
        finally:
            cons.close()
            prod.close()

    def test_consume_iterable(self, shm_path: str) -> None:
        """Given populated buffer, When consume_iterable called, Then yields FIFO."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            prod.insert(b"first")
            prod.insert(b"second")
            prod.insert(b"third")
            gen = cons.consume_iterable()
            assert next(gen) == b"first"
            assert next(gen) == b"second"
            assert next(gen) == b"third"
        finally:
            cons.close()
            prod.close()

    @pytest.mark.asyncio
    async def test_aconsume(self, shm_path: str) -> None:
        """Given async consumer, When data available, Then returns asynchronously."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            prod.insert(b"async")
            result = await cons.aconsume()
            assert result == b"async"
        finally:
            cons.close()
            prod.close()

    @pytest.mark.asyncio
    async def test_aconsume_iterable(self, shm_path: str) -> None:
        """Given async iterable consumer, When data available, Then yields asynchronously."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            prod.insert(b"one")
            prod.insert(b"two")
            collected = []
            async for item in cons.aconsume_iterable():
                collected.append(item)
                if len(collected) == 2:
                    break
            assert collected == [b"one", b"two"]
        finally:
            cons.close()
            prod.close()

    def test_unwrapped_matches_consume_all(self, shm_path: str) -> None:
        """Given populated buffer, When unwrapped and consume_all called, Then same results."""
        prod = ShmMpscProducer(
            shm_path, 1 << 14, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            msgs = [b"a", b"b", b"c"]
            prod.insert_batch(msgs)
            unw = cons.unwrapped()
            # With a single ring, order should match
            assert unw == msgs
            assert len(cons) == 3
            assert cons.consume_all() == msgs
        finally:
            cons.close()
            prod.close()

    def test_unwrapped_empty(self, shm_path: str) -> None:
        """Given empty buffer, When unwrapped called, Then returns empty list."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert cons.unwrapped() == []
        finally:
            cons.close()
            prod.close()

    def test_contains(self, shm_path: str) -> None:
        """Given populated buffer, When contains checked, Then correct results."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            prod.insert(b"hello")
            assert cons.contains(b"hello")
            assert b"hello" in cons
            assert not cons.contains(b"missing")
            assert b"missing" not in cons
        finally:
            cons.close()
            prod.close()

    def test_consumer_is_empty(self, shm_path: str) -> None:
        """Given various states, When is_empty checked, Then reflects buffer state."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert cons.is_empty()
            prod.insert(b"x")
            assert not cons.is_empty()
            cons.consume()
            assert cons.is_empty()
        finally:
            cons.close()
            prod.close()

    def test_consumer_is_full(self, shm_path: str) -> None:
        """Given full buffer, When is_full checked, Then returns True."""
        capacity = 1 << 8
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert not cons.is_full()
            msg = b"x" * (capacity // 4 - 8)
            for _ in range(8):
                prod.insert(msg)
            assert cons.is_full()
        finally:
            cons.close()
            prod.close()

    def test_consumer_clear(self, shm_path: str) -> None:
        """Given populated buffer, When clear called, Then emptied."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            prod.insert_batch([b"a", b"b", b"c"])
            cons.clear()
            assert cons.is_empty()
            assert len(cons) == 0
        finally:
            cons.close()
            prod.close()

    def test_producer_is_empty(self, shm_path: str) -> None:
        """Given various states, When producer is_empty checked, Then reflects buffer state."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=2, create=True, unlink_on_close=True
        )
        cons = ShmMpscConsumer(shm_path)
        try:
            assert prod.is_empty()
            prod.insert(b"x")
            assert not prod.is_empty()
            cons.consume()
            assert prod.is_empty()
        finally:
            cons.close()
            prod.close()

    def test_producer_is_full(self, shm_path: str) -> None:
        """Given full buffer, When producer is_full checked, Then returns True."""
        capacity = 1 << 8
        prod = ShmMpscProducer(
            shm_path, capacity, num_rings=1, create=True, unlink_on_close=True
        )
        try:
            assert not prod.is_full()
            msg = b"x" * (capacity // 4 - 8)
            for _ in range(8):
                prod.insert(msg)
            assert prod.is_full()
        finally:
            prod.close()


class TestMpscMapCreateErrorPaths:
    """Layer 2 — _map_create error paths for MPSC producer creation."""

    def test_map_create_file_already_exists(self, shm_path: str) -> None:
        """Given existing file, When creating MPSC producer, Then OSError raised."""
        with open(shm_path, "wb") as f:
            f.write(b"\x00")
        with pytest.raises(OSError, match="open failed"):
            ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=True)


class TestMpscMapAttachValidation:
    """Layer 2 — _map_attach validation paths for MPSC consumer attachment."""

    def test_map_attach_non_regular_file(self, shm_path: str) -> None:
        """Given FIFO path, When MPSC producer attaches, Then RuntimeError raised.

        A FIFO can be opened but is not a regular file, so the S_ISREG check
        in producer _map_attach is exercised.
        """
        os.mkfifo(shm_path)
        try:
            with pytest.raises(RuntimeError, match="not a regular file"):
                ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=False)
        finally:
            os.unlink(shm_path)

    def test_map_attach_bad_permissions(self, shm_path: str) -> None:
        """Given file with wrong permissions, When MPSC producer attaches, Then RuntimeError raised."""
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * 64)
        os.chmod(shm_path, 0o644)
        try:
            with pytest.raises(RuntimeError, match="incorrect permissions"):
                ShmMpscProducer(shm_path, 1 << 12, num_rings=2, create=False)
        finally:
            os.chmod(shm_path, 0o600)

    def test_map_attach_invalid_num_rings_zero(self, shm_path: str) -> None:
        """Given global header with num_rings=0, When consumer attaches, Then RuntimeError raised."""
        _MPSC_MAGIC = 0x3253484D50
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MPSC_MAGIC, 0, 1024, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (64 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="invalid"):
            ShmMpscConsumer(shm_path)

    def test_map_attach_invalid_ring_capacity(self, shm_path: str) -> None:
        """Given global header with ring_capacity=0, When consumer attaches, Then RuntimeError raised."""
        _MPSC_MAGIC = 0x3253484D50
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MPSC_MAGIC, 2, 0, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (64 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="invalid"):
            ShmMpscConsumer(shm_path)

    def test_map_attach_non_power_of_two_ring_capacity(self, shm_path: str) -> None:
        """Given global header with non-power-of-two ring_capacity, When consumer attaches, Then RuntimeError raised."""
        _MPSC_MAGIC = 0x3253484D50
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MPSC_MAGIC, 2, 100, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (64 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="invalid"):
            ShmMpscConsumer(shm_path)

    def test_map_attach_truncated_after_global_header(self, shm_path: str) -> None:
        """Given file with valid global header but too small for sub-rings, When consumer attaches, Then RuntimeError raised."""
        _MPSC_MAGIC = 0x3253484D50
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MPSC_MAGIC, 4, 1024, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (64 - len(header)))
        finally:
            os.close(fd)
        # File is only 64 bytes but needs 64 + 4 * stride (much larger)
        with pytest.raises(RuntimeError, match="too small for capacity"):
            ShmMpscConsumer(shm_path)

    def test_map_attach_bad_magic(self, shm_path: str) -> None:
        """Given file with wrong magic, When MPSC consumer attaches, Then RuntimeError raised."""
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", 0xDEADBEEF, 2, 1024, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (64 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="header mismatch"):
            ShmMpscConsumer(shm_path)


class TestMpscPerRingCapacity:
    """Layer 2 — MPSC per-ring capacity clamping behaviour."""

    def test_per_ring_capacity_clamped_to_minimum(self, shm_path: str) -> None:
        """Given capacity_bytes < num_rings * 8, When creating producer, Then Format 2 clamps per-ring capacity to 8 bytes."""
        prod = ShmMpscProducer(
            shm_path, 1, num_rings=2, create=True, unlink_on_close=False
        )
        try:
            assert prod.ring_capacity == 8
            prod.close()
            # Format 2: global header (64) + 2 * align_up(sub-ring header 128 + 8, 64) = 64 + 2*192 = 448
            assert os.path.getsize(shm_path) == 448
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)


class TestMpscConsumerPeekEdgeCases:
    """Layer 2 — MPSC consumer peekleft/peekright edge cases with corrupted data."""

    def test_peekright_corrupted_message_length(self, shm_path: str) -> None:
        """Given corrupted msg_len > capacity, When peekright called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=False
        )
        try:
            prod.insert(b"x")
            # Format 2: MPSC global header = 64 bytes, sub-ring header = 128 bytes, data starts at 192
            with open(shm_path, "r+b") as f:
                f.seek(192)
                f.write(struct.pack("Q", 0xFFFFFFFFFFFFFFFF))
            with ShmMpscConsumer(shm_path) as cons:
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_peekright_next_pos_exceeds_write(self, shm_path: str) -> None:
        """Given corrupted msg_len making next_pos > write_pos, When peekright called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=False
        )
        try:
            prod.insert(b"x")  # Format 2 padded record span = 16 bytes in sub-ring
            with open(shm_path, "r+b") as f:
                f.seek(192)
                f.write(struct.pack("Q", 100))
            with ShmMpscConsumer(shm_path) as cons:
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_peekleft_empty_after_consume(self, shm_path: str) -> None:
        """Given all messages consumed, When peekleft called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=False
        )
        try:
            prod.insert(b"x")
            with ShmMpscConsumer(shm_path) as cons:
                cons.consume()
                assert cons.peekleft() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_peekright_empty_after_consume(self, shm_path: str) -> None:
        """Given all messages consumed, When peekright called, Then returns None."""
        prod = ShmMpscProducer(
            shm_path, 1 << 12, num_rings=1, create=True, unlink_on_close=False
        )
        try:
            prod.insert(b"x")
            with ShmMpscConsumer(shm_path) as cons:
                cons.consume()
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)


class TestMpscHardeningRegressions:
    """Regression tests for MPSC peekright, concurrent overwrite, GIL release, fork safety, symlinks, and bounds."""

    def test_multishard_peekleft_and_peekright_match_unwrapped(
        self, shm_path: str
    ) -> None:
        """Across multiple shards and rotated _next_ring, peekleft==unwrapped()[0] and peekright==unwrapped()[-1]."""
        with ShmMpscProducer(
            shm_path, 4096, num_rings=3, create=True, unlink_on_close=True
        ) as p0:
            with ShmMpscProducer(shm_path, 4096, num_rings=3, create=False) as p1:
                with ShmMpscProducer(shm_path, 4096, num_rings=3, create=False) as p2:
                    with ShmMpscConsumer(shm_path) as cons:
                        assert p0.insert_batch([b"s0-a", b"s0-b"])
                        assert p1.insert_batch([b"s1-a", b"s1-b"])
                        assert p2.insert_batch([b"s2-a", b"s2-b"])

                        snap = cons.unwrapped()
                        assert len(snap) == 6
                        assert cons.peekleft() == snap[0]
                        assert cons.peekright() == snap[-1]

                        # Rotate _next_ring via consume() and re-verify
                        _ = cons.consume()
                        snap2 = cons.unwrapped()
                        assert len(snap2) == 5
                        assert cons.peekleft() == snap2[0]
                        assert cons.peekright() == snap2[-1]

                        # Drain shard at the end and verify peekright falls back to prior non-empty shard
                        _ = cons.consume()
                        snap3 = cons.unwrapped()
                        assert cons.peekleft() == snap3[0]
                        assert cons.peekright() == snap3[-1]

    def test_multiprocess_overwrite_never_empty_and_bounded_consume_all(
        self, shm_path: str
    ) -> None:
        """Multiprocess MPSC concurrent overwrite yields zero false empties and bounded consume_all."""
        init_prod = ShmMpscProducer(
            shm_path, 512, num_rings=2, create=True, unlink_on_close=False
        )
        init_prod.close()

        ctx = mp.get_context("spawn")
        ready0 = ctx.Event()
        ready1 = ctx.Event()
        stop = ctx.Event()
        p0 = ctx.Process(
            target=_mpsc_overwrite_producer_proc, args=(shm_path, 0, ready0, stop)
        )
        p1 = ctx.Process(
            target=_mpsc_overwrite_producer_proc, args=(shm_path, 1, ready1, stop)
        )
        p0.start()
        p1.start()
        cons = ShmMpscConsumer(shm_path, spin_wait=64)
        try:
            assert ready0.wait(timeout=10.0)
            assert ready1.wait(timeout=10.0)

            def check_record(raw: bytes) -> None:
                assert len(raw) == 24
                pid, seq, tag = struct.unpack("<QQQ", raw)
                assert pid in (0, 1)
                assert tag == ((pid << 32) ^ seq ^ 0xA5A5A5A5A5A5A5A5)

            for _ in range(200):
                assert len(cons) >= 1
                assert not cons.is_empty()
                snap = cons.unwrapped()
                assert len(snap) >= 1
                left = cons.peekleft()
                right = cons.peekright()
                assert left is not None
                assert right is not None
                check_record(left)
                check_record(right)

            for _ in range(40):
                batch = cons.consume_all()
                assert 0 <= len(batch) <= 64
                for item in batch:
                    check_record(item)
                while cons.is_empty():
                    time.sleep(0.0005)
                bufs = [bytearray(32) for _ in range(4)]
                n_copied = cons.consume_all_into(bufs)
                assert 1 <= n_copied <= 4
                for idx in range(n_copied):
                    check_record(bytes(bufs[idx][:24]))
                while cons.is_empty():
                    time.sleep(0.0005)
        finally:
            stop.set()
            for proc in (p0, p1):
                proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            cons.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

        assert p0.exitcode == 0 and p1.exitcode == 0

    def test_consume_into_releases_gil_while_waiting(self, shm_path: str) -> None:
        """Blocking MPSC consume_into() releases the GIL so another Python thread can produce."""
        with ShmMpscProducer(
            shm_path, 4096, num_rings=2, create=True, unlink_on_close=True
        ) as prod:
            with ShmMpscConsumer(shm_path, spin_wait=64) as cons:
                dst = bytearray(32)
                result: list[int] = []
                started = threading.Event()

                def consumer_thread() -> None:
                    started.set()
                    result.append(cons.consume_into(dst))

                t = threading.Thread(target=consumer_thread)
                t.start()
                assert started.wait(timeout=2.0)
                acc = sum(range(50_000))
                assert acc == 1_249_975_000
                assert prod.insert(b"mpsc-gil-ok")
                t.join(timeout=5.0)
                assert not t.is_alive()
                assert result == [11]
                assert dst[:11] == b"mpsc-gil-ok"

    def test_fork_child_close_does_not_unlink_parent_file(self, tmp_path: Path) -> None:
        """Forked child closing an inherited MPSC producer does not unlink parent file or release shard."""
        shm_file = str(tmp_path / "fork_mpsc.bin")
        script = f"""
import os
from mm_toolbox.ringbuffer.shm import ShmMpscProducer, ShmMpscConsumer

path = {shm_file!r}
prod = ShmMpscProducer(path, 4096, num_rings=1, create=True, unlink_on_close=True)
assert prod.insert(b"parent-before")
pid = os.fork()
if pid == 0:
    try:
        try:
            prod.insert(b"child-write")
            os._exit(2)
        except RuntimeError:
            pass
        prod.close()
        os._exit(0)
    except BaseException:
        os._exit(3)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status={{status}}"
assert os.path.exists(path), "child close unlinked parent MPSC SHM file!"
# Single-shard claim must still belong to parent (another attach must fail)
try:
    ShmMpscProducer(path, 4096, num_rings=1, create=False)
    raise AssertionError("parent shard lease was erroneously released by child")
except RuntimeError:
    pass
assert prod.insert(b"parent-after")
with ShmMpscConsumer(path) as cons:
    assert cons.consume_all() == [b"parent-before", b"parent-after"]
prod.close()
assert not os.path.exists(path), "parent close should unlink file"
"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_o_nofollow_rejects_symlinks(self, tmp_path: Path) -> None:
        """Symlinks are rejected for MPSC create=True, create=False, and consumer attach."""
        real_path = tmp_path / "real_mpsc.bin"
        link_path = tmp_path / "link_mpsc.bin"

        os.symlink(str(real_path), str(link_path))
        with pytest.raises(OSError):
            ShmMpscProducer(str(link_path), 4096, num_rings=2, create=True)
        os.unlink(link_path)

        with ShmMpscProducer(
            str(real_path), 4096, num_rings=2, create=True, unlink_on_close=True
        ):
            os.symlink(str(real_path), str(link_path))
            try:
                with pytest.raises(OSError):
                    ShmMpscConsumer(str(link_path))
                with pytest.raises(OSError):
                    ShmMpscProducer(str(link_path), 4096, num_rings=2, create=False)
            finally:
                os.unlink(link_path)

    def test_capacity_bytes_above_2gib_and_bounds_validation(
        self, tmp_path: Path
    ) -> None:
        """capacity_bytes > 2 GiB does not raise 32-bit OverflowError; > 2**62 raises ValueError."""
        missing = str(tmp_path / "missing_large_mpsc.bin")
        with pytest.raises(FileNotFoundError):
            ShmMpscProducer(missing, 3 * (1 << 30), num_rings=2, create=False)

        cfg = ShmMpscConfig(path=missing, capacity_bytes=3 * (1 << 30), num_rings=2)
        assert cfg.capacity_bytes == 3 * (1 << 30)

        with pytest.raises(ValueError):
            ShmMpscProducer(missing, (1 << 62) + 1, num_rings=2, create=True)
        with pytest.raises(ValueError):
            ShmMpscConfig(path=missing, capacity_bytes=(1 << 62) + 1, num_rings=2)

    def test_constructor_rejects_unlink_without_create(self, shm_path: str) -> None:
        """ShmMpscProducer raises ValueError when create=False and unlink_on_close=True."""
        with pytest.raises(ValueError, match="unlink_on_close requires create=True"):
            ShmMpscProducer(
                shm_path, 4096, num_rings=2, create=False, unlink_on_close=True
            )


def _competing_producer(path, barrier, release, results):
    barrier.wait(timeout=10)
    try:
        producer = ShmMpscProducer(path, 0, create=False)
    except RuntimeError as exc:
        results.put((False, str(exc)))
        return
    try:
        results.put((True, producer.insert(b"winner")))
        release.wait(timeout=10)
    finally:
        producer.close()


def test_mpsc_exhaustion_release_and_writer_churn(tmp_path):
    path = str(tmp_path / "leases.bin")
    with ShmMpscProducer(path, 4096, num_rings=2) as owner:
        with ShmMpscConsumer(path) as consumer:
            assert owner.insert(b"master")
            worker = ShmMpscProducer(path, 0, create=False)
            try:
                assert worker.insert(b"first-worker")
                for _ in range(3):
                    with pytest.raises(RuntimeError, match="capacity exhausted"):
                        ShmMpscProducer(path, 0, create=False)
            finally:
                worker.close()
            for number in range(20):
                with ShmMpscProducer(path, 0, create=False) as worker:
                    assert worker.insert(str(number).encode())
            got = consumer.consume_all()
            assert len(got) == 22
            assert set(got) == {b"master", b"first-worker"} | {
                str(i).encode() for i in range(20)
            }
            assert owner.dropped_count == 0


def test_mpsc_simultaneous_process_claims_are_exclusive(tmp_path):
    path = str(tmp_path / "competing.bin")
    context = mp.get_context("spawn")
    barrier = context.Barrier(4)
    release = context.Event()
    results = context.Queue()
    processes = []
    with ShmMpscProducer(path, 4096, num_rings=2) as owner:
        try:
            for _ in range(3):
                process = context.Process(
                    target=_competing_producer, args=(path, barrier, release, results)
                )
                process.start()
                processes.append(process)
            barrier.wait(timeout=10)
            outcomes = [results.get(timeout=10) for _ in processes]
            assert sum(success for success, _ in outcomes) == 1
            assert all(
                detail is True if success else "capacity exhausted" in detail
                for success, detail in outcomes
            )
        finally:
            release.set()
            for process in processes:
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=2)
        assert all(process.exitcode == 0 for process in processes)
        with ShmMpscConsumer(path) as consumer:
            assert consumer.consume_all() == [b"winner"]
        with ShmMpscProducer(path, 0, create=False) as replacement:
            assert replacement.insert(b"released")
        assert owner.dropped_count == 0


def test_legacy_mpsc_layout_fails_attachment(tmp_path):
    path = tmp_path / "legacy-mpsc.bin"
    path.write_bytes(struct.pack("8Q", 0x53484D50, 1, 64, 0, 0, 0, 0, 0) + b"\0" * 128)
    path.chmod(0o600)
    with pytest.raises(RuntimeError, match="header mismatch"):
        ShmMpscConsumer(str(path))
