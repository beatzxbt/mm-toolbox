"""Shared-memory ring buffer tests.

Layer 3 tests: exercises single- and multi-process behavior, batch semantics,
and header validation for ShmSpscProducer/ShmSpscConsumer.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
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
    ShmSpscConsumer,
    ShmSpscProducer,
    ShmSpscConfig,
)

pytestmark = pytest.mark.skipif(
    os.name != "posix",
    reason="Shared memory ringbuffer requires POSIX support",
)


@pytest.fixture()
def shm_path(tmp_path: Path) -> str:
    """Build a temporary backing file path for SHM ringbuffer tests.

    Args:
        tmp_path: pytest-provided temporary directory path.

    Returns:
        String path to the backing file.
    """
    return str(tmp_path / "shm_ring.bin")


def _consumer_proc(path: str, n: int, q: mp.Queue) -> None:
    """Consume a fixed number of messages and return count plus SHA-256 digest.

    Args:
        path: Filesystem path to the shared memory ringbuffer file.
        n: Number of messages to consume.
        q: Multiprocessing queue used to return results.
    """
    cons = ShmSpscConsumer(path, spin_wait=4096)
    try:
        hasher = hashlib.sha256()
        count = 0
        for _ in range(n):
            msg = cons.consume()
            hasher.update(struct.pack("<Q", len(msg)))
            hasher.update(msg)
            count += 1
        q.put((count, hasher.hexdigest()))
    finally:
        cons.close()


def _spsc_overwrite_producer_proc(
    path: str, ready: MpEvent, stop: MpEvent, count_q: mp.Queue
) -> None:
    """Continuously insert unique 24-byte payloads (32-byte span) into a 256-byte ring."""
    prod = ShmSpscProducer(path, 256, create=False)
    try:
        seq = 1
        # Pre-fill 4 messages so the ring is never empty once ready is signaled.
        for _ in range(4):
            payload = struct.pack(
                "<QQQ", seq, seq ^ 0x5A5A5A5A5A5A5A5A, 0xCAFEBABE12345678
            )
            assert prod.insert(payload)
            seq += 1
        ready.set()
        while not stop.is_set():
            payload = struct.pack(
                "<QQQ", seq, seq ^ 0x5A5A5A5A5A5A5A5A, 0xCAFEBABE12345678
            )
            assert prod.insert(payload)
            seq += 1
        count_q.put(seq - 1)
    finally:
        prod.close()


class TestSharedBytesRingBuffer:
    """Layer 3: Tests for SharedBytesRingBuffer (shm) implementation."""

    def test_basic_send_receive(self, shm_path: str) -> None:
        """Given one payload, When sent and received, Then round-trips correctly."""
        prod = ShmSpscProducer(shm_path, 1 << 16, create=True, unlink_on_close=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            payload = b"hello-world"
            assert prod.insert(payload)
            got = cons.consume()
            assert got == payload
        finally:
            cons.close()
            prod.close()
            assert not os.path.exists(shm_path)

    def test_batch_and_drain(self, shm_path: str) -> None:
        """Given batch insert, When drained, Then order preserved."""
        prod = ShmSpscProducer(shm_path, 1 << 15, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            msgs = [f"m{i}".encode() for i in range(1000)]
            assert prod.insert_batch(msgs)
            got = cons.consume_all()
            assert got == msgs
        finally:
            cons.close()
            prod.close()

    def test_insert_overwrites_oldest(self, shm_path: str) -> None:
        """Given capacity exceeded, When unique payloads inserted, Then oldest overwritten."""
        capacity = 1 << 12
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        cons = ShmSpscConsumer(shm_path)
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
            # Surviving records must be the exact newest suffix in FIFO order.
            assert drained == msgs[-len(drained) :]
        finally:
            cons.close()
            prod.close()

    def test_oversize_rejected(self, shm_path: str) -> None:
        """Given oversized message, When inserted, Then rejected."""
        capacity = 1 << 12
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            oversize = b"z" * (capacity - 7)  # +8 header exceeds
            assert not prod.insert(oversize)
        finally:
            cons.close()
            prod.close()

    def test_batch_then_single_insert_keeps_order(self, shm_path: str) -> None:
        """Given batch then single insert, When consumed, Then order preserved."""
        prod = ShmSpscProducer(shm_path, 1 << 14, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            msgs = [f"m{i}".encode() for i in range(32)]
            assert prod.insert_batch(msgs)
            assert prod.insert(b"tail")
            got = cons.consume_all()
            assert got == msgs + [b"tail"]
        finally:
            cons.close()
            prod.close()

    def test_empty_payload_insert(self, shm_path: str) -> None:
        """Given empty payload, When inserted, Then round-trips correctly."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            msg = b"x" * (capacity - 8)
            assert prod.insert(msg)
            got = cons.consume()
            assert got == msg
        finally:
            cons.close()
            prod.close()

    def test_peekleft_empty_returns_none(self, shm_path: str) -> None:
        """Given empty buffer, When peekleft called, Then returns None."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert cons.peekleft() is None
        finally:
            cons.close()
            prod.close()

    def test_peekright_empty_returns_none(self, shm_path: str) -> None:
        """Given empty buffer, When peekright called, Then returns None."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert cons.peekright() is None
        finally:
            cons.close()
            prod.close()

    def test_insert_batch_empty_list(self, shm_path: str) -> None:
        """Given empty list, When insert_batch called, Then returns True."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        try:
            assert prod.insert_batch([])
        finally:
            prod.close()

    def test_idempotent_close(self, shm_path: str) -> None:
        """Given closed producer, When close called again, Then no crash."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=True)
        prod.close()
        prod.close()
        assert not os.path.exists(shm_path)

    def test_consume_with_yield(self, shm_path: str) -> None:
        """Given consumer waiting before insert, When payload inserted, Then wakes after yield."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, spin_wait=1)
        cons = ShmSpscConsumer(shm_path, spin_wait=1)
        got: list[bytes] = []
        started = threading.Event()

        def waiter() -> None:
            started.set()
            got.append(cons.consume())

        try:
            t = threading.Thread(target=waiter)
            t.start()
            assert started.wait(timeout=2.0)
            time.sleep(0.01)  # Ensure consumer spins and yields on empty ring
            payload = b"hello-after-yield"
            assert prod.insert(payload)
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert got == [payload]
        finally:
            cons.close()
            prod.close()

    def test_attach_rejects_invalid_header(self, shm_path: str) -> None:
        """Given corrupted header, When consumer attaches, Then raises RuntimeError."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=False)
        prod.close()
        try:
            with open(shm_path, "r+b") as handle:
                handle.seek(16)  # mask offset
                handle.write(struct.pack("Q", 123))
            with pytest.raises(RuntimeError):
                ShmSpscConsumer(shm_path)
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_multiprocess_roundtrip(self, shm_path: str) -> None:
        """Given producer in main process and consumer in separate process, Then all messages roundtrip intact."""
        n = 2000
        # 2 MiB capacity guarantees zero overwrite while producer runs ahead of consumer.
        prod = ShmSpscProducer(shm_path, 1 << 21, create=True)
        try:
            q: mp.Queue = mp.Queue()
            p = mp.Process(target=_consumer_proc, args=(shm_path, n, q))
            p.start()

            rng = random.Random(1337)
            expected_hasher = hashlib.sha256()
            for _ in range(n):
                mlen = rng.randint(1, 128)
                msg = bytes(rng.randrange(0, 256) for _ in range(mlen))
                expected_hasher.update(struct.pack("<Q", mlen))
                expected_hasher.update(msg)
                assert prod.insert(msg)

            p.join(timeout=10)
            assert p.exitcode == 0
            assert prod.dropped_count == 0
            got_n, got_digest = q.get(timeout=2)
            assert got_n == n
            assert got_digest == expected_hasher.hexdigest()
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    # --- P0 Critical ---

    def test_insert_roundtrip(self, shm_path: str) -> None:
        """Given insert data, When consumed, Then roundtrips correctly."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert prod.insert(b"hello")
            got = cons.consume()
            assert got == b"hello"
        finally:
            cons.close()
            prod.close()

    def test_create_false_attach(self, shm_path: str) -> None:
        """A new writer attaches after the prior writer releases its lease."""
        prod1 = ShmSpscProducer(shm_path, 1 << 12, create=True)
        assert prod1.insert(b"before-release")
        with pytest.raises(RuntimeError, match="active producer"):
            ShmSpscProducer(shm_path, 1 << 12, create=False)
        prod1.close()
        prod2 = ShmSpscProducer(shm_path, 1 << 12, create=False)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert prod2.insert(b"attached")
            assert cons.consume_all() == [b"before-release", b"attached"]
        finally:
            cons.close()
            prod2.close()

    def test_context_manager_producer(self, shm_path: str) -> None:
        """Given producer as context manager, When exited, Then auto-closed."""
        with ShmSpscProducer(
            shm_path, 1 << 12, create=True, unlink_on_close=True
        ) as prod:
            assert prod.insert(b"ctx")
        assert not os.path.exists(shm_path)

    def test_context_manager_consumer(self, shm_path: str) -> None:
        """Given consumer as context manager, When exited, Then auto-closed."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        try:
            prod.insert(b"ctx")
            with ShmSpscConsumer(shm_path) as cons:
                assert cons.consume() == b"ctx"
        finally:
            prod.close()

    def test_len_property(self, shm_path: str) -> None:
        """Given various operations, When len checked, Then reflects state."""
        capacity = 1 << 12
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        cons = ShmSpscConsumer(shm_path)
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
            # Overwrite case: fill until oldest dropped
            msg = b"x" * (capacity // 8 - 8)
            for _ in range(20):
                assert prod.insert(msg)
            assert len(prod) > 0
        finally:
            cons.close()
            prod.close()

    def test_peekleft_nonempty(self, shm_path: str) -> None:
        """Given populated buffer, When peekleft called, Then returns first item without consuming."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        """Given populated buffer, When peekright called, Then returns last item without consuming."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert prod.insert(b"first")
            assert prod.insert(b"second")
            assert cons.peekright() == b"second"
            assert cons.consume() == b"first"
            assert cons.consume() == b"second"
        finally:
            cons.close()
            prod.close()

    def test_config_validation_empty_path(self) -> None:
        """Given empty path, When creating ShmSpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmSpscConfig(path="", capacity_bytes=1024)

    def test_config_validation_zero_capacity(self) -> None:
        """Given zero capacity, When creating ShmSpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmSpscConfig(path="/tmp/x", capacity_bytes=0)

    def test_config_validation_zero_spin_wait(self) -> None:
        """Given spin_wait=0, When creating ShmSpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmSpscConfig(path="/tmp/x", capacity_bytes=1024, spin_wait=0)

    def test_config_validation_unlink_without_create(self) -> None:
        """Given unlink_on_close=True and create=False, When creating ShmSpscConfig, Then raises ValueError."""
        with pytest.raises(ValueError):
            ShmSpscConfig(
                path="/tmp/x",
                capacity_bytes=1024,
                create=False,
                unlink_on_close=True,
            )

    def test_config_default(self) -> None:
        """Given ShmSpscConfig.default(), When called, Then returns valid config."""
        cfg = ShmSpscConfig.default()
        assert cfg.path == "/tmp/shm_ring.bin"
        assert cfg.capacity_bytes == 1 << 16
        assert cfg.create is True
        assert cfg.unlink_on_close is False
        assert cfg.spin_wait == 1024

    def test_config_kwargs(self) -> None:
        """Given config, When producer_kwargs/consumer_kwargs called, Then correct dicts."""
        cfg = ShmSpscConfig(path="/tmp/x", capacity_bytes=2048, spin_wait=512)
        pkw = cfg.producer_kwargs()
        assert pkw["path"] == "/tmp/x"
        assert pkw["capacity_bytes"] == 2048
        assert pkw["spin_wait"] == 512
        ckw = cfg.consumer_kwargs()
        assert ckw["path"] == "/tmp/x"
        assert ckw["spin_wait"] == 512
        assert "capacity_bytes" not in ckw

    def test_truncated_file_rejected(self, shm_path: str) -> None:
        """Given file smaller than Format 2 header (128 bytes), When consumer attaches, Then rejected."""
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * 32)
        with pytest.raises(RuntimeError):
            ShmSpscConsumer(shm_path)

    # --- P1 Important ---

    def test_spin_wait_small(self, shm_path: str) -> None:
        """Given spin_wait=1 and consumer started before producer, Then yields and consumes cleanly."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, spin_wait=1)
        cons = ShmSpscConsumer(shm_path, spin_wait=1)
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
        """Given spin_wait=65536 and consumer started before producer, Then spins and consumes cleanly."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, spin_wait=65536)
        cons = ShmSpscConsumer(shm_path, spin_wait=65536)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, spin_wait=100)
        cons = ShmSpscConsumer(shm_path, spin_wait=10000)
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

    def test_insert_batch_exceeds_capacity(self, shm_path: str) -> None:
        """Given batch exceeding capacity, When inserted, Then returns False."""
        capacity = 1 << 8
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        try:
            msgs = [b"x" * (capacity - 7)]
            assert not prod.insert_batch(msgs)
        finally:
            prod.close()

    def test_unlink_on_close_false(self, shm_path: str) -> None:
        """Given unlink_on_close=False, When closed, Then file persists."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=False)
        prod.close()
        assert os.path.exists(shm_path)
        os.unlink(shm_path)

    def test_timestamp_properties(self, shm_path: str) -> None:
        """Given various operations, When timestamps checked, Then monotonic."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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

    def test_thread_safety(self, shm_path: str) -> None:
        """Given one thread producing and one consuming 1000 messages, Then all received in exact FIFO order."""
        n = 1000
        expected = [str(i).encode() for i in range(n)]
        prod = ShmSpscProducer(shm_path, 1 << 18, create=True)
        cons = ShmSpscConsumer(shm_path)
        received: list[bytes] = []

        def consumer_thread() -> None:
            for _ in range(n):
                received.append(cons.consume())

        try:
            t = threading.Thread(target=consumer_thread)
            t.start()
            for msg in expected:
                assert prod.insert(msg)
            t.join(timeout=30)
            assert not t.is_alive()
            assert prod.dropped_count == 0
            assert received == expected
        finally:
            cons.close()
            prod.close()

    def test_consume_all_empty(self, shm_path: str) -> None:
        """Given empty buffer, When consume_all called, Then returns empty list."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert cons.consume_all() == []
        finally:
            cons.close()
            prod.close()

    # --- P2 Nice-to-have ---

    def test_invalid_path_oserror(self) -> None:
        """Given invalid path, When creating producer, Then raises OSError."""
        with pytest.raises(OSError):
            ShmSpscProducer("/nonexistent/dir/file", 1 << 12, create=True)

    def test_capacity_bytes_zero_handled(self, shm_path: str) -> None:
        """Given capacity_bytes=0, When creating producer, Then uses pow2_at_least(1)."""
        prod = ShmSpscProducer(shm_path, 0, create=True, unlink_on_close=False)
        try:
            prod.close()
            # Header (128 bytes) + minimum 8-byte capacity
            assert os.path.getsize(shm_path) == 136
        finally:
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_consume_iterable(self, shm_path: str) -> None:
        """Given populated buffer, When consume_iterable called, Then yields FIFO."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            msgs = [b"a", b"b", b"c"]
            prod.insert_batch(msgs)
            unw = cons.unwrapped()
            assert unw == msgs
            assert len(cons) == 3
            assert cons.consume_all() == msgs
        finally:
            cons.close()
            prod.close()

    def test_unwrapped_empty(self, shm_path: str) -> None:
        """Given empty buffer, When unwrapped called, Then returns empty list."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert cons.unwrapped() == []
        finally:
            cons.close()
            prod.close()

    def test_contains(self, shm_path: str) -> None:
        """Given populated buffer, When contains checked, Then correct results."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        cons = ShmSpscConsumer(shm_path)
        try:
            assert not cons.is_full()
            # Fill buffer with messages that leave less than 8 bytes free
            msg = b"x" * (capacity // 4 - 8)
            for _ in range(8):
                prod.insert(msg)
            assert cons.is_full()
        finally:
            cons.close()
            prod.close()

    def test_consumer_clear(self, shm_path: str) -> None:
        """Given populated buffer, When clear called, Then emptied."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True)
        cons = ShmSpscConsumer(shm_path)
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
        prod = ShmSpscProducer(shm_path, capacity, create=True)
        try:
            assert not prod.is_full()
            msg = b"x" * (capacity // 4 - 8)
            for _ in range(8):
                prod.insert(msg)
            assert prod.is_full()
        finally:
            prod.close()


class TestSpscMapCreateErrorPaths:
    """Layer 2 — _map_create error paths for SPSC producer creation."""

    def test_map_create_file_already_exists(self, shm_path: str) -> None:
        """Given existing file, When creating producer, Then OSError raised.

        _map_create uses O_EXCL, so open fails if the backing file already
        exists.
        """
        with open(shm_path, "wb") as f:
            f.write(b"\x00")
        with pytest.raises(OSError, match="open failed"):
            ShmSpscProducer(shm_path, 1 << 12, create=True)


class TestSpscMapAttachValidation:
    """Layer 2 — _map_attach validation paths for SPSC consumer attachment."""

    def test_map_attach_non_regular_file(self, shm_path: str) -> None:
        """Given FIFO path, When consumer attaches, Then RuntimeError raised.

        A FIFO can be opened but is not a regular file, so the S_ISREG check
        in _map_attach is exercised.
        """
        os.mkfifo(shm_path)
        try:
            with pytest.raises(RuntimeError, match="not a regular file"):
                ShmSpscConsumer(shm_path)
        finally:
            os.unlink(shm_path)

    def test_map_attach_bad_permissions(self, shm_path: str) -> None:
        """Given file with wrong permissions, When consumer attaches, Then RuntimeError raised."""
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * 64)
        os.chmod(shm_path, 0o644)
        try:
            with pytest.raises(RuntimeError, match="incorrect permissions"):
                ShmSpscConsumer(shm_path)
        finally:
            os.chmod(shm_path, 0o600)

    def test_map_attach_invalid_capacity_zero(self, shm_path: str) -> None:
        """Given header with capacity=0, When consumer attaches, Then RuntimeError raised."""
        _MAGIC = 0x3253484252
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MAGIC, 0, 0, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (128 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="invalid"):
            ShmSpscConsumer(shm_path)

    def test_map_attach_invalid_mask(self, shm_path: str) -> None:
        """Given header with mask != capacity-1, When consumer attaches, Then RuntimeError raised."""
        _MAGIC = 0x3253484252
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MAGIC, 16, 15, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (128 - len(header)))
        finally:
            os.close(fd)
        # Overwrite mask (offset 16) with invalid value != capacity - 1 (15)
        with open(shm_path, "r+b") as f:
            f.seek(16)
            f.write(struct.pack("Q", 123))
        with pytest.raises(RuntimeError, match="invalid"):
            ShmSpscConsumer(shm_path)

    def test_map_attach_truncated_after_header(self, shm_path: str) -> None:
        """Given file with valid header but too small for capacity, When consumer attaches, Then RuntimeError raised."""
        _MAGIC = 0x3253484252
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", _MAGIC, 1024, 1023, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (128 - len(header)))
        finally:
            os.close(fd)
        # File is only 128 bytes (Format 2 header) but capacity claims 1024 bytes (need 128 + 1024)
        with pytest.raises(RuntimeError, match="too small for header capacity"):
            ShmSpscConsumer(shm_path)

    def test_map_attach_bad_magic(self, shm_path: str) -> None:
        """Given file with wrong magic, When consumer attaches, Then RuntimeError raised."""
        fd = os.open(shm_path, os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            header = struct.pack("QQQQQQQQ", 0xDEADBEEF, 1024, 1023, 0, 0, 0, 0, 0)
            os.write(fd, header + b"\x00" * (128 - len(header)))
        finally:
            os.close(fd)
        with pytest.raises(RuntimeError, match="header mismatch"):
            ShmSpscConsumer(shm_path)


class TestSpscConsumerPeekEdgeCases:
    """Layer 2 — Consumer peekleft/peekright edge cases with corrupted data and concurrent overwrite."""

    def test_peekright_corrupted_message_length(self, shm_path: str) -> None:
        """Given corrupted msg_len > capacity, When peekright called, Then returns None."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=False)
        try:
            prod.insert(b"x")
            # Corrupt the message length at data offset 0 (file offset 128)
            with open(shm_path, "r+b") as f:
                f.seek(128)
                f.write(struct.pack("Q", 0xFFFFFFFFFFFFFFFF))
            with ShmSpscConsumer(shm_path) as cons:
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_peekright_next_pos_exceeds_write(self, shm_path: str) -> None:
        """Given corrupted msg_len making next_pos > write_pos, When peekright called, Then returns None."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=False)
        try:
            prod.insert(b"x")  # Format 2 padded record span = 16 bytes (write_pos = 16)
            # Corrupt msg_len to 100 so padded span = 112 > write_pos = 16
            with open(shm_path, "r+b") as f:
                f.seek(128)
                f.write(struct.pack("Q", 100))
            with ShmSpscConsumer(shm_path) as cons:
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_concurrent_overwrite_peek_never_empty_or_torn(self, shm_path: str) -> None:
        """Under continuous concurrent overwrite, peeks/snapshots stay intact and never falsely empty."""
        prod = ShmSpscProducer(shm_path, 256, create=True, unlink_on_close=False)
        cons = ShmSpscConsumer(shm_path, spin_wait=64)
        stop = threading.Event()
        errors: list[BaseException] = []

        def validate_payload(data: bytes) -> int:
            assert len(data) == 24
            seq, xor_val, magic = struct.unpack("<QQQ", data)
            assert xor_val == (seq ^ 0x5A5A5A5A5A5A5A5A)
            assert magic == 0xCAFEBABE12345678
            return seq

        try:
            # Pre-fill 4 records of span 32 in 256-byte ring (never empty once populated)
            for seq in range(1, 5):
                assert prod.insert(
                    struct.pack(
                        "<QQQ", seq, seq ^ 0x5A5A5A5A5A5A5A5A, 0xCAFEBABE12345678
                    )
                )

            def writer() -> None:
                seq = 5
                try:
                    while not stop.is_set():
                        assert prod.insert(
                            struct.pack(
                                "<QQQ",
                                seq,
                                seq ^ 0x5A5A5A5A5A5A5A5A,
                                0xCAFEBABE12345678,
                            )
                        )
                        seq += 1
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t = threading.Thread(target=writer)
            t.start()
            try:
                for _ in range(300):
                    left = cons.peekleft()
                    right = cons.peekright()
                    snap = cons.unwrapped()
                    count = len(cons)
                    assert left is not None
                    assert right is not None
                    assert len(snap) >= 1
                    assert count >= 1
                    assert not cons.is_empty()
                    validate_payload(left)
                    validate_payload(right)
                    seqs = [validate_payload(item) for item in snap]
                    assert seqs == sorted(seqs)
            finally:
                stop.set()
                t.join(timeout=5.0)
            assert not errors
            assert prod.dropped_count > 0
        finally:
            cons.close()
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

    def test_peekright_empty_after_consume(self, shm_path: str) -> None:
        """Given all messages consumed, When peekright called, Then returns None."""
        prod = ShmSpscProducer(shm_path, 1 << 12, create=True, unlink_on_close=False)
        try:
            prod.insert(b"x")
            with ShmSpscConsumer(shm_path) as cons:
                cons.consume()
                assert cons.peekright() is None
        finally:
            prod.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)


class TestSpscHardeningRegressions:
    """Regression tests for SHM SPSC concurrency, GIL release, fork safety, symlinks, and bounds."""

    def test_multiprocess_overwrite_never_empty_and_bounded_consume_all(
        self, shm_path: str
    ) -> None:
        """Multiprocess concurrent overwrite produces zero false empties and bounded consume_all."""
        init_prod = ShmSpscProducer(shm_path, 256, create=True, unlink_on_close=False)
        init_prod.close()

        ctx = mp.get_context("spawn")
        ready = ctx.Event()
        stop = ctx.Event()
        count_q: mp.Queue = ctx.Queue()
        proc = ctx.Process(
            target=_spsc_overwrite_producer_proc, args=(shm_path, ready, stop, count_q)
        )
        proc.start()
        cons = ShmSpscConsumer(shm_path, spin_wait=64)
        try:
            assert ready.wait(timeout=10.0)

            def check_record(raw: bytes) -> int:
                assert len(raw) == 24
                seq, xor_val, magic = struct.unpack("<QQQ", raw)
                assert xor_val == (seq ^ 0x5A5A5A5A5A5A5A5A)
                assert magic == 0xCAFEBABE12345678
                return seq

            # 1) Never-empty observer checks (C5)
            for _ in range(250):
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
                # Contains check against a snapshot item doesn't crash or tear
                _ = cons.contains(right)

            # 2) Bounded consume_all and consume_all_into under continuous overwrite (C6)
            for _ in range(50):
                batch = cons.consume_all()
                assert 0 <= len(batch) <= 32
                for item in batch:
                    check_record(item)
                # Wait briefly so producer refills the 256-byte ring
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
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            cons.close()
            if os.path.exists(shm_path):
                os.unlink(shm_path)

        assert proc.exitcode == 0
        produced = count_q.get(timeout=2.0)
        assert produced > 10

    def test_consume_into_releases_gil_while_waiting(self, shm_path: str) -> None:
        """Blocking consume_into() releases the GIL so another Python thread can run and insert."""
        with ShmSpscProducer(shm_path, 4096, create=True, unlink_on_close=True) as prod:
            with ShmSpscConsumer(shm_path, spin_wait=64) as cons:
                dst = bytearray(32)
                result: list[int] = []
                started = threading.Event()

                def consumer_thread() -> None:
                    started.set()
                    result.append(cons.consume_into(dst))

                t = threading.Thread(target=consumer_thread)
                t.start()
                assert started.wait(timeout=2.0)
                # Exercise Python bytecode while consumer spins in consume_into()
                acc = sum(range(50_000))
                assert acc == 1_249_975_000
                assert prod.insert(b"gil-released")
                t.join(timeout=5.0)
                assert not t.is_alive()
                assert result == [12]
                assert dst[:12] == b"gil-released"

    def test_fork_child_close_does_not_unlink_parent_file(self, tmp_path: Path) -> None:
        """Forked child closing an inherited producer must neither unlink the file nor drop parent lease."""
        shm_file = str(tmp_path / "fork_spsc.bin")
        script = f"""
import os
from mm_toolbox.ringbuffer.shm import ShmSpscProducer, ShmSpscConsumer

path = {shm_file!r}
prod = ShmSpscProducer(path, 4096, create=True, unlink_on_close=True)
assert prod.insert(b"from-parent-before-fork")
pid = os.fork()
if pid == 0:
    try:
        try:
            prod.insert(b"from-child")
            os._exit(2)
        except RuntimeError:
            pass
        prod.close()
        os._exit(0)
    except BaseException:
        os._exit(3)
_, status = os.waitpid(pid, 0)
assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"child status={{status}}"
assert os.path.exists(path), "child close unlinked parent SHM file!"
assert prod.insert(b"from-parent-after-fork")
with ShmSpscConsumer(path) as cons:
    assert cons.consume_all() == [b"from-parent-before-fork", b"from-parent-after-fork"]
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
        """Symlinks are rejected for create=True, create=False, and consumer attach."""
        real_path = tmp_path / "real_spsc.bin"
        link_path = tmp_path / "link_spsc.bin"

        # create=True targeting a symlink fails (EEXIST/ELOOP)
        os.symlink(str(real_path), str(link_path))
        with pytest.raises(OSError):
            ShmSpscProducer(str(link_path), 4096, create=True)
        os.unlink(link_path)

        # create=False and consumer attach targeting a symlink to a live SHM file fail (ELOOP)
        with ShmSpscProducer(str(real_path), 4096, create=True, unlink_on_close=True):
            os.symlink(str(real_path), str(link_path))
            try:
                with pytest.raises(OSError):
                    ShmSpscConsumer(str(link_path))
                with pytest.raises(OSError):
                    ShmSpscProducer(str(link_path), 4096, create=False)
            finally:
                os.unlink(link_path)

    def test_capacity_bytes_above_2gib_and_bounds_validation(
        self, tmp_path: Path
    ) -> None:
        """capacity_bytes > 2 GiB does not raise 32-bit OverflowError; > 2**62 raises ValueError."""
        missing = str(tmp_path / "missing_large.bin")
        # 3 GiB exceeds 32-bit int; must fail with FileNotFoundError on attach, NOT OverflowError
        with pytest.raises(FileNotFoundError):
            ShmSpscProducer(missing, 3 * (1 << 30), create=False)

        cfg = ShmSpscConfig(path=missing, capacity_bytes=3 * (1 << 30))
        assert cfg.capacity_bytes == 3 * (1 << 30)

        with pytest.raises(ValueError):
            ShmSpscProducer(missing, (1 << 62) + 1, create=True)
        with pytest.raises(ValueError):
            ShmSpscConfig(path=missing, capacity_bytes=(1 << 62) + 1)

    def test_constructor_rejects_unlink_without_create(self, shm_path: str) -> None:
        """ShmSpscProducer raises ValueError when create=False and unlink_on_close=True."""
        with pytest.raises(ValueError, match="unlink_on_close requires create=True"):
            ShmSpscProducer(shm_path, 4096, create=False, unlink_on_close=True)


def test_legacy_spsc_layout_fails_attachment(tmp_path):
    path = tmp_path / "legacy-spsc.bin"
    path.write_bytes(struct.pack("8Q", 0x53484252, 64, 63, 0, 0, 0, 0, 0) + b"\0" * 128)
    path.chmod(0o600)
    with pytest.raises(RuntimeError, match="header mismatch"):
        ShmSpscConsumer(str(path))
