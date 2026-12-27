"""Tests for BytesRingBuffer implementation.

Layer 2 tests: validate BytesRingBuffer and BytesRingBufferFast functionality
including initialization, batch operations, peek/consume, binary data handling,
async operations, insert_char/consume_into, timestamps, and edge cases.
"""

import asyncio
import gc
import math
import sys
import time
from typing import Any, cast

import pytest

from mm_toolbox.ringbuffer.bytes import BytesRingBuffer, BytesRingBufferFast


class TestBytesRingBufferBasics:
    """Layer 1: Test basic BytesRingBuffer functionality."""

    def test_initialization(self):
        """Given valid capacity, When creating BytesRingBuffer, Then empty book initialized."""
        rb = BytesRingBuffer(5)
        assert rb.is_empty()
        assert not rb.is_full()
        assert len(rb) == 0

    def test_capacity_validation(self):
        """Given invalid capacity, When creating BytesRingBuffer, Then raises ValueError."""
        with pytest.raises(ValueError):
            BytesRingBuffer(0)
        with pytest.raises(ValueError):
            BytesRingBuffer(-1)

    def test_power_of_2_capacity_rounding(self):
        """Given non-power-of-2 capacity, When creating BytesRingBuffer, Then rounded up."""
        test_cases = [(3, 4), (5, 8), (10, 16), (16, 16), (17, 32)]

        for requested, expected in test_cases:
            rb = BytesRingBuffer(requested)
            # Test indirectly by filling beyond requested capacity
            data = [f"item_{i}".encode() for i in range(expected + 2)]
            rb.insert_batch(data)
            assert len(rb.unwrapped()) == expected

    def test_bytes_operations(self):
        """Given various bytes objects, When inserted, Then stored correctly."""
        rb = BytesRingBuffer(5)

        # Test different bytes formats
        test_data = [
            b"simple",
            b"unicode_string",
            b"\x00\x01\x02\x03",  # binary data
            b"",  # empty bytes
            "emoji_🚀".encode(),
        ]

        for data in test_data:
            rb.insert(data)

        assert len(rb) == 5
        unwrapped = rb.unwrapped()
        assert unwrapped == test_data

    def test_batch_operations(self):
        """Given batch data, When insert_batch called, Then stores correctly."""
        rb = BytesRingBuffer(4)

        batch_data = [b"a", b"b", b"c"]
        rb.insert_batch(batch_data)
        assert rb.unwrapped() == batch_data

        # Test batch with overflow
        large_batch = [f"item_{i}".encode() for i in range(10)]
        rb.clear()
        rb.insert_batch(large_batch)
        # Should keep last 4 elements (capacity = 4)
        expected = large_batch[-4:]
        assert rb.unwrapped() == expected

    def test_peek_and_consume_operations(self):
        """Given populated buffer, When peek/consume called, Then FIFO order respected."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"first", b"second", b"third"])

        # Test peek operations
        assert rb.peekleft() == b"first"
        assert rb.peekright() == b"third"

        # Test consume (should return oldest)
        consumed = rb.consume()
        assert consumed == b"first"
        assert len(rb) == 2

        # Test consume_all
        remaining = rb.consume_all()
        assert remaining == [b"second", b"third"]
        assert rb.is_empty()

    def test_contains_operations(self):
        """Given populated buffer, When membership tested, Then correct results."""
        rb = BytesRingBuffer(5)
        data = [b"alpha", b"beta", b"gamma"]
        rb.insert_batch(data)

        # Test contains
        assert b"alpha" in rb
        assert b"beta" in rb
        assert b"gamma" in rb
        assert b"missing" not in rb


class TestBytesRingBufferSpecialCases:
    """Layer 2: Test bytes-specific functionality."""

    def test_empty_bytes_handling(self):
        """Given empty bytes, When inserted, Then stored correctly."""
        rb = BytesRingBuffer(3)

        empty_data = [b"", b"non_empty", b""]
        rb.insert_batch(empty_data)

        unwrapped = rb.unwrapped()
        assert unwrapped == empty_data
        assert b"" in rb

    def test_large_bytes_objects(self):
        """Given large bytes objects, When inserted, Then stored correctly."""
        rb = BytesRingBuffer(3)

        large_bytes: list[bytes] = [
            b"x" * 1000,
            b"y" * 5000,
            ("large_unicode_" * 100 + "🚀" * 50).encode("utf-8"),
        ]

        rb.insert_batch(large_bytes)
        unwrapped = rb.unwrapped()
        assert len(unwrapped) == 3
        assert unwrapped[0] == b"x" * 1000
        assert unwrapped[1] == b"y" * 5000
        assert len(unwrapped[2]) > 1000  # Large unicode string

    def test_binary_data_handling(self):
        """Given binary data, When inserted, Then stored correctly."""
        rb = BytesRingBuffer(5)

        binary_data = [
            bytes([0, 1, 2, 3, 4]),
            bytes([255, 254, 253]),
            b"\x80\x81\x82",
            bytes(range(256))[:50],  # First 50 bytes
        ]

        rb.insert_batch(binary_data)
        unwrapped = rb.unwrapped()

        assert len(unwrapped) == 4
        for original, retrieved in zip(binary_data, unwrapped, strict=False):
            assert original == retrieved

    def test_string_encoding_compatibility(self):
        """Given unicode strings, When encoded and inserted, Then roundtrip correct."""
        rb = BytesRingBuffer(5)

        # Test various encodings
        test_strings = ["hello", "café", "🚀🌟", "中文", "العربية"]

        for string in test_strings:
            encoded = string.encode("utf-8")
            rb.insert(encoded)

        unwrapped = rb.unwrapped()
        assert len(unwrapped) == 5

        # Verify we can decode back
        for original, stored in zip(test_strings, unwrapped, strict=False):
            assert stored.decode("utf-8") == original


class TestBytesRingBufferAsyncFunctionality:
    """Layer 3: Test async functionality for BytesRingBuffer."""

    @pytest.mark.asyncio
    async def test_async_consume_basic(self):
        """Given async consumer waiting, When data inserted, Then consumer wakes."""
        rb = BytesRingBuffer(5, disable_async=False)

        async def waiter():
            return await rb.aconsume()

        # Start waiting before inserting
        task = asyncio.create_task(waiter())
        await asyncio.sleep(0.01)

        # Insert item - should wake up the waiter
        rb.insert(b"async_test")
        result = await asyncio.wait_for(task, timeout=1.0)
        assert result == b"async_test"

    @pytest.mark.asyncio
    async def test_async_consume_iterable(self):
        """Given async iterable consumer, When producer feeds data, Then all consumed."""
        rb = BytesRingBuffer(5, disable_async=False)

        collected = []

        async def producer():
            for i in range(3):
                await asyncio.sleep(0.01)
                rb.insert(f"bytes_{i}".encode())

        async def consumer():
            async for item in rb.aconsume_iterable():
                collected.append(item)
                if len(collected) == 3:
                    break

        # Run producer and consumer concurrently
        producer_task = asyncio.create_task(producer())
        consumer_task = asyncio.create_task(consumer())

        await asyncio.wait_for(
            asyncio.gather(producer_task, consumer_task), timeout=3.0
        )

        expected = [b"bytes_0", b"bytes_1", b"bytes_2"]
        assert collected == expected


class TestBytesRingBufferFast:
    """Layer 2: Test BytesRingBufferFast behavior."""

    def test_consume_is_fifo(self):
        """Given multiple items, When consumed, Then oldest returned first."""
        rb = BytesRingBufferFast(max_capacity=4, disable_async=True)
        rb.insert_batch([b"first", b"second", b"third"])

        assert rb.consume() == b"first"
        assert rb.consume() == b"second"
        assert rb.consume() == b"third"

    def test_oversize_items_raise(self):
        """Given oversized item, When inserted, Then raises ValueError."""
        rb = BytesRingBufferFast(
            max_capacity=4,
            expected_item_size=4,
            buffer_percent=0.0,
            disable_async=True,
        )

        with pytest.raises(ValueError, match="exceeds slot size"):
            rb.insert(b"12345")

    @pytest.mark.asyncio
    async def test_async_disabled_mode(self):
        """Given async disabled, When aconsume called, Then raises RuntimeError."""
        rb = BytesRingBuffer(5, disable_async=True)

        with pytest.raises(RuntimeError, match="Async operations are disabled"):
            await rb.aconsume()

    @pytest.mark.asyncio
    async def test_async_consume_with_existing_data(self):
        """Given existing data, When aconsume called, Then returns immediately."""
        rb = BytesRingBuffer(5, disable_async=False)

        # Pre-populate with data
        rb.insert_batch([b"existing_1", b"existing_2"])

        # aconsume should immediately return without waiting
        result = await asyncio.wait_for(rb.aconsume(), timeout=0.1)
        assert result == b"existing_1"  # Should get the oldest item

    @pytest.mark.asyncio
    async def test_fast_async_consume_with_existing_data_fifo(self):
        """Given existing data in fast buffer, When aconsume called, Then oldest first."""
        rb = BytesRingBufferFast(max_capacity=4, disable_async=False)
        rb.insert_batch([b"existing_1", b"existing_2"])

        result = await asyncio.wait_for(rb.aconsume(), timeout=0.1)
        assert result == b"existing_1"


class TestBytesRingBufferInsertChar:
    """Python callers use the length-safe bytes insertion methods."""

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    @pytest.mark.parametrize(
        "data, length",
        [(b"", 0), (b"abc", -1), (b"abc", 4), (b"abc", 128)],
    )
    def test_raw_pointer_insertion_is_not_python_callable(
        self, buffer_type, data: bytes, length: int
    ) -> None:
        """Pointer plus length methods are Cython-only, including bad lengths."""
        rb = buffer_type(4, disable_async=True)

        assert not hasattr(rb, "insert_char")
        with pytest.raises(AttributeError):
            rb.insert_char(data, length)

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    def test_safe_insert_handles_empty_and_nonempty_bytes(self, buffer_type) -> None:
        """The supported Python API derives copy lengths from bytes objects."""
        rb = buffer_type(4, disable_async=True)

        assert rb.insert(b"") is True
        assert rb.insert(b"hello") is True
        assert rb.consume_all() == [b"", b"hello"]

    def test_fast_safe_insert_rejects_oversized_bytes(self) -> None:
        """The fast buffer validates actual bytes length against its slot."""
        rb = BytesRingBufferFast(
            4,
            expected_item_size=4,
            buffer_percent=0.0,
            disable_async=True,
        )

        with pytest.raises(ValueError, match="exceeds slot size"):
            rb.insert(b"12345")


class TestBytesRingBufferConsumeInto:
    """Layer 2: Test consume_into on BytesRingBuffer and BytesRingBufferFast."""

    def test_consume_into_basic_bytes_ringbuffer(self):
        """Given destination buffer, When consume_into called, Then data copied."""
        rb = BytesRingBuffer(4)
        rb.insert(b"hello")
        dst = bytearray(10)
        n = rb.consume_into(dst)
        assert n == 5
        assert dst[:5] == b"hello"

    def test_consume_into_buffer_too_small_bytes_ringbuffer(self):
        """Given too-small buffer, When consume_into called, Then raises ValueError."""
        rb = BytesRingBuffer(4)
        rb.insert(b"hello")
        dst = bytearray(3)
        with pytest.raises(ValueError, match="too small"):
            rb.consume_into(dst)

    def test_consume_into_basic_fast(self):
        """Given destination buffer for fast buffer, When consume_into called, Then data copied."""
        rb = BytesRingBufferFast(4, expected_item_size=128, disable_async=True)
        rb.insert(b"hello")
        dst = bytearray(10)
        n = rb.consume_into(dst)
        assert n == 5
        assert dst[:5] == b"hello"

    def test_consume_into_buffer_too_small_fast(self):
        """Given too-small buffer for fast buffer, When consume_into called, Then raises ValueError."""
        rb = BytesRingBufferFast(4, expected_item_size=128, disable_async=True)
        rb.insert(b"hello")
        dst = bytearray(3)
        with pytest.raises(ValueError, match="too small"):
            rb.consume_into(dst)


class TestBytesRingBufferConsumeAllInto:
    """Layer 2: Test consume_all_into on BytesRingBuffer and BytesRingBufferFast."""

    def test_consume_all_into_basic_bytes_ringbuffer(self):
        """Given buffers, When consume_all_into called, Then all items copied."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"hello", b"world"])
        buffers = [bytearray(10), bytearray(10)]
        n = rb.consume_all_into(buffers)
        assert n == 2
        assert buffers[0][:5] == b"hello"
        assert buffers[1][:5] == b"world"

    def test_consume_all_into_buffer_too_small_bytes_ringbuffer(self):
        """Given too-small buffer, When consume_all_into called, Then raises ValueError."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"hello", b"world"])
        buffers = [bytearray(10), bytearray(3)]
        with pytest.raises(ValueError, match="too small"):
            rb.consume_all_into(buffers)

    def test_consume_all_into_more_buffers_than_items_bytes_ringbuffer(self):
        """Given more buffers than items, When consume_all_into called, Then returns actual count."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"hello"])
        buffers = [bytearray(10), bytearray(10), bytearray(10)]
        n = rb.consume_all_into(buffers)
        assert n == 1
        assert buffers[0][:5] == b"hello"

    def test_consume_all_into_basic_fast(self):
        """Given buffers for fast buffer, When consume_all_into called, Then all items copied."""
        rb = BytesRingBufferFast(4, expected_item_size=128, disable_async=True)
        rb.insert_batch([b"hello", b"world"])
        buffers = [bytearray(10), bytearray(10)]
        n = rb.consume_all_into(buffers)
        assert n == 2
        assert buffers[0][:5] == b"hello"
        assert buffers[1][:5] == b"world"

    def test_consume_all_into_buffer_too_small_fast(self):
        """Given too-small buffer for fast buffer, When consume_all_into called, Then raises ValueError."""
        rb = BytesRingBufferFast(4, expected_item_size=128, disable_async=True)
        rb.insert_batch([b"hello", b"world"])
        buffers = [bytearray(10), bytearray(3)]
        with pytest.raises(ValueError, match="too small"):
            rb.consume_all_into(buffers)

    def test_consume_all_into_more_buffers_than_items_fast(self):
        """Given more buffers than items for fast buffer, When consume_all_into called, Then returns count."""
        rb = BytesRingBufferFast(4, expected_item_size=128, disable_async=True)
        rb.insert_batch([b"hello"])
        buffers = [bytearray(10), bytearray(10), bytearray(10)]
        n = rb.consume_all_into(buffers)
        assert n == 1
        assert buffers[0][:5] == b"hello"


class TestBytesRingBufferEdgeCases:
    """Layer 2: Test edge cases and error conditions."""

    def test_empty_buffer_operations(self):
        """Given empty buffer, When consume called, Then raises error."""
        rb = BytesRingBuffer(5)

        with pytest.raises((IndexError, ValueError)):
            rb.consume()

    def test_single_element_buffer(self):
        """Given capacity=1, When operations performed, Then works correctly."""
        rb = BytesRingBuffer(1)

        rb.insert(b"single")
        assert len(rb) == 1
        assert rb.peekleft() == b"single"
        assert rb.peekright() == b"single"

        # Inserting another should overwrite
        rb.insert(b"new")
        assert len(rb) == 1
        assert rb.peekleft() == b"new"

    def test_type_validation(self):
        """Given non-bytes objects, When inserted, Then raises TypeError."""
        rb = BytesRingBuffer(3)
        any_rb = cast(Any, rb)

        # These should raise TypeError (bytes only)
        with pytest.raises(TypeError):
            any_rb.insert("string_not_bytes")

        with pytest.raises(TypeError):
            any_rb.insert(123)

        with pytest.raises(TypeError):
            any_rb.insert([1, 2, 3])

        with pytest.raises(TypeError):
            any_rb.insert(None)

    def test_insert_returns_bool(self):
        """Given item, When inserted, Then returns True."""
        rb = BytesRingBuffer(4)
        assert rb.insert(b"hello") is True
        assert rb.insert_batch([b"a", b"b"]) is True
        assert len(rb) == 3


class TestBytesRingBufferTimestamps:
    """Layer 2: Test timestamp tracking on monolithic bytes ringbuffers."""

    def test_latest_insert_time_ns_initial(self):
        """Given fresh buffer, When checking timestamp, Then returns 0."""
        rb = BytesRingBuffer(4)
        assert rb.latest_insert_time_ns == 0

    def test_latest_insert_time_ns_updated_on_insert(self):
        """Given insert, When checking timestamp, Then updated and monotonic."""
        rb = BytesRingBuffer(4)
        rb.insert(b"a")
        t1 = rb.latest_insert_time_ns
        assert t1 > 0
        time.sleep(0.001)
        rb.insert(b"b")
        t2 = rb.latest_insert_time_ns
        assert t2 > t1

    def test_latest_insert_time_ns_updated_on_insert_batch(self):
        """Given insert_batch, When checking timestamp, Then updated."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"a", b"b"])
        assert rb.latest_insert_time_ns > 0

    def test_latest_consume_time_ns_initial(self):
        """Given fresh buffer, When checking consume timestamp, Then returns 0."""
        rb = BytesRingBuffer(4)
        assert rb.latest_consume_time_ns == 0

    def test_latest_consume_time_ns_updated_on_consume(self):
        """Given consume, When checking timestamp, Then updated and monotonic."""
        rb = BytesRingBuffer(4)
        rb.insert_batch([b"a", b"b"])
        t1 = rb.latest_insert_time_ns
        rb.consume()
        t2 = rb.latest_consume_time_ns
        assert t2 > 0
        assert t2 >= t1


class TestBytesRingBufferFastTimestamps:
    """Layer 2: Test timestamp tracking on fast bytes ringbuffers."""

    def test_latest_insert_time_ns_initial(self):
        """Given fresh fast buffer, When checking timestamp, Then returns 0."""
        rb = BytesRingBufferFast(4)
        assert rb.latest_insert_time_ns == 0

    def test_latest_insert_time_ns_updated_on_insert(self):
        """Given insert in fast buffer, When checking timestamp, Then updated and monotonic."""
        rb = BytesRingBufferFast(4)
        rb.insert(b"a")
        t1 = rb.latest_insert_time_ns
        assert t1 > 0
        time.sleep(0.001)
        rb.insert(b"b")
        t2 = rb.latest_insert_time_ns
        assert t2 > t1

    def test_latest_consume_time_ns_initial(self):
        """Given fresh fast buffer, When checking consume timestamp, Then returns 0."""
        rb = BytesRingBufferFast(4)
        assert rb.latest_consume_time_ns == 0

    def test_latest_consume_time_ns_updated_on_consume(self):
        """Given consume in fast buffer, When checking timestamp, Then updated and monotonic."""
        rb = BytesRingBufferFast(4)
        rb.insert_batch([b"a", b"b"])
        t1 = rb.latest_insert_time_ns
        rb.consume()
        t2 = rb.latest_consume_time_ns
        assert t2 > 0
        assert t2 >= t1


class TestBytesRingBufferRegressions:
    """Comprehensive regression tests for BytesRingBuffer and BytesRingBufferFast."""

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    def test_only_insert_unique_single_and_batch_and_wraparound(
        self, buffer_type
    ) -> None:
        """Unique mode deduplicates within batches, across existing slots, and across wraparound."""
        rb = buffer_type(4, disable_async=True, only_insert_unique=True)

        # Duplicate within a single batch on a fresh buffer (C1 regression)
        rb.insert_batch([b"a", b"a", b"b", b"a", b"c", b"b"])
        assert rb.unwrapped() == [b"a", b"b", b"c"]
        assert len(rb) == 3
        assert rb.peekleft() == b"a"
        assert rb.peekright() == b"c"
        assert b"a" in rb and b"b" in rb and b"c" in rb
        assert b"z" not in rb

        # Duplicate against already-stored items via insert() and insert_batch()
        rb.insert(b"b")
        rb.insert_batch([b"a", b"c", b"d", b"d"])
        assert rb.unwrapped() == [b"a", b"b", b"c", b"d"]
        assert rb.is_full()

        # Overwrite oldest on wraparound, then re-insert the evicted oldest item
        rb.insert_batch([b"e", b"a", b"e", b"c"])
        # b"e" evicts b"a" -> [b, c, d, e]; b"a" is no longer present -> evicts b"b" -> [c, d, e, a];
        # b"e" and b"c" are present -> skipped!
        assert rb.unwrapped() == [b"c", b"d", b"e", b"a"]
        assert rb.peekleft() == b"c"
        assert rb.peekright() == b"a"

        rb.clear()
        assert rb.is_empty()
        with pytest.raises(IndexError):
            rb.peekleft()
        with pytest.raises(IndexError):
            rb.peekright()
        with pytest.raises(IndexError):
            rb.consume_all()

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    @pytest.mark.parametrize("only_unique", [False, True])
    def test_insert_batch_atomic_on_invalid_type(
        self, buffer_type, only_unique: bool
    ) -> None:
        """Non-bytes or None inside insert_batch raises without mutating live slots."""
        rb = buffer_type(4, disable_async=True, only_insert_unique=only_unique)
        rb.insert_batch([b"keep1", b"keep2"])
        any_rb = cast(Any, rb)

        for bad_batch in ([b"new1", None], [b"new1", "str"], [b"new1", 123]):
            with pytest.raises(TypeError):
                any_rb.insert_batch(bad_batch)
            assert rb.unwrapped() == [b"keep1", b"keep2"]
            assert len(rb) == 2

    @pytest.mark.parametrize("only_unique", [False, True])
    def test_fast_insert_batch_atomic_on_oversize(self, only_unique: bool) -> None:
        """Oversized item mid-batch never corrupts live slots or state in Fast buffer."""
        rb = BytesRingBufferFast(
            4,
            disable_async=True,
            only_insert_unique=only_unique,
            expected_item_size=4,
            buffer_percent=0.0,
        )
        rb.insert_batch([b"live", b"slot", b"data", b"safe"])

        with pytest.raises(ValueError, match="exceeds slot size"):
            rb.insert_batch([b"ok1", b"ok2", b"TOOLONG"])

        assert rb.unwrapped() == [b"live", b"slot", b"data", b"safe"]
        assert len(rb) == 4
        assert rb.peekleft() == b"live"
        assert rb.peekright() == b"safe"

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    def test_none_rejected_on_all_methods(self, buffer_type) -> None:
        """None is rejected with TypeError across all bytes/list/bytearray parameters."""
        rb = buffer_type(4, disable_async=True)
        any_rb = cast(Any, rb)

        with pytest.raises(TypeError):
            any_rb.insert(None)
        with pytest.raises(TypeError):
            any_rb.insert_batch(None)
        with pytest.raises(TypeError):
            any_rb.contains(None)
        with pytest.raises(TypeError):
            _ = None in any_rb
        with pytest.raises(TypeError):
            any_rb.consume_into(None)
        with pytest.raises(TypeError):
            any_rb.consume_all_into(None)

        rb.insert(b"hello")
        with pytest.raises(TypeError):
            any_rb.consume_all_into([None])
        assert rb.unwrapped() == [b"hello"]

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    def test_consume_all_into_atomic_on_undersized_or_bad_buffer(
        self, buffer_type
    ) -> None:
        """If any target buffer is too small, earlier buffers and ring remain untouched."""
        rb = buffer_type(4, disable_async=True)
        rb.insert_batch([b"hello", b"world"])

        buf0 = bytearray(b"0123456789")
        buf1 = bytearray(b"abc")
        with pytest.raises(ValueError, match="too small"):
            rb.consume_all_into([buf0, buf1])
        assert buf0 == b"0123456789"
        assert buf1 == b"abc"
        assert rb.unwrapped() == [b"hello", b"world"]

        buf0_b = bytearray(b"0123456789")
        with pytest.raises(TypeError):
            cast(Any, rb).consume_all_into([buf0_b, None])
        assert buf0_b == b"0123456789"
        assert rb.unwrapped() == [b"hello", b"world"]

    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    def test_consume_all_updates_latest_consume_time_ns(self, buffer_type) -> None:
        """consume_all() updates latest_consume_time_ns on both bytes ringbuffers."""
        rb = buffer_type(4, disable_async=True)
        rb.insert_batch([b"a", b"b"])
        assert rb.latest_consume_time_ns == 0
        assert rb.consume_all() == [b"a", b"b"]
        assert rb.latest_consume_time_ns > 0
        assert rb.latest_consume_time_ns >= rb.latest_insert_time_ns

    @pytest.mark.asyncio
    @pytest.mark.parametrize("buffer_type", [BytesRingBuffer, BytesRingBufferFast])
    async def test_multi_waiter_aconsume_no_index_error(self, buffer_type) -> None:
        """Multiple concurrent aconsume() waiters never fail with IndexError."""
        rb = buffer_type(4, disable_async=False)
        waiters = [asyncio.create_task(rb.aconsume()) for _ in range(3)]
        await asyncio.sleep(0.01)

        rb.insert(b"m1")
        await asyncio.sleep(0.01)
        rb.insert(b"m2")
        await asyncio.sleep(0.01)
        rb.insert(b"m3")

        results = await asyncio.wait_for(asyncio.gather(*waiters), timeout=2.0)
        assert sorted(results) == [b"m1", b"m2", b"m3"]
        assert rb.is_empty()

    def test_fast_init_validation_bounds_and_non_finite(self) -> None:
        """BytesRingBufferFast rejects negative/non-finite/overflowing slot parameters."""
        for bad_pct in (-1.0, math.nan, math.inf, -math.inf, 1e300, 1e20):
            with pytest.raises(ValueError):
                BytesRingBufferFast(4, expected_item_size=128, buffer_percent=bad_pct)
        for bad_item_size in (0, -10):
            with pytest.raises(ValueError):
                BytesRingBufferFast(4, expected_item_size=bad_item_size)

    def test_bytes_ringbuffer_releases_references_on_consume_and_clear(self) -> None:
        """BytesRingBuffer drops references to consumed and cleared bytes objects."""
        rb = BytesRingBuffer(4, disable_async=True)
        p1 = bytes(bytearray(b"unique_payload_one_" * 20))
        p2 = bytes(bytearray(b"unique_payload_two_" * 20))
        p3 = bytes(bytearray(b"unique_payload_three_" * 20))

        base_rc1 = sys.getrefcount(p1)
        base_rc2 = sys.getrefcount(p2)
        base_rc3 = sys.getrefcount(p3)

        rb.insert_batch([p1, p2, p3])
        assert sys.getrefcount(p1) == base_rc1 + 1
        assert sys.getrefcount(p2) == base_rc2 + 1
        assert sys.getrefcount(p3) == base_rc3 + 1

        got = rb.consume()
        assert got == p1
        del got
        gc.collect()
        assert sys.getrefcount(p1) == base_rc1

        dst = bytearray(len(p2))
        assert rb.consume_into(dst) == len(p2)
        gc.collect()
        assert sys.getrefcount(p2) == base_rc2

        rb.clear()
        gc.collect()
        assert sys.getrefcount(p3) == base_rc3
