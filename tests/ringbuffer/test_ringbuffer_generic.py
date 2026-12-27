"""Tests for GenericRingBuffer implementation.

Layer 2 tests: validate GenericRingBuffer functionality including initialization,
batch operations, consume/peek, object references, async operations, various
data types, performance options, and timestamp tracking.
"""

import asyncio
import gc
import time
import weakref

import pytest

from mm_toolbox.ringbuffer.generic import GenericRingBuffer


class TestGenericRingBufferBasics:
    """Layer 1: Test basic GenericRingBuffer functionality."""

    def test_initialization(self):
        """Given valid capacity, When creating GenericRingBuffer, Then empty buffer initialized."""
        rb = GenericRingBuffer(5)
        assert rb.is_empty()
        assert not rb.is_full()
        assert len(rb) == 0

    def test_capacity_validation(self):
        """Given invalid capacity, When creating GenericRingBuffer, Then raises ValueError."""
        with pytest.raises(ValueError):
            GenericRingBuffer(0)
        with pytest.raises(ValueError):
            GenericRingBuffer(-1)

    def test_power_of_2_capacity_rounding(self):
        """Given non-power-of-2 capacity, When creating GenericRingBuffer, Then rounded up."""
        test_cases = [(3, 4), (5, 8), (10, 16), (16, 16), (17, 32)]

        for requested, expected in test_cases:
            rb = GenericRingBuffer(requested)
            # Test indirectly by filling beyond requested capacity
            data = list(range(expected + 2))
            rb.insert_batch(data)
            assert len(rb.unwrapped()) == expected

    def test_insert_and_peek_operations(self):
        """Given various data types, When inserted, Then stored correctly."""
        rb = GenericRingBuffer(5)

        # Test with different data types
        test_data = [{"a": 1}, [1, 2, 3], "string", 42, 3.14]

        for item in test_data:
            rb.insert(item)

        assert len(rb) == 5
        assert rb.peekleft() == {"a": 1}  # First inserted
        assert rb.peekright() == 3.14  # Last inserted

        # Test that objects are stored by reference
        dict_obj = {"mutable": "test"}
        rb.clear()
        rb.insert(dict_obj)
        retrieved = rb.peekleft()
        assert retrieved is dict_obj  # Same object reference

    def test_batch_operations(self):
        """Given batch data, When insert_batch called, Then stores correctly."""
        rb = GenericRingBuffer(4)

        # Test batch insert
        batch_data = ["a", "b", "c"]
        rb.insert_batch(batch_data)
        assert list(rb.unwrapped()) == batch_data

        # Test batch insert with overflow
        large_batch = ["x", "y", "z", "w", "v", "u"]
        rb.clear()
        rb.insert_batch(large_batch)
        # Should keep last 4 elements (capacity = 4)
        expected = ["z", "w", "v", "u"]
        assert list(rb.unwrapped()) == expected

    def test_consume_operations(self):
        """Given populated buffer, When consume called, Then FIFO order respected."""
        rb = GenericRingBuffer(4)
        rb.insert_batch(["a", "b", "c"])

        # Test single consume (should return oldest)
        consumed = rb.consume()
        assert consumed == "a"
        assert len(rb) == 2
        assert list(rb.unwrapped()) == ["b", "c"]

        # Test consume_all
        all_consumed = rb.consume_all()
        assert all_consumed == ["b", "c"]
        assert rb.is_empty()

    def test_contains_operations(self):
        """Given populated buffer, When membership tested, Then correct results."""
        rb = GenericRingBuffer(4)
        rb.insert_batch([1, "hello", [1, 2], {"key": "value"}])

        assert 1 in rb
        assert "hello" in rb
        assert [1, 2] in rb
        assert {"key": "value"} in rb
        assert "missing" not in rb
        assert 999 not in rb

    def test_clear_operations(self):
        """Given populated buffer, When clear called, Then emptied."""
        rb = GenericRingBuffer(3)
        rb.insert_batch(["a", "b", "c"])
        assert len(rb) == 3

        rb.clear()
        assert rb.is_empty()
        assert len(rb) == 0

        # Test that we can use it normally after clear
        rb.insert("new_item")
        assert len(rb) == 1
        assert rb.peekleft() == "new_item"


class TestGenericRingBufferEdgeCases:
    """Layer 2: Test edge cases and error conditions."""

    def test_empty_buffer_operations(self):
        """Given empty buffer, When consume/peek called, Then raises IndexError."""
        rb = GenericRingBuffer(5)

        with pytest.raises(IndexError):
            rb.consume()
        with pytest.raises(IndexError):
            rb.consume_all()
        with pytest.raises(IndexError):
            rb.peekleft()
        with pytest.raises(IndexError):
            rb.peekright()

    def test_single_element_buffer(self):
        """Given capacity=1, When operations performed, Then works correctly."""
        rb = GenericRingBuffer(1)

        rb.insert("single")
        assert rb.is_full()
        assert len(rb) == 1
        assert rb.peekleft() == "single"
        assert rb.peekright() == "single"

        # Inserting another should overwrite
        rb.insert("new")
        assert len(rb) == 1
        assert rb.peekleft() == "new"

    def test_object_reference_handling(self):
        """Given mutable objects, When modified externally, Then changes reflected in buffer."""
        rb = GenericRingBuffer(3)

        # Test mutable objects
        mutable_list = [1, 2, 3]
        mutable_dict = {"key": "value"}

        rb.insert(mutable_list)
        rb.insert(mutable_dict)

        # Modify original objects
        mutable_list.append(4)
        mutable_dict["new_key"] = "new_value"

        # Should reflect changes (stored by reference)
        retrieved_list = rb.peekleft()
        retrieved_dict = rb.peekright()

        assert retrieved_list == [1, 2, 3, 4]
        assert retrieved_dict == {"key": "value", "new_key": "new_value"}
        assert retrieved_list is mutable_list
        assert retrieved_dict is mutable_dict

    def test_none_and_falsy_values(self):
        """Given None and falsy values, When inserted, Then stored correctly."""
        rb = GenericRingBuffer(5)

        falsy_values = [None, False, 0, "", [], {}]
        rb.insert_batch(falsy_values)

        unwrapped = rb.unwrapped()
        assert len(unwrapped) == 6
        assert unwrapped == falsy_values

        # Test contains with falsy values
        assert None in rb
        assert False in rb
        assert 0 in rb


class TestGenericRingBufferAsyncFunctionality:
    """Layer 3: Test async functionality comprehensively."""

    @pytest.mark.asyncio
    async def test_async_consume_basic(self):
        """Given async consumer waiting, When data inserted, Then consumer wakes."""
        rb = GenericRingBuffer(5, disable_async=False)

        async def waiter():
            return await rb.aconsume()

        # Start waiting before inserting
        task = asyncio.create_task(waiter())
        await asyncio.sleep(0.01)  # Let task start waiting

        # Insert item - should wake up the waiter
        rb.insert("test_item")
        result = await asyncio.wait_for(task, timeout=1.0)
        assert result == "test_item"

    @pytest.mark.asyncio
    async def test_async_consume_sequential(self):
        """Given pre-populated buffer, When sequential aconsume called, Then FIFO order."""
        rb = GenericRingBuffer(10, disable_async=False)

        # Pre-populate with data
        rb.insert_batch(["item_1", "item_2", "item_3"])

        # Test that aconsume works with existing data
        result1 = await rb.aconsume()
        result2 = await rb.aconsume()
        result3 = await rb.aconsume()

        # Should consume in FIFO order (oldest first)
        assert result1 == "item_1"
        assert result2 == "item_2"
        assert result3 == "item_3"

        assert rb.is_empty()

    @pytest.mark.asyncio
    async def test_async_consume_iterable(self):
        """Given async iterable consumer, When producer feeds data, Then all consumed."""
        rb = GenericRingBuffer(5, disable_async=False)

        collected = []

        async def producer():
            for i in range(5):
                await asyncio.sleep(0.01)
                rb.insert(f"item_{i}")

        async def consumer():
            async for _item in rb.aconsume_iterable():
                collected.append(_item)
                if len(collected) == 5:
                    break

        # Run producer and consumer concurrently
        producer_task = asyncio.create_task(producer())
        consumer_task = asyncio.create_task(consumer())

        await asyncio.wait_for(
            asyncio.gather(producer_task, consumer_task), timeout=5.0
        )

        expected = ["item_0", "item_1", "item_2", "item_3", "item_4"]
        assert collected == expected

    @pytest.mark.asyncio
    async def test_async_disabled_mode(self):
        """Given async disabled, When async methods called, Then raise RuntimeError."""
        rb = GenericRingBuffer(5, disable_async=True)

        # Async methods should raise errors when disabled
        with pytest.raises(RuntimeError, match="Async operations are disabled"):
            await rb.aconsume()

        with pytest.raises(RuntimeError, match="Async operations are disabled"):
            async for _item in rb.aconsume_iterable():
                pass

    @pytest.mark.asyncio
    async def test_async_timeout_behavior(self):
        """Given empty buffer, When aconsume called with timeout, Then raises TimeoutError."""
        rb = GenericRingBuffer(5, disable_async=False)

        # Test that aconsume times out when no items are available
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(rb.aconsume(), timeout=0.1)

    @pytest.mark.asyncio
    async def test_async_consume_with_existing_data(self):
        """Given existing data, When aconsume called, Then returns immediately."""
        rb = GenericRingBuffer(5, disable_async=False)

        # Pre-populate with data
        rb.insert_batch(["existing_1", "existing_2"])

        # aconsume should immediately return without waiting
        result = await asyncio.wait_for(rb.aconsume(), timeout=0.1)
        assert result == "existing_1"  # Should get the oldest item

        # Buffer should now have one less item
        assert len(rb) == 1
        assert rb.peekleft() == "existing_2"


class TestGenericRingBufferDataTypes:
    """Layer 2: Test GenericRingBuffer with various data types."""

    def test_primitive_types(self):
        """Given primitive data types, When inserted, Then stored correctly."""
        rb = GenericRingBuffer(5)

        primitives = [1, 3.14, "string", True, None]
        rb.insert_batch(primitives)

        unwrapped = rb.unwrapped()
        assert unwrapped == primitives

    def test_complex_objects(self):
        """Given complex objects, When inserted, Then stored correctly."""
        rb = GenericRingBuffer(5)

        class CustomClass:
            def __init__(self, value):
                self.value = value

            def __eq__(self, other):
                return isinstance(other, CustomClass) and self.value == other.value

        complex_objects = [
            {"nested": {"dict": "value"}},
            [[1, 2], [3, 4]],
            CustomClass("test"),
            lambda x: x * 2,
            {"function": lambda: "closure"},
        ]

        rb.insert_batch(complex_objects)
        unwrapped = rb.unwrapped()

        assert len(unwrapped) == 5
        assert unwrapped[0] == {"nested": {"dict": "value"}}
        assert unwrapped[1] == [[1, 2], [3, 4]]
        assert unwrapped[2] == CustomClass("test")
        assert callable(unwrapped[3])
        assert callable(unwrapped[4]["function"])

    def test_large_objects(self):
        """Given large objects, When inserted, Then stored correctly."""
        rb = GenericRingBuffer(3)

        # Create large objects
        large_list = list(range(1000))
        large_dict = {f"key_{i}": f"value_{i}" for i in range(100)}
        large_string = "x" * 10000

        rb.insert_batch([large_list, large_dict, large_string])

        unwrapped = rb.unwrapped()
        assert len(unwrapped) == 3
        assert unwrapped[0] == large_list
        assert unwrapped[1] == large_dict
        assert unwrapped[2] == large_string


class TestGenericRingBufferPerformance:
    """Layer 2: Test performance-related functionality."""

    def test_disable_async_option(self):
        """Given disable_async flag, When creating buffer, Then async behavior controlled."""
        rb_async = GenericRingBuffer(5, disable_async=False)
        # Just test that it was created successfully
        assert rb_async is not None

        rb_no_async = GenericRingBuffer(5, disable_async=True)
        # Test that async methods raise errors (tested elsewhere)
        assert rb_no_async is not None

    def test_insert_returns_bool(self):
        """Given item, When inserted, Then returns True."""
        rb = GenericRingBuffer(4)
        assert rb.insert(1) is True
        assert rb.insert_batch([2, 3]) is True
        assert len(rb) == 3


class TestGenericRingBufferTimestamps:
    """Layer 2: Test timestamp tracking on monolithic ringbuffers."""

    def test_latest_insert_time_ns_initial(self):
        """Given fresh buffer, When checking timestamp, Then returns 0."""
        rb = GenericRingBuffer(4)
        assert rb.latest_insert_time_ns == 0

    def test_latest_insert_time_ns_updated_on_insert(self):
        """Given insert, When checking timestamp, Then updated and monotonic."""
        rb = GenericRingBuffer(4)
        rb.insert("a")
        t1 = rb.latest_insert_time_ns
        assert t1 > 0
        time.sleep(0.001)
        rb.insert("b")
        t2 = rb.latest_insert_time_ns
        assert t2 > t1

    def test_latest_insert_time_ns_updated_on_insert_batch(self):
        """Given insert_batch, When checking timestamp, Then updated."""
        rb = GenericRingBuffer(4)
        rb.insert_batch(["a", "b"])
        assert rb.latest_insert_time_ns > 0

    def test_latest_consume_time_ns_initial(self):
        """Given fresh buffer, When checking consume timestamp, Then returns 0."""
        rb = GenericRingBuffer(4)
        assert rb.latest_consume_time_ns == 0

    def test_latest_consume_time_ns_updated_on_consume(self):
        """Given consume, When checking timestamp, Then updated and monotonic."""
        rb = GenericRingBuffer(4)
        rb.insert_batch(["a", "b"])
        t1 = rb.latest_insert_time_ns
        rb.consume()
        t2 = rb.latest_consume_time_ns
        assert t2 > 0
        assert t2 >= t1


class TestGenericRingBufferIndexing:
    """Non-consuming logical indexing remains correct across buffer mutations."""

    @pytest.mark.parametrize("capacity", [1, 3, 8])
    def test_indexing_matches_fifo_reference(self, capacity: int) -> None:
        from collections import deque

        actual_capacity = 1 << (capacity - 1).bit_length()
        expected: deque[object] = deque(maxlen=actual_capacity)
        rb: GenericRingBuffer[object] = GenericRingBuffer(capacity)

        def check() -> None:
            items = list(expected)
            insert_time = rb.latest_insert_time_ns
            consume_time = rb.latest_consume_time_ns
            for i, item in enumerate(items):
                assert rb[i] is item
                assert rb[i - len(items)] is item
            for index in (len(items), -len(items) - 1, 10**100, -(10**100)):
                with pytest.raises(IndexError):
                    _ = rb[index]
            assert len(rb) == len(items)
            assert rb.latest_insert_time_ns == insert_time
            assert rb.latest_consume_time_ns == consume_time
            assert rb.unwrapped() == items

        check()
        for i in range(actual_capacity * 4):
            item = {"id": i}
            rb.insert(item)
            expected.append(item)
            check()
            if i % 3 == 0:
                assert rb.consume() is expected.popleft()
                check()
        batch: list[object] = [object() for _ in range(actual_capacity * 2 + 1)]
        rb.insert_batch(batch)
        expected.extend(batch)
        check()
        rb.clear()
        expected.clear()
        check()
        rb.insert(None)
        expected.append(None)
        check()

    def test_index_protocol(self) -> None:
        class Index:
            def __index__(self) -> int:
                return -1

        rb: GenericRingBuffer[str] = GenericRingBuffer(4)
        rb.insert_batch(["oldest", "newest"])
        assert rb[Index()] == "newest"
        assert rb[False] == "oldest"
        assert rb[True] == "newest"

    @pytest.mark.parametrize("index", [1.0, "1", None, slice(None)])
    def test_non_integer_indices_are_rejected(self, index) -> None:
        rb = GenericRingBuffer(4)
        rb.insert("item")
        with pytest.raises(TypeError):
            _ = rb[index]


class TestGenericRingBufferRegressions:
    """Regression tests for concurrency, GC release, timestamps, and contains()."""

    @pytest.mark.asyncio
    async def test_multi_waiter_aconsume_no_index_error(self) -> None:
        """Multiple concurrent aconsume() waiters never crash with IndexError."""
        rb: GenericRingBuffer[str] = GenericRingBuffer(4, disable_async=False)
        waiters = [asyncio.create_task(rb.aconsume()) for _ in range(3)]
        await asyncio.sleep(0.01)

        rb.insert("first")
        await asyncio.sleep(0.01)
        rb.insert("second")
        await asyncio.sleep(0.01)
        rb.insert("third")

        results = await asyncio.wait_for(asyncio.gather(*waiters), timeout=2.0)
        assert sorted(results) == ["first", "second", "third"]
        assert rb.is_empty()

    def test_consume_all_updates_latest_consume_time_ns(self) -> None:
        """consume_all() updates latest_consume_time_ns."""
        rb: GenericRingBuffer[str] = GenericRingBuffer(4)
        rb.insert_batch(["a", "b"])
        assert rb.latest_consume_time_ns == 0
        assert rb.consume_all() == ["a", "b"]
        assert rb.latest_consume_time_ns > 0
        assert rb.latest_consume_time_ns >= rb.latest_insert_time_ns

    def test_contains_continues_past_eq_error(self) -> None:
        """An incomparable newer element does not hide a matching older element."""

        class RaisingEq:
            def __eq__(self, other: object) -> bool:
                raise RuntimeError("comparison exploded")

        rb: GenericRingBuffer[object] = GenericRingBuffer(4)
        rb.insert("needle")
        rb.insert(RaisingEq())
        assert rb.contains("needle")
        assert "needle" in rb
        assert not rb.contains("absent")

    def test_gc_releases_consumed_and_cleared_objects(self) -> None:
        """Consumed and cleared slots drop object references immediately."""

        class Tracked:
            pass

        rb: GenericRingBuffer[object] = GenericRingBuffer(4)
        obj1 = Tracked()
        obj2 = Tracked()
        obj3 = Tracked()
        ref1 = weakref.ref(obj1)
        ref2 = weakref.ref(obj2)
        ref3 = weakref.ref(obj3)

        rb.insert(obj1)
        rb.insert(obj2)
        rb.insert(obj3)
        del obj1, obj2, obj3

        popped = rb.consume()
        del popped
        gc.collect()
        assert ref1() is None
        assert ref2() is not None
        assert ref3() is not None

        rb.clear()
        gc.collect()
        assert ref2() is None
        assert ref3() is None
