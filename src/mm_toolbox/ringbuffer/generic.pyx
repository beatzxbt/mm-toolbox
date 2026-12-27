import asyncio
from operator import index as as_index
from typing import AsyncIterator, Iterator

from libc.stdint cimport uint64_t as u64

from mm_toolbox.time.time cimport time_monotonic_ns

"""
Performance on my machine (MacBook Air M2, 16GB RAM).

Benchmark inserts a byte string of 128 bytes, checks existance then consumes the message.

With `disable_async=False`:
Insert: ~313 ns/msg
Contains: ~160 ns/check
Consume: ~234 ns/msg

With `disable_async=True`:
Insert: ~97 ns/msg
Contains: ~103 ns/check
Consume: ~105 ns/msg
"""

cdef class GenericRingBuffer:
    """A fixed-size ring buffer for generic Python objects.

    Provides FIFO semantics with optional async waiting. Stores arbitrary
    Python objects in a circular buffer backed by a Python list.
    """

    def __cinit__(self, int max_capacity, bint disable_async=False) -> None:
        """Initialize a new GenericRingBuffer.

        Args:
            max_capacity: Maximum number of elements (rounded up to power of two).
            disable_async: If True, disable asyncio.Event for performance.

        Raises:
            ValueError: If max_capacity is not positive.
        """
        if max_capacity <= 0:
            raise ValueError(f"Capacity cannot be negative; expected >0 but got {max_capacity}")

        # Find the smallest power of 2 greater than or equal to max_capacity.
        self._max_capacity = 1 << (max_capacity - 1).bit_length() if max_capacity > 1 else 1
        self._mask = self._max_capacity - 1
        self._tail = 0
        self._head = 0
        self._size = 0
        self._latest_insert_time_ns = 0
        self._latest_consume_time_ns = 0
        self._buffer: list = [None] * self._max_capacity
        self._buffer_not_empty_event = asyncio.Event() 
        self._disable_async = disable_async

    cpdef list unwrapped(self):
        """Return a list of the buffer's contents in logical (oldest to newest) order.

        Returns:
            List of objects in FIFO order.
        """
        cdef: 
            u64     size = self._size
            u64     tail = self._tail
            u64     capacity = self._max_capacity
            u64     mask = self._mask
            list    buf = self._buffer

        if size == 0:
            return []
        if tail + size <= capacity:
            return buf[tail:tail + size]
        return buf[tail:] + buf[:(tail + size) & mask]
    
    cpdef bint insert(self, object item):
        """Add a new element to the end of the buffer.

        Args:
            item: Object to insert.

        Returns:
            True if the insert succeeded.
        """
        cdef:
            u64     head = self._head
            u64     tail = self._tail
            u64     mask = self._mask
            bint    is_full = self._size == self._max_capacity
            list    buf = self._buffer

        buf[head] = item
        if is_full:
            self._tail = (tail + 1) & mask
        else:
            self._size += 1
        self._head = (head + 1) & mask
        if not self._disable_async and self._size == 1:
            self._buffer_not_empty_event.set()
        self._latest_insert_time_ns = <u64>time_monotonic_ns()
        return True

    cpdef bint insert_batch(self, list items):
        """Add a batch of elements to the end of the buffer.

        Args:
            items: List of objects to insert.

        Returns:
            True if the batch insert succeeded.
        """
        if items is None:
            raise TypeError("Argument 'items' has incorrect type (expected list, got NoneType)")
        cdef: 
            u64     i, n = len(items)
            u64     old_size = self._size
            bint    was_empty = self._size == 0
            u64     max_capacity = self._max_capacity
            u64     head = self._head
            u64     tail = self._tail
            u64     mask = self._mask
            u64     new_size, overwrite_count = 0
            list    buf = self._buffer

        if n == 0:
            return True

        # If batch is larger than capacity, only keep the last max_capacity items
        if n >= max_capacity:
            items = items[-max_capacity:]
            n = max_capacity

        # Calculate how many will be overwritten
        if old_size + n > max_capacity:
            overwrite_count = old_size + n - max_capacity
            tail = (tail + overwrite_count) & mask
            new_size = max_capacity
        else:
            new_size = old_size + n

        for i in range(n):
            buf[head] = items[i]
            head = (head + 1) & mask

        self._head = head
        self._tail = tail
        self._size = new_size

        if not self._disable_async and was_empty:
            self._buffer_not_empty_event.set()
        self._latest_insert_time_ns = <u64>time_monotonic_ns()
        return True
    
    cpdef bint contains(self, object item):
        """Checks if the item exists in the buffer, searching from newest to oldest.

        Args:
            item: Object to search for.

        Returns:
            True if the item is found in the buffer.
        """
        cdef:
            u64     idx = (self._head - 1) & self._mask
            u64     remaining = self._size
            list    buf = self._buffer
            object  item_at_idx
            bint    eq_result 

        while remaining:
            item_at_idx = buf[idx]
            if item_at_idx is item:
                return True

            try:
                # Safeguard against objects which dont return
                # a bool when compared to another object.
                if eq_result := bool(item_at_idx == item):
                    return eq_result
            except Exception:
                pass

            idx = (idx - 1) & self._mask
            remaining -= 1
        return False

    cpdef object consume(self):
        """Remove and return the first element from the buffer.

        Returns:
            The oldest object in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64     tail = self._tail
            u64     mask = self._mask
            u64     new_tail = (tail + 1) & mask
            list    buf = self._buffer
            object  item = buf[tail]

        buf[tail] = None
        self._tail = new_tail
        self._size -= 1
        if not self._disable_async and self.is_empty():
            self._buffer_not_empty_event.clear()
        self._latest_consume_time_ns = <u64>time_monotonic_ns()
        return item

    cpdef list consume_all(self):
        """Remove and return all elements from the buffer.

        Returns:
            List of all objects in FIFO order.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef list result = self.unwrapped()
        self.clear()
        self._latest_consume_time_ns = <u64>time_monotonic_ns()
        return result

    def consume_iterable(self) -> Iterator[object]:
        """Iterate over the elements in the buffer in order from oldest to newest.

        Yields:
            Objects in FIFO order.
        """
        while self._size > 0:
            yield self.consume()

    async def aconsume(self):
        """Remove and return the first element from the buffer (async).

        Returns:
            The oldest object in the buffer.

        Raises:
            RuntimeError: If async operations are disabled.
        """
        self.__enforce_async_not_disabled()
        while self._size == 0:
            await self._buffer_not_empty_event.wait()
        return self.consume()

    async def aconsume_iterable(self) -> AsyncIterator[object]:
        """Continuously yield the first element from the buffer (async).

        Yields:
            Objects in FIFO order.

        Raises:
            RuntimeError: If async operations are disabled.
        """
        self.__enforce_async_not_disabled()
        while True:
            if self._size > 0:
                yield self.consume()
                continue
            await self._buffer_not_empty_event.wait()
    
    cpdef object peekright(self):
        """Return the last element from the buffer without removing it.

        Returns:
            The newest object in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64     head = self._head
            u64     mask = self._mask
            list    buf = self._buffer

        return buf[(head - 1) & mask]

    cpdef object peekleft(self):
        """Return the first element from the buffer without removing it.

        Returns:
            The oldest object in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64     tail = self._tail
            list    buf = self._buffer

        return buf[tail]

    cpdef void clear(self):
        """Clear the buffer and reset it to its initial state.

        All elements are discarded and the buffer is empty after this call.
        """
        cdef:
            u64 i
            u64 tail = self._tail
            u64 mask = self._mask
            list buf = self._buffer
        for i in range(self._size):
            buf[(tail + i) & mask] = None
        self._tail = 0
        self._head = 0
        self._size = 0
        if not self._disable_async:
            self._buffer_not_empty_event.clear()

    cpdef bint is_empty(self):
        """Check if the buffer is empty.

        Returns:
            True if the buffer contains no elements.
        """
        return self._size == 0

    cpdef bint is_full(self):
        """Check if the buffer is full.

        Returns:
            True if the buffer has reached its maximum capacity.
        """
        return self._size == self._max_capacity

    def __contains__(self, object item):
        """Check if a value is present in the buffer."""
        return self.contains(item)

    def __len__(self):
        """Get the number of elements currently in the buffer."""
        return self._size

    def __getitem__(self, index):
        """Return an item in FIFO order without consuming or copying the buffer.

        Negative indices count back from the newest item. Bounds are checked
        before converting to the unsigned physical offset, including for
        Python integers larger than the native index range.
        """
        index = as_index(index)
        if index < 0:
            index += self._size
        if index < 0 or index >= self._size:
            raise IndexError("RingBuffer index out of range")
        return self._buffer[(self._tail + <u64>index) & self._mask]

    @property
    def latest_insert_time_ns(self):
        """Return the timestamp (ns) of the latest successful insert."""
        return self._latest_insert_time_ns

    @property
    def latest_consume_time_ns(self):
        """Return the timestamp (ns) of the latest successful consume."""
        return self._latest_consume_time_ns

    cdef inline bint __enforce_ringbuffer_not_empty(self):
        if self.is_empty():
            raise IndexError("Cannot pop from an empty RingBuffer;")

    cdef inline bint __enforce_async_not_disabled(self):
        if self._disable_async:
            raise RuntimeError("Async operations are disabled for this buffer; use `disable_async=False` to enable.")
