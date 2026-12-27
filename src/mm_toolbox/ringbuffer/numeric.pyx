import asyncio
import math
import numpy as np
from typing import Iterator

cimport numpy as cnp
from libc.math cimport isnan
from libc.stdint cimport (
    int8_t, int16_t, int32_t, int64_t,
    uint8_t, uint16_t, uint32_t, uint64_t as u64,
)

from mm_toolbox.time.time cimport time_monotonic_ns

_UINT64_DTYPE = np.dtype(np.uint64)
_FLOAT64_EXACT_INT_MAX = 1 << 53
_FLOAT32_EXACT_INT_MAX = 1 << 24


cpdef object resolve_numeric_dtype(object dtype):
    """Resolve and validate numeric dtype to a NumPy dtype supported by numeric_t."""
    cdef object dt = np.dtype(dtype)
    cdef str kind_str = dt.kind
    cdef int sz = <int> dt.itemsize

    if kind_str == 'i':  # signed integer
        if sz in (1, 2, 4, 8):
            return dt
    elif kind_str == 'u':  # unsigned integer
        if sz in (1, 2, 4, 8):
            return dt
    elif kind_str == 'f':  # floating point
        if sz in (4, 8):
            return dt
    raise ValueError(f"Unsupported dtype for numeric_t: {dt} (kind={kind_str}, itemsize={sz})")


cdef class NumericRingBuffer:
    """A fixed-size ring buffer for numeric types.

    Stores numeric values in a NumPy array with configurable dtype. Supports
    uint64 fast-path operations for optimal performance.
    """

    def __cinit__(self, int max_capacity, object dtype, bint disable_async=False):
        """Initialize a new NumericRingBuffer.

        Args:
            max_capacity: Maximum number of elements (rounded up to power of two).
            dtype: NumPy dtype or Python type for the buffer.
            disable_async: If True, disable asyncio.Event for performance.

        Raises:
            ValueError: If max_capacity is not positive.
        """
        if max_capacity <= 0:
            raise ValueError(f"Capacity cannot be negative; expected >0 but got {max_capacity}")
        self._max_capacity = 1 << (max_capacity - 1).bit_length() if max_capacity > 1 else 1
        self._mask = self._max_capacity - 1
        self._tail = 0
        self._head = 0
        self._size = 0
        self._latest_insert_time_ns = 0
        self._latest_consume_time_ns = 0
        self._dtype = resolve_numeric_dtype(dtype)
        self._dtype_kind = <char>ord(self._dtype.kind)
        self._dtype_itemsize = <int>self._dtype.itemsize
        self._dtype_isnative = bool(self._dtype.isnative)
        self._buffer = np.empty(self._max_capacity, dtype=self._dtype)
        self._buffer_not_empty_event = asyncio.Event() 
        self._disable_async = disable_async

    cpdef cnp.ndarray unwrapped(self):
        """Return a NumPy array of the buffer's contents in logical (oldest to newest) order.

        Returns:
            NumPy array in FIFO order.
        """
        cdef:
            u64 size = self._size
            u64 tail = self._tail
            u64 capacity = self._max_capacity
            u64 mask = self._mask
            cnp.ndarray buf = self._buffer

        if size == 0:
            return np.empty((0,), dtype=self._dtype)
        if tail + size <= capacity:
            return buf[tail:tail + size].copy()
        return np.concatenate((buf[tail:], buf[:(tail + size) & mask]))

    def insert(self, object item) -> bool:
        """Add a new element to the end of the buffer.

        Args:
            item: Numeric value to insert.

        Returns:
            True if the insert succeeded.
        """
        cdef:
            u64 head = self._head
            u64 tail = self._tail
            u64 mask = self._mask
            bint was_empty = self._size == 0
            bint is_full = self._size == self._max_capacity
            cnp.ndarray buf = self._buffer

        buf[head] = item
        if is_full:
            self._tail = (tail + 1) & mask
        else:
            self._size += 1
        self._head = (head + 1) & mask
        if not self._disable_async and was_empty:
            self._buffer_not_empty_event.set()
        self._latest_insert_time_ns = <u64>time_monotonic_ns()
        return True

    def insert_batch(self, object items) -> bool:
        """Add a batch of elements to the end of the buffer atomically.

        Args:
            items: 1-D sequence or array of numeric values to insert.

        Returns:
            True if the batch insert succeeded.
        """
        cdef:
            cnp.ndarray arr
            u64 n
            u64 old_size = self._size
            bint was_empty = self._size == 0
            u64 head = self._head
            u64 tail = self._tail
            u64 mask = self._mask
            u64 max_capacity = self._max_capacity
            u64 new_size, overwrite_count, first_chunk
            cnp.ndarray buf = self._buffer

        if items is None:
            raise TypeError("items cannot be None")

        arr = np.asarray(items, dtype=self._dtype)
        if arr.ndim != 1:
            raise ValueError(
                f"Expected 1-D sequence of numeric values, got {arr.ndim}-D array"
            )
        n = <u64>arr.shape[0]
        if n == 0:
            return True

        if n >= max_capacity:
            arr = arr[n - max_capacity:]
            n = max_capacity

        if old_size + n > max_capacity:
            overwrite_count = old_size + n - max_capacity
            tail = (tail + overwrite_count) & mask
            new_size = max_capacity
        else:
            new_size = old_size + n

        first_chunk = max_capacity - head
        if n <= first_chunk:
            buf[head:head + n] = arr
        else:
            buf[head:] = arr[:first_chunk]
            buf[:n - first_chunk] = arr[first_chunk:]

        self._head = (head + n) & mask
        self._tail = tail
        self._size = new_size
        if not self._disable_async and was_empty:
            self._buffer_not_empty_event.set()
        self._latest_insert_time_ns = <u64>time_monotonic_ns()
        return True

    cpdef bint contains(self, object item):
        """Checks if the item exists in the buffer, searching from newest to oldest.

        Args:
            item: Numeric value (Python int/float or NumPy scalar) to search for.

        Returns:
            True if the item is found in the buffer.
        """
        if self._size == 0:
            return False

        cdef:
            u64 idx = (self._head - 1) & self._mask
            u64 remaining = self._size
            u64 mask = self._mask
            char kind = self._dtype_kind
            int sz = self._dtype_itemsize
            const void* data_ptr
            double dval
            int64_t ival
            u64 uval
            object int_val
            cnp.ndarray buf = self._buffer

        if not self._dtype_isnative or not isinstance(item, (int, float, np.integer, np.floating)):
            while remaining:
                try:
                    if bool(buf[idx] == item):
                        return True
                except Exception:
                    pass
                idx = (idx - 1) & mask
                remaining -= 1
            return False

        data_ptr = cnp.PyArray_DATA(self._buffer)

        if kind == b'f':
            if isinstance(item, (float, np.floating)):
                dval = <double>item
                if isnan(dval):
                    return False
            else:
                int_val = int(item)
                if sz == 8:
                    if -_FLOAT64_EXACT_INT_MAX <= int_val <= _FLOAT64_EXACT_INT_MAX:
                        dval = <double>int_val
                    else:
                        try:
                            dval = float(int_val)
                        except OverflowError:
                            return False
                        if not math.isfinite(dval) or int(dval) != int_val:
                            return False
                else:
                    if -_FLOAT32_EXACT_INT_MAX <= int_val <= _FLOAT32_EXACT_INT_MAX:
                        dval = <double>int_val
                    else:
                        try:
                            dval = float(int_val)
                        except OverflowError:
                            return False
                        if not math.isfinite(dval) or (<double>(<float>dval)) != dval or int(dval) != int_val:
                            return False

            if sz == 8:
                while remaining:
                    if (<const double*>data_ptr)[idx] == dval:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False
            else:
                while remaining:
                    if <double>((<const float*>data_ptr)[idx]) == dval:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False

        if isinstance(item, (float, np.floating)):
            dval = <double>item
            if not math.isfinite(dval) or dval != math.trunc(dval):
                return False
            int_val = int(dval)
        else:
            int_val = int(item)

        if kind == b'i':
            if sz == 1:
                if int_val < -128 or int_val > 127:
                    return False
                ival = <int64_t>int_val
                while remaining:
                    if (<const int8_t*>data_ptr)[idx] == <int8_t>ival:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False
            elif sz == 2:
                if int_val < -32768 or int_val > 32767:
                    return False
                ival = <int64_t>int_val
                while remaining:
                    if (<const int16_t*>data_ptr)[idx] == <int16_t>ival:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False
            elif sz == 4:
                if int_val < -2147483648 or int_val > 2147483647:
                    return False
                ival = <int64_t>int_val
                while remaining:
                    if (<const int32_t*>data_ptr)[idx] == <int32_t>ival:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False
            else:
                if int_val < -9223372036854775808 or int_val > 9223372036854775807:
                    return False
                ival = <int64_t>int_val
                while remaining:
                    if (<const int64_t*>data_ptr)[idx] == ival:
                        return True
                    idx = (idx - 1) & mask
                    remaining -= 1
                return False

        # Unsigned integer ('u')
        if int_val < 0:
            return False
        if sz == 1:
            if int_val > 255:
                return False
            uval = <u64>int_val
            while remaining:
                if (<const uint8_t*>data_ptr)[idx] == <uint8_t>uval:
                    return True
                idx = (idx - 1) & mask
                remaining -= 1
            return False
        elif sz == 2:
            if int_val > 65535:
                return False
            uval = <u64>int_val
            while remaining:
                if (<const uint16_t*>data_ptr)[idx] == <uint16_t>uval:
                    return True
                idx = (idx - 1) & mask
                remaining -= 1
            return False
        elif sz == 4:
            if int_val > 4294967295:
                return False
            uval = <u64>int_val
            while remaining:
                if (<const uint32_t*>data_ptr)[idx] == <uint32_t>uval:
                    return True
                idx = (idx - 1) & mask
                remaining -= 1
            return False
        else:
            if int_val > 18446744073709551615:
                return False
            uval = <u64>int_val
            while remaining:
                if (<const u64*>data_ptr)[idx] == uval:
                    return True
                idx = (idx - 1) & mask
                remaining -= 1
            return False

    cpdef object consume(self):
        """Remove and return the first element from the buffer.

        Returns:
            The oldest numeric value in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64 tail = self._tail
            u64 mask = self._mask
            u64 new_tail = (tail + 1) & mask
            cnp.ndarray buf = self._buffer

        self._tail = new_tail
        self._size -= 1
        if not self._disable_async and self.is_empty():
            self._buffer_not_empty_event.clear()
        self._latest_consume_time_ns = <u64>time_monotonic_ns()
        return buf[tail]

    cpdef cnp.ndarray consume_all(self):
        """Remove and return all elements from the buffer.

        Returns:
            NumPy array of all values in FIFO order.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef cnp.ndarray result = self.unwrapped()
        self.clear()
        self._latest_consume_time_ns = <u64>time_monotonic_ns()
        return result

    def consume_iterable(self) -> Iterator[object]:
        """Iterate over the elements in the buffer in order from oldest to newest.

        Yields:
            Numeric values in FIFO order.
        """
        while self._size > 0:
            yield self.consume()

    async def aconsume(self):
        """Remove and return the first element from the buffer (async).

        Returns:
            The oldest numeric value in the buffer.

        Raises:
            RuntimeError: If async operations are disabled.
        """
        self.__enforce_async_not_disabled()
        while self._size == 0:
            await self._buffer_not_empty_event.wait()
        return self.consume()

    async def aconsume_iterable(self):
        """Yield items as they become available (async).

        Yields:
            Numeric values in FIFO order.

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
            The newest numeric value in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64 head = self._head
            u64 mask = self._mask
            cnp.ndarray buf = self._buffer

        return buf[(head - 1) & mask]

    cpdef object peekleft(self):
        """Return the first element from the buffer without removing it.

        Returns:
            The oldest numeric value in the buffer.

        Raises:
            IndexError: If the buffer is empty.
        """
        self.__enforce_ringbuffer_not_empty()
        cdef:
            u64 tail = self._tail
            cnp.ndarray buf = self._buffer

        return buf[tail]

    cpdef void clear(self):
        """Clear the buffer and reset it to its initial state.

        All elements are discarded and the buffer is empty after this call.
        """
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

    def __contains__(self, item):
        """Check if an item is present in the buffer."""
        return self.contains(item)

    def __len__(self):
        """Get the number of elements currently in the buffer."""
        return self._size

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


cdef inline void _enforce_u64_dtype(NumericRingBuffer ringbuffer):
    """Ensure helper fast-paths only run on non-None uint64-backed buffers."""
    if ringbuffer is None:
        raise TypeError("Argument 'ringbuffer' has incorrect type (expected NumericRingBuffer, got NoneType)")
    if ringbuffer._dtype != _UINT64_DTYPE:
        raise TypeError(
            "uint64 fast-path requires NumericRingBuffer(dtype=np.uint64), "
            f"but got {ringbuffer._dtype!r}"
        )


cpdef bint _contains_u64(NumericRingBuffer ringbuffer, cnp.uint64_t item):
    """Internal fast-path membership check for uint64 ringbuffers.

    This helper exists to provide a stable typed path for Python callers that
    need uint64 checks without relying on fused-type cpdef dispatch.
    """
    _enforce_u64_dtype(ringbuffer)
    if ringbuffer._size == 0:
        return False

    cdef:
        u64 idx = (ringbuffer._head - 1) & ringbuffer._mask
        u64 remaining = ringbuffer._size
        cnp.uint64_t[::1] buf = ringbuffer._buffer

    while remaining:
        if buf[idx] == item:
            return True
        idx = (idx - 1) & ringbuffer._mask
        remaining -= 1
    return False


cpdef void _insert_u64(NumericRingBuffer ringbuffer, cnp.uint64_t item):
    """Internal fast-path insert for uint64 ringbuffers.

    This helper exists to provide a stable typed path for Python callers that
    need uint64 inserts without relying on fused-type cpdef dispatch.
    """
    _enforce_u64_dtype(ringbuffer)

    cdef:
        u64 head = ringbuffer._head
        u64 tail = ringbuffer._tail
        u64 mask = ringbuffer._mask
        bint was_empty = ringbuffer._size == 0
        bint is_full = ringbuffer._size == ringbuffer._max_capacity
        cnp.uint64_t[::1] buf = ringbuffer._buffer

    buf[head] = item
    if is_full:
        ringbuffer._tail = (tail + 1) & mask
    else:
        ringbuffer._size += 1
    ringbuffer._head = (head + 1) & mask

    if not ringbuffer._disable_async and was_empty:
        ringbuffer._buffer_not_empty_event.set()
    ringbuffer._latest_insert_time_ns = <u64>time_monotonic_ns()
