"""Simple binary protocol implementation for logging."""

from libc.stdlib cimport malloc, free, realloc
from libc.string cimport memcpy
from libc.stdint cimport (
    uint8_t as u8, 
    uint16_t as u16, 
    uint32_t as u32, 
    uint64_t as u64
)
from cpython.bytes cimport PyBytes_FromStringAndSize


cdef class BinaryWriter:
    """Fast, type-safe binary serializer."""
    
    def __cinit__(self, u32 initial_capacity = 1024):
        """Initialize the binary serializer with a backing buffer.

        Args:
            initial_capacity (u32): Starting buffer size in bytes.

        Raises:
            ValueError: If ``initial_capacity`` is zero.
            MemoryError: If the backing buffer cannot be allocated.
        """
        if initial_capacity == 0:
            raise ValueError("initial_capacity must be positive")
        self._capacity = initial_capacity
        self._buffer = <unsigned char*>malloc(initial_capacity * sizeof(unsigned char))
        if not self._buffer:
            raise MemoryError("Failed to allocate memory for BinaryWriter")
        self._pos = 0
    
    def __dealloc__(self):
        free(self._buffer)
    
    cdef void _ensure_capacity(self, u32 needed):
        """Grow the internal buffer to accommodate ``needed`` additional bytes.

        Args:
            needed (u32): Number of bytes required.

        Raises:
            MemoryError: If reallocation fails.
            ValueError: If capacity would overflow.
        """
        cdef u32 new_size
        cdef unsigned char* new_buffer
        
        # Check for overflow in _pos + needed
        if needed > <u32>(0xFFFFFFFF) - self._pos:
            raise ValueError("Buffer size would overflow u32")
        
        if self._pos + needed > self._capacity:
            if self._capacity > <u32>(0xFFFFFFFF) // 2:
                new_size = self._pos + needed
            else:
                new_size = max(self._capacity * 2, self._pos + needed)
            # Check for overflow in new_size calculation
            if new_size < self._pos + needed:
                raise ValueError("Buffer capacity overflow")
            new_buffer = <unsigned char*>realloc(
                self._buffer, new_size * sizeof(unsigned char)
            )
            if not new_buffer:
                raise MemoryError("Failed to reallocate memory for BinaryWriter")
            self._buffer = new_buffer
            self._capacity = new_size
    
    cdef inline u32 length(self) nogil:
        """Return the number of bytes written so far.

        Returns:
            u32: Current write position (length).
        """
        return self._pos
    
    cdef void write_u8(self, u8 value):
        """Write an unsigned 8-bit integer.

        Args:
            value (u8): Value to write.
        """
        self._ensure_capacity(1)
        self._buffer[self._pos] = value
        self._pos += 1
    
    cdef void write_u16(self, u16 value):
        """Write an unsigned 16-bit integer.

        Args:
            value (u16): Value to write.
        """
        self._ensure_capacity(2)
        memcpy(&self._buffer[self._pos], &value, sizeof(u16))
        self._pos += 2
    
    cdef void write_u32(self, u32 value):
        """Write an unsigned 32-bit integer.

        Args:
            value (u32): Value to write.
        """
        self._ensure_capacity(4)
        memcpy(&self._buffer[self._pos], &value, sizeof(u32))
        self._pos += 4
    
    cdef void write_u64(self, u64 value):
        """Write an unsigned 64-bit integer.

        Args:
            value (u64): Value to write.
        """
        self._ensure_capacity(8)
        memcpy(&self._buffer[self._pos], &value, sizeof(u64))
        self._pos += 8
    
    cdef void write_chars(self, unsigned char* data, u32 length):
        """Write raw bytes from a C pointer.

        Args:
            data (unsigned char*): Source pointer.
            length (u32): Number of bytes to copy.
        """
        if length == 0:
            return
        self._ensure_capacity(length)
        memcpy(&self._buffer[self._pos], data, length)
        self._pos += length
    
    cdef bytes finalize(self):
        """Return the serialized bytes and reset the write position.

        Returns:
            bytes: Snapshot of the buffer contents.
        """
        cdef bytes result = PyBytes_FromStringAndSize(<char*>self._buffer, self._pos)
        self._pos = 0
        return result
    
    cdef inline void reset(self) nogil:
        """Reset the write position without returning data."""
        self._pos = 0


cdef class BinaryReader:
    """Fast, type-safe binary deserializer."""
    
    def __cinit__(self, bytes buffer not None):
        """Initialize the binary deserializer.

        Args:
            buffer (bytes): Byte string to read from.
        """
        cdef Py_ssize_t buf_len = len(buffer)
        if buf_len > <Py_ssize_t>0xFFFFFFFF:
            raise ValueError("Buffer length exceeds u32 maximum")
        self._buffer = buffer
        self._buf_view = buffer
        self._len = <u32>buf_len
        self._pos = 0
    
    cdef u8 read_u8(self):
        """Read an unsigned 8-bit integer.

        Returns:
            u8: The read value.

        Raises:
            ValueError: On buffer underrun.
        """
        cdef u8 value
        if self._len - self._pos < 1:
            raise ValueError("Buffer underrun reading u8")
        value = <u8>self._buf_view[self._pos]
        self._pos += 1
        return value

    cdef u16 read_u16(self):
        """Read an unsigned 16-bit integer.

        Returns:
            u16: The read value.

        Raises:
            ValueError: On buffer underrun.
        """
        cdef u16 value
        if self._len - self._pos < 2:
            raise ValueError("Buffer underrun reading u16")
        memcpy(&value, &self._buf_view[self._pos], sizeof(u16))
        self._pos += 2
        return value
    
    cdef u32 read_u32(self):
        """Read an unsigned 32-bit integer.

        Returns:
            u32: The read value.

        Raises:
            ValueError: On buffer underrun.
        """
        cdef u32 value
        if self._len - self._pos < 4:
            raise ValueError("Buffer underrun reading u32")
        memcpy(&value, &self._buf_view[self._pos], sizeof(u32))
        self._pos += 4
        return value
    
    cdef u64 read_u64(self):
        """Read an unsigned 64-bit integer.

        Returns:
            u64: The read value.

        Raises:
            ValueError: On buffer underrun.
        """
        cdef u64 value
        if self._len - self._pos < 8:
            raise ValueError("Buffer underrun reading u64")
        memcpy(&value, &self._buf_view[self._pos], sizeof(u64))
        self._pos += 8
        return value
