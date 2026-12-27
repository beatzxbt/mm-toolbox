from libc.stdint cimport uint64_t as u64
from libc.stddef cimport size_t
from posix.types cimport off_t

# C library externs
cdef extern from "sys/mman.h":
    void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) noexcept nogil
    int munmap(void* addr, size_t length) noexcept nogil
    int PROT_READ
    int PROT_WRITE
    int MAP_SHARED

cdef extern from "fcntl.h":
    int open(const char* path, int oflag, ...) noexcept nogil
    int O_RDWR
    int O_CREAT

cdef extern from "unistd.h":
    int ftruncate(int fd, off_t length) noexcept nogil
    int close(int fd) noexcept nogil

cdef extern from "sched.h":
    int sched_yield() noexcept nogil

cdef extern from "../../time/ctime_impl.h":
    long long c_time_monotonic_ns() noexcept nogil

from .header cimport ShmHeader

cdef extern from "c/shm_helpers.h":
    void shm_copy_from_ring(unsigned char* dst, const unsigned char* ring, u64 start,
                           u64 mask, size_t n, u64 capacity) noexcept nogil

cdef extern from "c/shm_core.h":
    enum:
        SHM_PEEK_EMPTY
        SHM_PEEK_OK
        SHM_PEEK_RETRY

    ctypedef struct ShmProducerContext:
        ShmHeader* hdr
        unsigned char* data
        u64 capacity
        u64 mask
        u64 cached_read
        u64 cached_write

    ctypedef struct ShmConsumerContext:
        ShmHeader* hdr
        unsigned char* data
        u64 capacity
        u64 mask
        int spin_wait

    u64 shm_record_span(u64 payload_len) noexcept nogil
    int shm_producer_claim(ShmHeader* hdr, u64 owner) noexcept nogil
    void shm_producer_release(ShmHeader* hdr, u64 owner) noexcept nogil
    int shm_producer_reserve(ShmProducerContext* ctx, u64 need, u64* dropped_out) noexcept nogil
    void shm_producer_write(ShmProducerContext* ctx, const unsigned char* payload,
                            size_t payload_len, u64 pos) noexcept nogil
    void shm_producer_publish(ShmProducerContext* ctx, u64 end) noexcept nogil
    int shm_snapshot_begin(ShmConsumerContext* ctx, u64* read_out, u64* write_out) noexcept nogil
    int shm_snapshot_record(ShmConsumerContext* ctx, u64 pos, u64 write, u64* len_out) noexcept nogil
    int shm_snapshot_valid(ShmConsumerContext* ctx, u64 read) noexcept nogil
    u64 shm_message_count(ShmConsumerContext* ctx) noexcept nogil
    int shm_is_full(ShmHeader* hdr, u64 capacity) noexcept nogil
    int shm_producer_insert(ShmProducerContext* ctx, const unsigned char* payload,
                           size_t payload_len, u64* dropped_out) noexcept nogil
    int shm_consumer_peek_available(ShmConsumerContext* ctx, u64* msg_len_out,
                                   u64* read_pos_out) noexcept nogil
    int shm_consumer_peek_status(ShmConsumerContext* ctx, u64* msg_len_out,
                                 u64* read_pos_out) noexcept nogil
    int shm_consumer_peek_bounded(ShmConsumerContext* ctx, u64 end_write_pos,
                                  u64* msg_len_out, u64* read_pos_out) noexcept nogil
    int shm_consumer_consume(ShmConsumerContext* ctx, unsigned char* dst,
                             u64 msg_len, u64 read_pos) noexcept nogil
    void shm_consumer_clear(ShmConsumerContext* ctx) noexcept nogil

# Constants
cdef u64 _MAGIC
cdef u64 _MPSC_MAGIC
cdef size_t _HEADER_ALIGN
cdef size_t _HEADER_SIZE
cdef size_t _MPSC_GLOBAL_HEADER_SIZE
cdef size_t _SUB_RING_HEADER_SIZE
cdef object _RETRY_SENTINEL
cdef Py_ssize_t _CONSUME_EMPTY
cdef Py_ssize_t _CONSUME_RETRY
cdef Py_ssize_t _CONSUME_TOO_SMALL

# Base class
cdef class _ShmRingBase:
    cdef void* _base
    cdef size_t _map_len
    cdef int _fd
    cdef bint _owner
    cdef u64 _owner_pid
    cdef bint _unlink_on_close
    cdef int _spin_wait
    cdef object _path_py
    cdef const char* _path

    cdef inline void _ensure_open(self)
    cdef void _release_lease(self) noexcept
    cdef inline void _close_map(self) noexcept
    cpdef void close(self)

cdef object _try_consume(ShmConsumerContext* ctx, Py_ssize_t limit=*, bint bounded=*, u64 end_write=*)
cdef Py_ssize_t _try_consume_into(
    ShmConsumerContext* ctx,
    bytearray dst,
    bytearray scratch,
    bint bounded=*,
    u64 end_write=*,
    bint raise_on_oversize=*,
) except -4
cdef list _snapshot(ShmConsumerContext* ctx)
cdef bint _insert_batch(ShmProducerContext* ctx, list items, u64* dropped)
cdef u64 _count(ShmHeader* hdr, unsigned char* data, u64 capacity)
cdef bint _full(ShmHeader* hdr, u64 capacity)
