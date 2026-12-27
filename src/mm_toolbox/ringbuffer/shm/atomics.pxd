from libc.stdint cimport uint64_t as u64


cdef extern from *:
    unsigned long long __atomic_load_n(unsigned long long* ptr, int memorder) noexcept nogil
    void __atomic_store_n(unsigned long long* ptr, unsigned long long val, int memorder) noexcept nogil
    unsigned long long __atomic_add_fetch(unsigned long long* ptr, unsigned long long val, int memorder) noexcept nogil
    unsigned long long __atomic_sub_fetch(unsigned long long* ptr, unsigned long long val, int memorder) noexcept nogil


cdef int _ATOMIC_RELAXED
cdef int _ATOMIC_ACQUIRE
cdef int _ATOMIC_RELEASE
cdef int _ATOMIC_ACQ_REL

cdef u64 atomic_load_acquire(u64* p) noexcept nogil
cdef void atomic_store_release(u64* p, u64 v) noexcept nogil
cdef u64 atomic_add(u64* p, u64 delta) noexcept nogil
cdef u64 atomic_sub(u64* p, u64 delta) noexcept nogil
