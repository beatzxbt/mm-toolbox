from libc.stdint cimport int64_t
from mm_toolbox.logging.advanced.log cimport CLogLevel

cdef class LoggerConfig:
    cdef:
        readonly CLogLevel  base_level
        readonly bint       do_stdout
        readonly str        str_format
        readonly str        path
        readonly double     flush_interval_s
        readonly bint       emit_internal
        readonly int64_t    shm_capacity_bytes
        readonly int        max_batch_messages
        readonly int        max_batch_bytes

    cdef inline CLogLevel set_base_level_to_clog_level(self, object level)
