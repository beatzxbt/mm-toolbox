from mm_toolbox.logging.advanced.config cimport LoggerConfig
from mm_toolbox.logging.advanced.log cimport CLogLevel

cdef class MasterLogger:
    cdef:
        LoggerConfig    _config
        list            _log_handlers
        object          _shm_producer
        object          _transport
        object          _timed_operations_thread
        object          _stop_event
        object          _last_reported_drops
        double          _shutdown_deadline
        bint            _unlink_shm_on_close
        object          _handlers_lock
        bint            _handlers_closed
        object          _shutdown_lock
        bint            _shutdown_started

    cpdef list          _decode_worker_message(self, bytes serialized_message)
    cpdef void          _timed_operations(self)
    cdef void           _dispatch_messages(self, list messages)
    cdef void           _push_logs(self, list logs)
    cdef void           _log_direct(self, CLogLevel level, bytes msg_bytes)
    cdef void           _report_transport_drops(self)

    cpdef void          trace(self, bytes msg_bytes=*)
    cpdef void          debug(self, bytes msg_bytes=*)
    cpdef void          info(self, bytes msg_bytes=*)
    cpdef void          warning(self, bytes msg_bytes=*)
    cpdef void          error(self, bytes msg_bytes=*)
    cpdef void          shutdown(self, double timeout_s=*)

    cpdef bint          is_running(self)
    cpdef LoggerConfig  get_config(self)
