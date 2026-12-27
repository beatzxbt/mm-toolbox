"""WorkerLogger implementation.

Lightweight per-thread logger that batches messages and forwards them
via shared memory to the MasterLogger.  Enforces a singleton per thread.
"""

import contextlib
import errno
import os
import struct
import sys
import threading
import time

from libc.stdint cimport (
    uint8_t as u8,
    uint32_t as u32,
    uint64_t as u64,
)

from mm_toolbox.time.time cimport time_ns
from mm_toolbox.ringbuffer.shm.mpsc import ShmMpscProducer

_SHM_MPSC_PRODUCER_TYPE = ShmMpscProducer

from mm_toolbox.logging.advanced.log cimport CLogLevel
from mm_toolbox.logging.advanced.protocol cimport (
    BinaryWriter,
    MessageType
)

from mm_toolbox.logging.advanced.config cimport LoggerConfig
from mm_toolbox.logging.advanced.config import _producer_ring_count


# Per-thread singleton guard
_worker_logger_local = threading.local()

_MPSC_SHM_MAGIC = 0x3253484D50


def _write_transport_diagnostic(name: bytes, message: str) -> None:
    """Write transport loss details where they remain visible without handlers."""
    worker_name = name.decode("utf-8", errors="replace")
    sys.stderr.write(f"[WorkerLogger {worker_name}] {message}\n")
    sys.stderr.flush()


def _attach_shm_producer(path, capacity_bytes, num_rings):
    """Attach to an existing SHM ring, retrying briefly if its creator is still initializing it."""
    cdef int attempt
    for attempt in range(5):
        try:
            return ShmMpscProducer(
                path=path,
                capacity_bytes=capacity_bytes,
                num_rings=num_rings,
                create=False,
            )
        except RuntimeError as exc:
            msg = str(exc)
            transient = (
                "too small" in msg
                or "header mismatch" in msg
                or "sub-header invalid" in msg
            )
            if not transient or attempt == 4:
                raise
            time.sleep(0.005)


def _read_shm_ring_capacity(str path, object expected_num_rings):
    """Read the actual per-shard capacity from an attached SHM global header."""
    try:
        with open(path, "rb") as fh:
            header = fh.read(24)
    except OSError:
        return None
    if len(header) < 24:
        return None
    magic, num_rings, ring_capacity = struct.unpack("<QQQ", header)
    if magic == _MPSC_SHM_MAGIC and num_rings == expected_num_rings and ring_capacity >= 8:
        return int(ring_capacity)
    return None


cdef class WorkerLogger:
    """Lightweight per-thread logger that batches messages for the master.

    Enforces a singleton per thread and flushes batched logs to a shared-memory
    MPSC ring either periodically or when size limits are reached.

    Attributes:
        _config (LoggerConfig): Active logger configuration.
        _name (bytes): UTF-8 encoded logger name.
        _len_name (int): Byte length of the logger name.
        _name_as_chars (unsigned char*): Pointer to the name bytes.
        _num_pending_logs (int): Number of logs in the current batch.
        _batch_writer (BinaryWriter): Accumulates batched log records.
        _batch_lock (threading.Lock): Protects batch operations.
        _transport (ShmMpscProducer): Shared-memory transport to the master.
        _stop_event (threading.Event): Signals shutdown.
        _timed_operations_thread (threading.Thread): Background flush thread.
    """

    def __cinit__(
        self,
        LoggerConfig config=None,
        str name=None,
    ):
        """Initialize the worker logger.

        Args:
            config (LoggerConfig): Logger settings; defaults to a new LoggerConfig().
            name (str): Worker name; defaults to ``WORKER<pid>``.

        Raises:
            RuntimeError: If another WorkerLogger is already active in this thread.
            ValueError: If the attached SHM shard capacity is too small for any log record.
        """
        cdef int producer_ring_count
        cdef object actual_ring_capacity
        cdef object total_capacity
        cdef object num_rings
        cdef u64 ring_budget
        cdef object record_budget

        self._config = config if config else LoggerConfig()

        self._name = (name if name else f"WORKER{os.getpid()}").encode('utf-8')
        self._len_name = len(self._name)
        self._name_as_chars = <unsigned char*>self._name
        producer_ring_count = _producer_ring_count(self._config)
        
        self._num_pending_logs = 0
        self._rejected_messages = 0
        self._transport_errors = 0
        self._overwritten_batches = 0
        self._overwrite_events = 0
        self._batch_writer = BinaryWriter(initial_capacity=1*1024*1024)  # 1MB baseline
        self._batch_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = threading.Event()
        self._shutdown_started = False

        # Singleton guard: only one WorkerLogger per thread
        if hasattr(_worker_logger_local, 'logger'):
            existing = _worker_logger_local.logger
            if existing.is_running():
                raise RuntimeError(
                    f"Only one WorkerLogger allowed per thread. "
                    f"Existing: {existing.get_name()}"
                )
            # If existing is not running, remove it and allow new creation
            delattr(_worker_logger_local, 'logger')

        # Try to attach to existing SHM ring first; create if not exists
        try:
            self._transport = _attach_shm_producer(
                self._config.path,
                self._config.shm_capacity_bytes,
                producer_ring_count,
            )
        except OSError as exc:
            if exc.errno != errno.ENOENT:
                raise
            try:
                self._transport = ShmMpscProducer(
                    path=self._config.path,
                    capacity_bytes=self._config.shm_capacity_bytes,
                    num_rings=producer_ring_count,
                    create=True,
                    unlink_on_close=False,
                )
            except FileExistsError:
                # Another first producer created the mapping after our attach
                # attempt. Reattach and claim an independent shard.
                self._transport = _attach_shm_producer(
                    self._config.path,
                    self._config.shm_capacity_bytes,
                    producer_ring_count,
                )

        # The wire header needs 21 bytes plus the worker name beyond records.
        # Prefer the attached transport's actual shard capacity over the
        # caller's configured capacity so mismatched worker configs stay safe.
        num_rings = max(1, int(getattr(self._transport, "num_rings", 1)))
        actual_ring_capacity = getattr(self._transport, "ring_capacity", None)
        if actual_ring_capacity is None:
            actual_ring_capacity = getattr(self._transport, "per_ring_capacity", None)
        if actual_ring_capacity is None and isinstance(self._transport, _SHM_MPSC_PRODUCER_TYPE):
            actual_ring_capacity = _read_shm_ring_capacity(self._config.path, num_rings)
        if actual_ring_capacity is not None:
            ring_budget = <u64>max(1, int(actual_ring_capacity))
        else:
            total_capacity = getattr(self._transport, "capacity_bytes", None)
            if total_capacity is None:
                total_capacity = self._config.shm_capacity_bytes
            ring_budget = <u64>max(1, int(total_capacity) // num_rings)

        # Eight bytes are reserved for the outer ring record length; its
        # capacity is aligned, so payloads within this bound also fit padding.
        record_budget = int(ring_budget) - (8 + 21 + self._len_name)
        if record_budget < 13:
            with contextlib.suppress(Exception):
                self._transport.close()
            self._transport = None
            raise ValueError(
                f"SHM shard capacity ({ring_budget} bytes) is too small for worker "
                f"name ({self._len_name} bytes) and minimum log record (13 bytes)"
            )
        self._max_batch_data_bytes = <u32>min(
            self._config.max_batch_bytes,
            record_budget,
            0xFFFFFFFF,
        )
        
        self._stop_event = threading.Event()
        
        try:
            self._timed_operations_thread = threading.Thread(
                target=self._timed_operations,
                daemon=True
            )
            self._timed_operations_thread.start()
        except Exception:
            with contextlib.suppress(Exception):
                self._transport.close()
            self._transport = None
            raise

        # Register this logger for the current thread
        _worker_logger_local.logger = self

        if self._config.emit_internal:
            self.debug(msg_bytes=f"WorkerLogger started; name: {self._name.decode()}".encode('utf-8'))

    cpdef void _timed_operations(self):
        """Background loop that flushes pending logs on an interval.

        Sleeps for ``flush_interval_s`` and then triggers a flush if logs
        are pending.
        """
        while not self._stop_event.is_set():
            if self._stop_event.wait(self._config.flush_interval_s):
                break
            try:
                with self._batch_lock:
                    if self._stop_event.is_set():
                        break
                    if self._num_pending_logs > 0:
                        self._flush_logs_locked()
            except Exception as exc:
                _write_transport_diagnostic(
                    self._name,
                    f"discarded pending batch after transport error: {exc}",
                )
                with self._batch_lock:
                    self._transport_errors += 1
                    self._rejected_messages += self._num_pending_logs
                    self._batch_writer.reset()
                    self._num_pending_logs = 0
            
    cdef void _flush_logs(self) except *:
        """Flush the current batch to shared memory (thread-safe).

        Acquires ``_batch_lock`` before serializing and sending.
        """
        with self._batch_lock:
            self._flush_logs_locked()
    
    cdef void _add_log_to_batch(self, CLogLevel clevel, u32 message_len, unsigned char* message) except *:
        """Append a single log record to the batch.

        Args:
            clevel (CLogLevel): Severity level.
            message_len (u32): Byte length of the message.
            message (unsigned char*): Pointer to the message bytes.
        """
        cdef u64 time_now_ns
        cdef u64 record_size
        with self._batch_lock:
            if self._stop_event.is_set():
                return
            record_size = 13 + <u64>message_len
            if record_size > self._max_batch_data_bytes:
                self._rejected_messages += 1
                _write_transport_diagnostic(
                    self._name,
                    f"dropped message of {message_len} bytes; maximum safe record batch is {self._max_batch_data_bytes} bytes",
                )
                return
            if self._batch_writer.length() + record_size > self._max_batch_data_bytes:
                self._flush_logs_locked()

            time_now_ns = time_ns()
            self._batch_writer.write_u64(time_now_ns)
            self._batch_writer.write_u8(<u8>clevel)
            self._batch_writer.write_u32(message_len)
            self._batch_writer.write_chars(message, message_len)
            self._num_pending_logs += 1

            # Size-based flush trigger
            if (self._num_pending_logs >= self._config.max_batch_messages or
                self._batch_writer.length() >= self._max_batch_data_bytes):
                self._flush_logs_locked()

    cdef void _flush_logs_locked(self) except *:
        """Flush the current batch (caller must hold ``_batch_lock``)."""
        cdef u32 batch_len
        cdef u32 data_len
        cdef BinaryWriter writer
        cdef bint inserted
        cdef u64 dropped
        if self._num_pending_logs == 0:
            return

        batch_len = self._batch_writer.length()
        # Check for overflow in data_len calculation
        if batch_len > <u32>(0xFFFFFFFF) - (4 + self._len_name + 4):
            raise ValueError("Batch data length would overflow")
        data_len = 4 + self._len_name + 4 + batch_len
        # Check for overflow in writer allocation size
        if data_len > <u32>(0xFFFFFFFF) - (1 + 8 + 4):
            raise ValueError("Writer allocation would overflow")
        writer = BinaryWriter(1 + 8 + 4 + data_len)
        writer.write_u8(<u8>MessageType.LOG)
        writer.write_u64(time_ns())
        writer.write_u32(data_len)
        writer.write_u32(self._len_name)
        writer.write_chars(self._name_as_chars, self._len_name)
        writer.write_u32(self._num_pending_logs)
        writer.write_chars(self._batch_writer._buffer, batch_len)
        try:
            inserted = self._transport.insert(writer.finalize())
            dropped = self._transport.last_insert_dropped
        except Exception as exc:
            self._transport_errors += 1
            self._rejected_messages += self._num_pending_logs
            _write_transport_diagnostic(
                self._name,
                f"discarded {self._num_pending_logs} logs ({batch_len} record bytes) after insert error: {exc}",
            )
            self._batch_writer.reset()
            self._num_pending_logs = 0
            return

        if not inserted:
            self._rejected_messages += self._num_pending_logs
            _write_transport_diagnostic(
                self._name,
                f"discarded {self._num_pending_logs} logs ({batch_len} record bytes); transport rejected insert #{self._transport.failed_inserts}",
            )
        elif dropped:
            self._overwritten_batches += dropped
            self._overwrite_events += 1
            # Avoid amplifying saturation with a diagnostic on every flush.
            if (self._overwrite_events & (self._overwrite_events - 1)) == 0:
                _write_transport_diagnostic(
                    self._name,
                    f"SHM overwrite dropped {self._overwritten_batches} older log batches "
                    f"(cumulative; diagnostics sampled)",
                )

        self._batch_writer.reset()
        self._num_pending_logs = 0

    cpdef dict get_transport_stats(self):
        """Return cumulative loss/error counts, retained after shutdown.

        Overwrites describe batches, not individual messages. These counts
        do not promise downstream handler delivery.
        """
        with self._batch_lock:
            return {
                "rejected_messages": self._rejected_messages,
                "transport_errors": self._transport_errors,
                "overwritten_batches": self._overwritten_batches,
            }

    cpdef void trace(self, bytes msg_bytes=b""):
        """Send a trace-level log message to the master.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if not self._stop_event.is_set() and CLogLevel.TRACE >= self._config.base_level:
            self._add_log_to_batch(CLogLevel.TRACE, len(msg_bytes), <unsigned char*>msg_bytes)

    cpdef void debug(self, bytes msg_bytes=b""):
        """Send a debug-level log message to the master.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if not self._stop_event.is_set() and CLogLevel.DEBUG >= self._config.base_level:
            self._add_log_to_batch(CLogLevel.DEBUG, len(msg_bytes), <unsigned char*>msg_bytes)
    
    cpdef void info(self, bytes msg_bytes=b""):
        """Send an info-level log message to the master.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if not self._stop_event.is_set() and CLogLevel.INFO >= self._config.base_level:
            self._add_log_to_batch(CLogLevel.INFO, len(msg_bytes), <unsigned char*>msg_bytes)
    
    cpdef void warning(self, bytes msg_bytes=b""):
        """Send a warning-level log message to the master.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if not self._stop_event.is_set() and CLogLevel.WARNING >= self._config.base_level:
            self._add_log_to_batch(CLogLevel.WARNING, len(msg_bytes), <unsigned char*>msg_bytes)
    
    cpdef void error(self, bytes msg_bytes=b""):
        """Send an error-level log message to the master.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if not self._stop_event.is_set() and CLogLevel.ERROR >= self._config.base_level:
            self._add_log_to_batch(CLogLevel.ERROR, len(msg_bytes), <unsigned char*>msg_bytes)

    cpdef void shutdown(self):
        """Gracefully shut down the worker logger.

        Performs a final flush, stops the background thread, and removes
        the thread-local singleton registration.
        """
        cdef bint is_initiator = False
        with self._shutdown_lock:
            if not self._shutdown_started:
                self._shutdown_started = True
                is_initiator = True

        if not is_initiator:
            if self._timed_operations_thread is not threading.current_thread():
                self._shutdown_done.wait()
            if getattr(_worker_logger_local, 'logger', None) is self:
                delattr(_worker_logger_local, 'logger')
            return

        try:
            if self._config.emit_internal:
                try:
                    self.debug(msg_bytes=f"Shutting down worker logger; name: {self._name.decode()}".encode('utf-8'))
                except Exception:
                    pass

            self._stop_event.set()

            # Final flush: _stop_event is set, so any _add_log_to_batch entering
            # _batch_lock after this flush will immediately return.
            try:
                self._flush_logs()
            except Exception as exc:
                with self._batch_lock:
                    self._transport_errors += 1
                    self._rejected_messages += self._num_pending_logs
                    self._batch_writer.reset()
                    self._num_pending_logs = 0
                _write_transport_diagnostic(
                    self._name,
                    f"discarded pending batch during shutdown after transport error: {exc}",
                )

            # Wait for thread and cleanup
            if self._timed_operations_thread is not threading.current_thread():
                try:
                    self._timed_operations_thread.join()
                except Exception as exc:
                    with self._batch_lock:
                        self._transport_errors += 1
                    _write_transport_diagnostic(self._name, f"flush thread join failed: {exc}")

            try:
                self._transport.close()
            except Exception as exc:
                with self._batch_lock:
                    self._transport_errors += 1
                _write_transport_diagnostic(self._name, f"transport close failed: {exc}")

            # Remove singleton registration only if it belongs to this worker
            if getattr(_worker_logger_local, 'logger', None) is self:
                delattr(_worker_logger_local, 'logger')
        finally:
            self._shutdown_done.set()

    cpdef bint is_running(self):
        """Check whether the logger is active.

        Returns:
            bool: True if the logger has not been shut down.
        """
        return not self._stop_event.is_set()
    
    cpdef str get_name(self):
        """Return the logger name.

        Returns:
            str: The decoded worker name.
        """
        return self._name.decode()

    cpdef LoggerConfig get_config(self):
        """Return the logger configuration.

        Returns:
            LoggerConfig: The active configuration object.
        """
        return self._config
