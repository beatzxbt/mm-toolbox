"""MasterLogger implementation.

Aggregates binary log messages from WorkerLogger instances, decodes them,
and forwards decoded PyLog records to a list of handlers.  Runs a background
thread that drains a shared-memory MPSC ring.
"""

import contextlib
import os
import sys
import threading
from threading import Lock as _Lock, RLock as _RLock, current_thread as _current_thread
import time

from libc.string cimport memcpy
from libc.stdint cimport (
    uint8_t as u8,
    uint32_t as u32,
    uint64_t as u64,
)

from mm_toolbox.ringbuffer.shm.mpsc import ShmMpscConsumer, ShmMpscProducer

from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.config cimport LoggerConfig
from mm_toolbox.logging.advanced.config import _producer_ring_count
from mm_toolbox.logging.advanced.log cimport CLogLevel
from mm_toolbox.logging.advanced.protocol cimport BinaryReader
from mm_toolbox.logging.advanced.pylog import PyLog, PyLogLevel, format_log
from mm_toolbox.time.time cimport time_ns
from mm_toolbox.time.time import time_monotonic_ns


def _attach_existing_shm_producer(path, capacity_bytes, num_rings):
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


cdef class MasterLogger:
    """Central log aggregator that receives binary messages from workers.

    Decodes batched CLog messages and forwards PyLog records to registered
    handlers.  Runs a background thread to drain a shared-memory MPSC ring.

    Attributes:
        _config (LoggerConfig): Active logger configuration.
        _log_handlers (list[BaseLogHandler]): Registered output handlers.
        _shm_producer (ShmMpscProducer): Shared-memory ring producer.
        _transport (ShmMpscConsumer): IPC transport for message consumption.
        _stop_event (threading.Event): Signals shutdown to the background thread.
        _timed_operations_thread (threading.Thread): Background drain/flush thread.
    """
    def __cinit__(
        self,
        LoggerConfig config=None,
        log_handlers=None,
    ):
        cdef int ring_count
        self._config = config
        if self._config is None:
            self._config = LoggerConfig()

        self._log_handlers = list(log_handlers) if log_handlers is not None else []

        # Verify that all handlers are valid
        for handler in self._log_handlers:
            if not isinstance(handler, BaseLogHandler):
                raise TypeError(f"Invalid handler type; expected BaseLogHandler but got {handler.__class__}")

            # Mainly for forwarding the str_format to the handler for formatting log messages
            # where the final point is not a code environment (eg Discord, Telegram, etc).
            handler.add_primary_config(self._config)

        ring_count = _producer_ring_count(self._config)
        self._unlink_shm_on_close = False

        # Create the SHM ring, or cleanly attach if an early worker created it first.
        # In both cases, the master owns cleanup and unlinks the SHM path on shutdown.
        try:
            self._shm_producer = ShmMpscProducer(
                path=self._config.path,
                capacity_bytes=self._config.shm_capacity_bytes,
                num_rings=ring_count,
                create=True,
                unlink_on_close=True,
            )
        except FileExistsError:
            self._shm_producer = _attach_existing_shm_producer(
                self._config.path,
                self._config.shm_capacity_bytes,
                ring_count,
            )
            self._unlink_shm_on_close = True

        self._transport = None
        self._last_reported_drops = 0
        self._shutdown_deadline = (time_monotonic_ns() / 1e9) + 2.0
        self._handlers_lock = _RLock()
        self._handlers_closed = False
        self._shutdown_lock = _Lock()
        self._shutdown_started = False

        self._stop_event = threading.Event()

        try:
            self._timed_operations_thread = threading.Thread(
                target=self._timed_operations,
                daemon=True
            )
            self._timed_operations_thread.start()
        except Exception:
            if self._shm_producer is not None:
                with contextlib.suppress(Exception):
                    self._shm_producer.close()
                self._shm_producer = None
            if self._unlink_shm_on_close:
                with contextlib.suppress(OSError):
                    os.unlink(self._config.path)
                self._unlink_shm_on_close = False
            raise

    cpdef list _decode_worker_message(self, bytes serialized_message):
        """Decode a batched binary message from a worker into PyLog objects.

        Args:
            serialized_message (bytes): Raw binary payload from the SHM ring.

        Returns:
            list[PyLog]: Decoded log records.

        Raises:
            TypeError: If ``serialized_message`` is None.
            ValueError: If the message is malformed or truncated.
        """
        if serialized_message is None:
            raise TypeError("serialized_message must be bytes, not None")
        cdef:
            BinaryReader reader = BinaryReader(serialized_message)
            const unsigned char[:] buffer_view = serialized_message
            object serialized_view = memoryview(serialized_message)
            u8 msg_type = reader.read_u8()  # Ignore if not needed
            u64 batch_ts = reader.read_u64()  # Ignore if not needed
            u32 data_len = reader.read_u32()
            u32 data_start = reader._pos
            u32 data_end

            u32 cursor
            u32 worker_name_len
            u32 worker_name_start
            u32 worker_name_end
            bytes worker_name
            u32 num_logs

            list decoded_logs = []
            u64 timestamp_ns
            u8 level_int
            object pylevel
            u32 message_len
            u32 message_start
            u32 message_end
            object message_view

            u32 i

        if msg_type != 0:
            raise ValueError(f"Unknown worker message type: {msg_type}")

        # Integer overflow check before adding data_start + data_len
        if data_start > reader._len or data_len > reader._len - data_start:
            raise ValueError("Message data_len exceeds available buffer")

        data_end = data_start + data_len
        cursor = data_start

        if data_end - cursor < 4:
            raise ValueError("Buffer underrun reading worker name length")
        memcpy(&worker_name_len, &buffer_view[cursor], sizeof(u32))
        cursor += 4

        worker_name_start = cursor
        if worker_name_len > data_end - worker_name_start:
            raise ValueError("Buffer underrun reading worker name")
        worker_name_end = worker_name_start + worker_name_len
        worker_name = bytes(serialized_view[worker_name_start:worker_name_end])
        cursor = worker_name_end

        if data_end - cursor < 4:
            raise ValueError("Buffer underrun reading log count")
        memcpy(&num_logs, &buffer_view[cursor], sizeof(u32))
        cursor += 4

        # Validate num_logs against remaining bytes
        cdef u32 max_possible_logs = (data_end - cursor) // 13
        if num_logs > max_possible_logs:
            raise ValueError("num_logs impossibly large for payload")

        for i in range(num_logs):
            if data_end - cursor < 8:
                raise ValueError("Buffer underrun reading log timestamp")
            memcpy(&timestamp_ns, &buffer_view[cursor], sizeof(u64))
            cursor += 8

            if data_end - cursor < 1:
                raise ValueError("Buffer underrun reading log level")
            level_int = <u8>buffer_view[cursor]
            cursor += 1

            if data_end - cursor < 4:
                raise ValueError("Buffer underrun reading message length")
            memcpy(&message_len, &buffer_view[cursor], sizeof(u32))
            cursor += 4

            message_start = cursor
            if message_len > data_end - message_start:
                raise ValueError("Buffer underrun reading log message")
            message_end = message_start + message_len
            message_view = serialized_view[message_start:message_end]
            cursor = message_end

            # Convert CLogLevel int to PyLogLevel
            if level_int == 0:  # TRACE
                pylevel = PyLogLevel.TRACE
            elif level_int == 1:  # DEBUG
                pylevel = PyLogLevel.DEBUG
            elif level_int == 2:  # INFO
                pylevel = PyLogLevel.INFO
            elif level_int == 3:  # WARNING
                pylevel = PyLogLevel.WARNING
            elif level_int == 4:  # ERROR
                pylevel = PyLogLevel.ERROR
            else:
                raise ValueError(f"Unknown log level: {level_int}")
            
            decoded_logs.append(PyLog(
                timestamp_ns=timestamp_ns,
                name=worker_name,
                level=pylevel,
                message=message_view
            ))

        if cursor != data_end or data_end != reader._len:
            raise ValueError("Unexpected trailing bytes in worker message")
        return decoded_logs

    cdef void _dispatch_messages(self, list messages):
        """Isolate malformed frames and failing handlers within a drained batch."""
        for message in messages:
            try:
                decoded_logs = self._decode_worker_message(message)
            except ValueError as exc:
                sys.stderr.write(f"[MasterLogger] rejected worker message: {exc}\n")
                continue
            self._push_logs(decoded_logs)

    cdef void _push_logs(self, list logs):
        if self._config.do_stdout:
            try:
                for log in logs:
                    sys.stdout.write(format_log(log, self._config.str_format) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                sys.stderr.write(f"[MasterLogger] stdout error: {exc}\n")
        for handler in self._log_handlers:
            try:
                handler.push(logs)
            except Exception as exc:
                handler._handle_exception(exc, "push")

    cpdef void _timed_operations(self):
        """Drain worker frames until shutdown, then perform one final drain."""
        try:
            try:
                self._transport = ShmMpscConsumer(path=self._config.path)
            except Exception as exc:
                sys.stderr.write(f"[MasterLogger] error attaching consumer: {exc}\n")
                sys.stderr.flush()
                return

            while not self._stop_event.is_set():
                try:
                    self._dispatch_messages(self._transport.consume_all())
                except Exception as exc:
                    sys.stderr.write(f"[MasterLogger] error consuming messages: {exc}\n")
                self._report_transport_drops()
                self._stop_event.wait(0.001)

            try:
                self._dispatch_messages(self._transport.consume_all())
                self._report_transport_drops()
            except Exception as exc:
                sys.stderr.write(f"[MasterLogger] error during final drain: {exc}\n")
                sys.stderr.flush()
        finally:
            self._stop_event.set()

            if self._transport is not None:
                with contextlib.suppress(Exception):
                    self._transport.close()
                self._transport = None

            # The consumer thread owns cleanup so a timed-out shutdown never
            # unmaps the creator transport while this thread can still use it.
            if self._shm_producer is not None:
                with contextlib.suppress(Exception):
                    self._shm_producer.close()
                self._shm_producer = None

            if self._unlink_shm_on_close:
                with contextlib.suppress(OSError):
                    os.unlink(self._config.path)
                self._unlink_shm_on_close = False

            with self._shutdown_lock:
                if not self._shutdown_started:
                    self._shutdown_deadline = max(
                        self._shutdown_deadline,
                        (time_monotonic_ns() / 1e9) + 2.0,
                    )

            with self._handlers_lock:
                self._handlers_closed = True
                for handler in self._log_handlers:
                    remaining = max(0.0, self._shutdown_deadline - (time_monotonic_ns() / 1e9))
                    try:
                        handler.close(timeout_s=remaining)
                    except Exception as e:
                        sys.stderr.write(f"[MasterLogger] handler close failed: {e}\n")

    cdef void _report_transport_drops(self):
        """Report new cumulative SHM overwrites once, independent of log level."""
        cdef object current
        cdef object delta
        if self._transport is None:
            return
        current = self._transport.dropped_count
        if current > self._last_reported_drops:
            delta = current - self._last_reported_drops
            sys.stderr.write(
                f"[MasterLogger] SHM transport dropped {delta} log batches "
                f"(cumulative {current})\n"
            )
            sys.stderr.flush()
            self._last_reported_drops = current

    cdef void _log_direct(self, CLogLevel level, bytes msg_bytes):
        """Send a log directly to handlers without going through IPC.

        Args:
            level (CLogLevel): Severity level.
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        cdef object py_level
        if level == CLogLevel.TRACE:
            py_level = PyLogLevel.TRACE
        elif level == CLogLevel.DEBUG:
            py_level = PyLogLevel.DEBUG
        elif level == CLogLevel.INFO:
            py_level = PyLogLevel.INFO
        elif level == CLogLevel.WARNING:
            py_level = PyLogLevel.WARNING
        elif level == CLogLevel.ERROR:
            py_level = PyLogLevel.ERROR
        else:
            raise ValueError(f"Unknown internal log level: {level}")

        cdef list log = [PyLog(
            timestamp_ns=time_ns(),
            name=b"MASTER",
            level=py_level,
            message=msg_bytes,
        )]
        with self._handlers_lock:
            if self._stop_event.is_set() or self._handlers_closed:
                return
            self._push_logs(log)

    cpdef void trace(self, bytes msg_bytes=b""):
        """Send a trace-level log message directly to handlers.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if (
            not self._stop_event.is_set()
            and self._config.base_level <= CLogLevel.TRACE
        ):
            self._log_direct(CLogLevel.TRACE, msg_bytes)
    
    cpdef void debug(self, bytes msg_bytes=b""):
        """Send a debug-level log message directly to handlers.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if (
            not self._stop_event.is_set()
            and self._config.base_level <= CLogLevel.DEBUG
        ):
            self._log_direct(CLogLevel.DEBUG, msg_bytes)
    
    cpdef void info(self, bytes msg_bytes=b""):
        """Send an info-level log message directly to handlers.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if (
            not self._stop_event.is_set()
            and self._config.base_level <= CLogLevel.INFO
        ):
            self._log_direct(CLogLevel.INFO, msg_bytes)
    
    cpdef void warning(self, bytes msg_bytes=b""):
        """Send a warning-level log message directly to handlers.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if (
            not self._stop_event.is_set()
            and self._config.base_level <= CLogLevel.WARNING
        ):
            self._log_direct(CLogLevel.WARNING, msg_bytes)
    
    cpdef void error(self, bytes msg_bytes=b""):
        """Send an error-level log message directly to handlers.

        Args:
            msg_bytes (bytes): UTF-8 encoded message payload.
        """
        if msg_bytes is None:
            raise TypeError("msg_bytes must be bytes, not None")
        if (
            not self._stop_event.is_set()
            and self._config.base_level <= CLogLevel.ERROR
        ):
            self._log_direct(CLogLevel.ERROR, msg_bytes)

    cpdef void shutdown(self, double timeout_s=2.0):
        """
        Flush any remaining messages and shuts down the master logger.

        This method stops accepting new messages from worker loggers and 
        then stops the connection.

        Warning:
            After calling `shutdown()`, this logger cannot be used again.
        """
        cdef bint is_initiator = False
        cdef double caller_deadline
        cdef double remaining

        with self._shutdown_lock:
            if not self._shutdown_started:
                self._shutdown_started = True
                is_initiator = True
                self._shutdown_deadline = (time_monotonic_ns() / 1e9) + max(0.0, timeout_s)
                self._stop_event.set()
            caller_deadline = self._shutdown_deadline

        # One monotonic deadline covers drain-thread exit and its cooperative
        # cleanup of the consumer, creator mapping, and handlers. Concurrent
        # callers wait for the same teardown rather than returning early.
        if self._timed_operations_thread is not _current_thread():
            if self._timed_operations_thread.is_alive():
                remaining = max(0.0, caller_deadline - (time_monotonic_ns() / 1e9))
                self._timed_operations_thread.join(timeout=remaining)
            if is_initiator and self._timed_operations_thread.is_alive():
                sys.stderr.write(
                    "[MasterLogger] shutdown deadline exceeded; SHM mappings remain "
                    "open until the drain thread exits\n"
                )
                sys.stderr.flush()
    
    cpdef bint is_running(self):
        """Check if the master logger is running."""
        return not self._stop_event.is_set()

    cpdef LoggerConfig get_config(self):
        """Get the configuration of the master logger."""
        return self._config
