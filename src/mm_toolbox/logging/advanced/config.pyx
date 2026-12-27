"""Logger configuration definitions and level mapping.

Provides the LoggerConfig cdef class used by both MasterLogger and
WorkerLogger to control log levels, formatting, shared memory capacity,
and batching behaviour.
"""

import os
import secrets

from mm_toolbox.logging.advanced.pylog import PyLogLevel
from libc.math cimport isfinite
from libc.stdint cimport int64_t
from mm_toolbox.logging.advanced.log cimport CLogLevel


def _get_default_shm_path():
    """Generate a secure, per-process SHM path."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "/tmp")
    token = secrets.token_hex(8)
    return f"{runtime_dir}/mm_toolbox_logger_{token}.shm"


def _producer_ring_count(config):
    """Choose enough bounded producer shards for the configured batch size.

    The total shared-memory capacity is split across shards. Keeping each
    shard at least the rounded-up batch limit plus protocol/name headroom
    prevents a default batch from becoming larger than a producer's ring.
    A fixed upper bound avoids creating thousands of tiny shards for unusually
    small batch settings. One shard is reserved by the master itself.
    """
    required = max(65536, int(config.max_batch_bytes) + 65536 + 21)
    per_ring = 1 << (required - 1).bit_length()
    return max(2, min(64, int(config.shm_capacity_bytes) // per_ring))


cdef class LoggerConfig:
    def __cinit__(
        self,
        object base_level=None,
        bint do_stdout=False,
        str str_format not None="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        str path=None,
        double flush_interval_s=1.0,
        bint emit_internal=False,
        int64_t shm_capacity_bytes=67108864,
        int max_batch_messages=10000,
        int max_batch_bytes=1048576,
    ):
        """
        Initialize the LoggerConfig with transport, path, and format settings.
        
        Args:
            base_level (PyLogLevel): The minimum log level to process. Defaults to `PyLogLevel.INFO`.
            do_stdout (bool): Whether to print to stdout. Defaults to False.
            str_format (str): The format string for log messages, similar to Python's default logger.
                Supports standard format placeholders like %(asctime)s, %(name)s, %(levelname)s, 
                and %(message)s. Defaults to '%(asctime)s [%(levelname)s] %(name)s - %(message)s'.
                Must contain at least %(message)s to be valid.
            path (str): The connection path for the transport protocol. Defaults to a randomized path.
            flush_interval_s (float): Positive interval (seconds) to pace flush cycles. Defaults to 1.0.
            emit_internal (bool): If True, emit internal startup/shutdown logs. Defaults to False.
            shm_capacity_bytes (int): Shared memory ring buffer capacity in bytes. Defaults to 64MB.
            max_batch_messages (int): Max messages before forced flush. Defaults to 10000.
            max_batch_bytes (int): Max bytes before forced flush. Defaults to 1MB.
        """
        if base_level is None:
            base_level = PyLogLevel.INFO
        self.base_level = self.set_base_level_to_clog_level(base_level)
        self.do_stdout = do_stdout

        if "%(message)s" not in str_format:
            raise ValueError("Format string must contain at least the '%(message)s' placeholder")
        try:
            _ = str_format % {
                "asctime": "",
                "name": "",
                "levelname": "",
                "message": "",
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid format string {str_format!r}: {exc}") from exc
        self.str_format = str_format
        
        if path is None:
            path = _get_default_shm_path()
        self.path = path

        self.flush_interval_s = flush_interval_s
        if not isfinite(self.flush_interval_s) or self.flush_interval_s <= 0.0:
            raise ValueError(f"Invalid flush interval; expected a positive number but got '{self.flush_interval_s}'")

        self.emit_internal = emit_internal

        self.shm_capacity_bytes = shm_capacity_bytes
        if self.shm_capacity_bytes <= 0:
            raise ValueError(f"Invalid shm_capacity_bytes; expected >0 but got '{self.shm_capacity_bytes}'")

        self.max_batch_messages = max_batch_messages
        if self.max_batch_messages <= 0:
            raise ValueError(f"Invalid max_batch_messages; expected >0 but got '{self.max_batch_messages}'")

        self.max_batch_bytes = max_batch_bytes
        if self.max_batch_bytes <= 0:
            raise ValueError(f"Invalid max_batch_bytes; expected >0 but got '{self.max_batch_bytes}'")

    cdef inline CLogLevel set_base_level_to_clog_level(self, object level):
        """Maps a PyLogLevel to a CLogLevel."""
        if isinstance(level, bool) or not isinstance(level, int):
            raise ValueError(f"Unknown base log level: {level}")
        if level == PyLogLevel.TRACE:
            return CLogLevel.TRACE
        elif level == PyLogLevel.DEBUG:
            return CLogLevel.DEBUG
        elif level == PyLogLevel.INFO:
            return CLogLevel.INFO
        elif level == PyLogLevel.WARNING:
            return CLogLevel.WARNING
        elif level == PyLogLevel.ERROR:
            return CLogLevel.ERROR
        raise ValueError(f"Unknown base log level: {level}")
