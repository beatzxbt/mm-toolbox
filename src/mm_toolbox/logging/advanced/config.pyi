"""Type stubs for config module."""

from mm_toolbox.logging.advanced.pylog import PyLogLevel

class LoggerConfig:
    """Configuration class for the logging system."""

    @property
    def base_level(self) -> int: ...
    @property
    def do_stdout(self) -> bool: ...
    @property
    def str_format(self) -> str: ...
    @property
    def path(self) -> str: ...
    @property
    def flush_interval_s(self) -> float: ...
    @property
    def emit_internal(self) -> bool: ...
    @property
    def shm_capacity_bytes(self) -> int: ...
    @property
    def max_batch_messages(self) -> int: ...
    @property
    def max_batch_bytes(self) -> int: ...
    def __init__(
        self,
        base_level: PyLogLevel | None = None,
        do_stdout: bool = False,
        str_format: str = "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        path: str | None = None,
        flush_interval_s: float = 1.0,
        emit_internal: bool = False,
        shm_capacity_bytes: int = 67108864,
        max_batch_messages: int = 10000,
        max_batch_bytes: int = 1048576,
    ) -> None:
        """Initialize the LoggerConfig with transport, path, and format settings.

        Args:
            base_level: The minimum log level to process. Defaults to PyLogLevel.INFO.
            do_stdout: Whether to print to stdout. Defaults to False.
            str_format: The format string for log messages, similar to Python's
                default logger. Supports standard format placeholders like
                %(asctime)s, %(name)s, %(levelname)s, and %(message)s.
                Defaults to '%(asctime)s [%(levelname)s] %(name)s - %(message)s'.
                Must contain at least %(message)s to be valid.
            path: The connection path for the transport protocol. Defaults to a randomized per-process path.
            flush_interval_s: Positive interval (seconds) to pace flush cycles. Defaults to 1.0.
            emit_internal: If True, emit internal startup/shutdown logs. Defaults to False.
            shm_capacity_bytes: Shared memory ring buffer capacity in bytes. Defaults to 64MB.
            max_batch_messages: Max messages before forced flush. Defaults to 10000.
            max_batch_bytes: Max bytes before forced flush. Defaults to 1MB.
        """
        ...
