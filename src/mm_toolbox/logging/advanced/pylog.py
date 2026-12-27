"""Python-accessible types for the advanced logging system."""

from collections.abc import Iterator
from enum import IntEnum
from typing import Self

from msgspec import Struct

from mm_toolbox.time import time_iso8601


class PyLogLevel(IntEnum):
    """Python-accessible log level enumeration."""

    TRACE = 0
    DEBUG = 1
    INFO = 2
    WARNING = 3
    ERROR = 4

    def is_lower(self, other: Self) -> bool:
        """Check if this log level is lower than another log level."""
        return self.value < other.value

    def is_higher(self, other: Self) -> bool:
        """Check if this log level is higher than another log level."""
        return self.value > other.value


class PyLog(Struct):
    """Python-accessible log message structure."""

    timestamp_ns: int
    name: bytes | memoryview
    level: PyLogLevel
    message: bytes | memoryview

    def __iter__(self) -> Iterator[int | bytes | memoryview]:
        """Yield fields in fixed order: timestamp, name, level, message."""
        yield self.timestamp_ns
        yield self.name
        yield self.level
        yield self.message

    def __getitem__(self, index: int) -> int | bytes | memoryview:
        """Provide tuple-like indexing for log fields.

        Args:
            index (int): Field index (0-3).

        Returns:
            int | bytes | PyLogLevel: Field value at the given index.

        Raises:
            IndexError: If ``index`` is outside the range ``0..3``.

        """
        if index == 0:
            return self.timestamp_ns
        if index == 1:
            return self.name
        if index == 2:
            return self.level
        if index == 3:
            return self.message
        raise IndexError("PyLog index out of range")


def format_log(log: PyLog, str_format: str) -> str:
    """Format owned bytes or zero-copy decoded fields with the event timestamp."""
    asctime = (
        "1970-01-01T00:00:00.000Z"
        if log.timestamp_ns == 0
        else time_iso8601(log.timestamp_ns / 1e9)
    )
    return str_format % {
        "asctime": asctime,
        "levelname": log.level.name,
        "name": bytes(log.name).decode("utf-8", errors="replace"),
        "message": bytes(log.message).decode("utf-8", errors="replace"),
    }
