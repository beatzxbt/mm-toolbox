"""File handler for the standard logger.

Appends buffered log messages to a local text file, optionally
creating parent directories and the file itself on first open.
"""

import os
from typing import TextIO

from mm_toolbox.logging._remote import SHUTDOWN_TIMEOUT_S
from mm_toolbox.logging.standard.handlers.base import BaseLogHandler


class FileLogHandler(BaseLogHandler):
    """A log handler that appends log messages to a text file."""

    def __init__(self, filepath: str, create: bool = False) -> None:
        """Initialize the FileLogHandler with a target file path.

        Args:
            filepath (str): Path to the text file for appending logs.
                Must end with ".txt".
            create (bool): If True, create the file and parent directories
                if they do not exist. Defaults to False.

        Raises:
            ValueError: If the provided filepath does not end with ".txt".

        """
        super().__init__()

        if not filepath.endswith(".txt"):
            raise ValueError(
                f"Invalid filepath; expected string ending with '.txt' but got "
                f"{filepath}"
            )

        self.filepath = filepath
        self._create = create
        self._file: TextIO | None = None

    def open(self) -> None:
        """Open the file for appending. Called by Logger."""
        if self._file is not None and not self._file.closed:
            super().open()
            return

        if self._create:
            directory = os.path.dirname(self.filepath)
            if directory:
                os.makedirs(directory, exist_ok=True)
        elif not os.path.exists(self.filepath):
            raise FileNotFoundError(
                f"Target file does not exist and create=False: {self.filepath}"
            )

        file = open(self.filepath, "a", encoding="utf-8")
        try:
            super().open()
        except Exception:
            file.close()
            raise
        self._file = file

    def push(self, buffer: list[str]) -> None:
        """Append buffered messages to the file.

        Args:
            buffer (list[str]): List of formatted log messages.

        Raises:
            RuntimeError: If the handler is not open or has been closed.

        """
        if not buffer:
            return
        if self._file is None or self._file.closed:
            raise RuntimeError(
                "handler is closed" if self._delivery_closed else "handler is not open"
            )
        self._file.write("\n".join(buffer) + "\n")
        self._file.flush()

    def close(self, timeout_s: float = SHUTDOWN_TIMEOUT_S) -> None:
        """Close the file handle."""
        if self._file is not None:
            try:
                self._file.close()
            except Exception as exc:
                self._handle_exception(exc, "close")
            self._file = None
        super().close(timeout_s=timeout_s)
