"""Layer 3 — Integration tests for the advanced logging binary protocol.

Because ``BinaryWriter`` and ``BinaryReader`` are cdef-only Cython classes,
the protocol is validated indirectly through worker/master integration.
Covers round-trip correctness, batching, binary payloads (null/high bytes),
multiprocess delivery, empty messages, 1 MB messages, and unicode worker names.
"""

from __future__ import annotations

import multiprocessing
import struct

import pytest

from mm_toolbox.logging.advanced.config import LoggerConfig
from mm_toolbox.logging.advanced.handlers.base import BaseLogHandler
from mm_toolbox.logging.advanced.handlers.file import FileLogHandler
from mm_toolbox.logging.advanced.master import MasterLogger
from mm_toolbox.logging.advanced.pylog import PyLog, PyLogLevel
from mm_toolbox.logging.advanced.worker import WorkerLogger


class CaptureHandler(BaseLogHandler):
    """Test-double handler that captures every received log for inspection."""

    def __init__(self):
        super().__init__()
        self.logs: list[PyLog] = []

    def push(self, logs: list[PyLog]) -> None:
        """Append the entire batch to an internal list.

        Args:
            logs: Batch of log entries received from the master.
        """
        self.logs.extend(logs)


def _protocol_worker(path: str, name: str, messages: list[bytes]) -> None:
    """Target function for a multiprocessing worker that sends binary messages.

    Args:
        path: IPC shared-memory path.
        name: Worker name tag.
        messages: List of raw byte payloads to log.
    """
    config = LoggerConfig(path=path)
    logger = WorkerLogger(config=config, name=name)
    try:
        for msg in messages:
            logger.info(msg_bytes=msg)
    finally:
        logger.shutdown()


class TestProtocolIndirect:
    """Layer 3 — Indirect protocol validation via worker/master integration."""

    def test_protocol_roundtrip_basic(self, tmp_path):
        """Given a single INFO message, the master receives the exact name, level, and payload."""
        path = str(tmp_path / "test_protocol_basic.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="TEST")
            worker.info(msg_bytes=b"hello world")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert handler.logs[0].name == b"TEST"
        assert bytes(handler.logs[0].message) == b"hello world"
        assert handler.logs[0].level == PyLogLevel.INFO

    def test_protocol_multiple_messages(self, tmp_path):
        """Given 25 messages, all are decoded and delivered despite batching boundaries."""
        path = str(tmp_path / "test_protocol_multi.shm")
        config = LoggerConfig(path=path, max_batch_messages=10)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        messages = [f"message_{i}".encode() for i in range(25)]
        try:
            worker = WorkerLogger(config=config, name="BATCH")
            for msg in messages:
                worker.info(msg_bytes=msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        received_messages = [bytes(log.message) for log in handler.logs]
        assert received_messages == messages

    def test_protocol_binary_payload(self, tmp_path):
        """Given payloads with null bytes, high bytes, and mixed content, they survive round-trip intact."""
        path = str(tmp_path / "test_protocol_binary.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        payloads = [
            b"\x00\x01\x02\x03",
            b"\xff\xfe\xfd\xfc",
            b"\x00" * 100,
            b"\xff" * 100,
            b"mixed\x00null\xffhigh",
        ]
        try:
            worker = WorkerLogger(config=config, name="BINARY")
            for payload in payloads:
                worker.info(msg_bytes=payload)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        received = [bytes(log.message) for log in handler.logs]
        assert received == payloads

    def test_protocol_multiprocess(self, tmp_path):
        """Given a separate process emitting 10 messages, the master receives all of them."""
        path = str(tmp_path / "test_protocol_mp.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        messages = [f"proc_msg_{i}".encode() for i in range(10)]
        p = multiprocessing.Process(
            target=_protocol_worker,
            args=(path, "MPWORKER", messages),
        )
        try:
            p.start()
            p.join(timeout=10.0)
            assert p.exitcode == 0
        finally:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
            master.shutdown()

        received = [bytes(log.message) for log in handler.logs]
        assert received == messages

    def test_protocol_empty_message(self, tmp_path):
        """Given an empty byte string, the master receives a log with an empty message."""
        path = str(tmp_path / "test_protocol_empty.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="EMPTY")
            worker.info(msg_bytes=b"")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert bytes(handler.logs[0].message) == b""

    def test_protocol_large_message(self, tmp_path):
        """Given a 1 MB payload, the master receives it without truncation or corruption."""
        path = str(tmp_path / "test_protocol_large.shm")
        config = LoggerConfig(path=path, max_batch_bytes=2 * 1024 * 1024)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        large_msg = b"X" * (1024 * 1024)
        try:
            worker = WorkerLogger(config=config, name="LARGE")
            worker.info(msg_bytes=large_msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert bytes(handler.logs[0].message) == large_msg

    def test_protocol_unicode_name(self, tmp_path):
        """Given a unicode worker name, it is UTF-8 encoded and decoded correctly."""
        path = str(tmp_path / "test_protocol_unicode.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        name = "\u6d4b\u8bd5\u5de5\u4eba"  # "Test worker" in Chinese
        try:
            worker = WorkerLogger(config=config, name=name)
            worker.info(msg_bytes=b"test")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert handler.logs[0].name == name.encode("utf-8")
        assert bytes(handler.logs[0].message) == b"test"

    def test_non_utf8_record_does_not_drop_valid_records_in_batch(self, tmp_path):
        """A single invalid UTF-8 log record in a batch is replaced without dropping peers."""
        log_file = tmp_path / "utf8_batch.txt"
        path = str(tmp_path / "utf8_batch.shm")
        config = LoggerConfig(path=path, str_format="%(name)s:%(message)s")
        file_handler = FileLogHandler(str(log_file), create=True)
        master = MasterLogger(config=config, log_handlers=[file_handler])
        worker = None
        try:
            worker = WorkerLogger(config=config, name="W")
            worker.info(b"first-valid")
            worker.info(b"bad-\xff\xfe-bytes")
            worker.info(b"last-valid")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert lines == ["W:first-valid", "W:bad-\ufffd\ufffd-bytes", "W:last-valid"]


class TestProtocolDecodeErrors:
    """Layer 1 — ``MasterLogger._decode_worker_message`` malformed-input tests.

    Exercises the ``BinaryReader`` underrun checks (``read_u8``, ``read_u64``,
    ``read_u32``) and the master's own boundary validation indirectly.
    """

    @pytest.fixture
    def master(self, tmp_path):
        """Yield a running MasterLogger with no handlers.

        Yields:
            MasterLogger: Configured master instance.
        """
        config = LoggerConfig(path=str(tmp_path / "test_decode_errors.shm"))
        master = MasterLogger(config=config, log_handlers=[])
        try:
            yield master
        finally:
            master.shutdown()

    def test_empty_bytes(self, master):
        """Given empty bytes, ``_decode_worker_message`` raises on missing u8."""
        with pytest.raises(ValueError, match="Buffer underrun reading u8"):
            master._decode_worker_message(b"")

    def test_truncated_timestamp(self, master):
        """Given 1 byte, ``_decode_worker_message`` raises on missing u64."""
        with pytest.raises(ValueError, match="Buffer underrun reading u64"):
            master._decode_worker_message(b"\x00")

    def test_truncated_data_len(self, master):
        """Given 9 bytes, ``_decode_worker_message`` raises on missing u32."""
        with pytest.raises(ValueError, match="Buffer underrun reading u32"):
            master._decode_worker_message(b"\x00" * 9)

    def test_zero_data_len(self, master):
        """Given a valid header with data_len=0, decoding fails at worker name length."""
        msg = struct.pack("<BQI", 0, 0, 0)  # 13 bytes
        with pytest.raises(
            ValueError, match="Buffer underrun reading worker name length"
        ):
            master._decode_worker_message(msg)

    def test_data_len_overflow(self, master):
        """Given a data_len larger than the remaining buffer, decoding raises."""
        msg = struct.pack("<BQI", 0, 0, 0xFFFFFFFF)
        with pytest.raises(
            ValueError, match="Message data_len exceeds available buffer"
        ):
            master._decode_worker_message(msg)

    def test_truncated_worker_name(self, master):
        """Given a name_len larger than available data, decoding raises."""
        msg = struct.pack("<BQI", 0, 0, 4) + struct.pack("<I", 10) + b"\x00" * 3
        with pytest.raises(ValueError, match="Buffer underrun reading worker name"):
            master._decode_worker_message(msg)

    def test_truncated_log_count(self, master):
        """Given data_len=4 (only name_len), decoding fails at log count."""
        msg = struct.pack("<BQI", 0, 0, 4) + struct.pack("<I", 0)
        with pytest.raises(ValueError, match="Buffer underrun reading log count"):
            master._decode_worker_message(msg)

    def test_impossibly_large_num_logs(self, master):
        """Given num_logs larger than the payload allows, decoding raises."""
        # Header (13) + name_len(4)=0 + num_logs(4)=1 → total 21, data_len=8
        msg = struct.pack("<BQI", 0, 0, 8) + struct.pack("<II", 0, 1)
        with pytest.raises(ValueError, match="num_logs impossibly large for payload"):
            master._decode_worker_message(msg)

    def test_truncated_log_message(self, master):
        """Given a log with a message_len exceeding remaining bytes, decoding raises."""
        # Header (13) + name_len(4)=0 + num_logs(4)=1 + ts(8) + level(1) + msg_len(4)=10 + 5 bytes of msg
        log_data = (
            struct.pack("<II", 0, 1)
            + struct.pack("<QB", 123, 2)
            + struct.pack("<I", 10)
            + b"\x00" * 5
        )
        data_len = len(log_data)
        msg = struct.pack("<BQI", 0, 0, data_len) + log_data
        with pytest.raises(ValueError, match="Buffer underrun reading log message"):
            master._decode_worker_message(msg)

    def test_systematic_byte_offset_truncation_and_length_fuzzing(self, master):
        """Every byte truncation and u32 overflow mutation of a multi-record frame raises ValueError."""
        worker_name = "worker-\u2603".encode("utf-8")
        body = (
            struct.pack("<I", len(worker_name))
            + worker_name
            + struct.pack("<I", 2)
            + struct.pack("<QBI", 100, 2, 0)
            + struct.pack("<QBI", 200, 4, 5)
            + b"hello"
        )
        frame = struct.pack("<BQI", 0, 999, len(body)) + body

        # Valid full frame decodes cleanly
        decoded = master._decode_worker_message(frame)
        assert len(decoded) == 2
        assert bytes(decoded[0].message) == b""
        assert bytes(decoded[1].message) == b"hello"

        # Every prefix 0..len(frame)-1 must raise ValueError
        for cutoff in range(len(frame)):
            with pytest.raises(ValueError):
                master._decode_worker_message(frame[:cutoff])

        # Trailing bytes must raise ValueError
        with pytest.raises(ValueError):
            master._decode_worker_message(frame + b"\x00")

        # Overflow u32 values at data_len (offset 9), worker_name_len (offset 13),
        # num_logs (offset 17+len(worker_name)), and second message_len
        name_len_off = 13
        num_logs_off = 17 + len(worker_name)
        msg2_len_off = num_logs_off + 4 + 13 + 9
        for offset in (9, name_len_off, num_logs_off, msg2_len_off):
            for bad_u32 in (0xFFFFFFFF, 0x80000000, 0x7FFFFFFF):
                mutated = (
                    frame[:offset] + struct.pack("<I", bad_u32) + frame[offset + 4 :]
                )
                with pytest.raises(ValueError):
                    master._decode_worker_message(mutated)


class TestProtocolBufferBoundaries:
    """Layer 2 — Buffer growth and boundary tests via worker/master integration."""

    def test_very_large_batch(self, tmp_path):
        """Given 1000 small messages, all are delivered without buffer overflow."""
        path = str(tmp_path / "test_protocol_batch.shm")
        config = LoggerConfig(path=path, max_batch_messages=1000)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        messages = [f"msg_{i}".encode() for i in range(1000)]
        try:
            worker = WorkerLogger(config=config, name="BATCH")
            for msg in messages:
                worker.info(msg_bytes=msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        received_messages = [bytes(log.message) for log in handler.logs]
        assert received_messages == messages

    def test_exact_batch_boundary(self, tmp_path):
        """Given messages that exactly hit the batch limit, flushing works correctly."""
        path = str(tmp_path / "test_protocol_exact.shm")
        config = LoggerConfig(path=path, max_batch_messages=5)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        messages = [f"m{i}".encode() for i in range(15)]
        try:
            worker = WorkerLogger(config=config, name="EXACT")
            for msg in messages:
                worker.info(msg_bytes=msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        received_messages = [bytes(log.message) for log in handler.logs]
        assert received_messages == messages

    def test_5_mb_message(self, tmp_path):
        """Given a 5 MB payload, the master receives it without truncation."""
        path = str(tmp_path / "test_protocol_5mb.shm")
        config = LoggerConfig(path=path, max_batch_bytes=6 * 1024 * 1024)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        huge_msg = b"Z" * (5 * 1024 * 1024)
        try:
            worker = WorkerLogger(config=config, name="HUGE")
            worker.info(msg_bytes=huge_msg)
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert bytes(handler.logs[0].message) == huge_msg

    def test_long_worker_name(self, tmp_path):
        """Given a very long worker name, encoding and decoding succeed."""
        path = str(tmp_path / "test_protocol_long_name.shm")
        config = LoggerConfig(path=path)
        handler = CaptureHandler()
        master = MasterLogger(config=config, log_handlers=[handler])
        worker = None
        name = "A" * 4096
        try:
            worker = WorkerLogger(config=config, name=name)
            worker.info(msg_bytes=b"test")
        finally:
            if worker is not None:
                worker.shutdown()
            master.shutdown()

        assert len(handler.logs) == 1
        assert handler.logs[0].name == name.encode("utf-8")
        assert bytes(handler.logs[0].message) == b"test"


def _single_log_frame(level: int = 2, msg_type: int = 0) -> bytes:
    body = struct.pack("<I", 1) + b"w" + struct.pack("<I", 1)
    body += struct.pack("<QBI", 123, level, 5) + b"hello"
    return struct.pack("<BQI", msg_type, 0, len(body)) + body


@pytest.mark.parametrize("level", [5, 255])
def test_unknown_wire_level_is_rejected(tmp_path, level):
    master = MasterLogger(LoggerConfig(path=str(tmp_path / "levels.shm")))
    try:
        with pytest.raises(ValueError, match="Unknown log level"):
            master._decode_worker_message(_single_log_frame(level=level))
    finally:
        master.shutdown()


@pytest.mark.parametrize(
    "mutation",
    ["type", "name_overflow", "message_overflow", "outer_trailing", "inner_trailing"],
)
def test_invalid_worker_frame_is_rejected(tmp_path, mutation):
    frame = _single_log_frame()
    if mutation == "type":
        frame = _single_log_frame(msg_type=1)
    elif mutation == "name_overflow":
        frame = frame[:13] + struct.pack("<I", 0xFFFFFFFF) + frame[17:]
    elif mutation == "message_overflow":
        frame = frame[:31] + struct.pack("<I", 0xFFFFFFFF) + frame[35:]
    elif mutation == "outer_trailing":
        frame += b"x"
    else:
        frame = struct.pack("<BQI", 0, 0, len(frame) - 12) + frame[13:] + b"x"
    master = MasterLogger(LoggerConfig(path=str(tmp_path / "invalid.shm")))
    try:
        with pytest.raises(ValueError):
            master._decode_worker_message(frame)
    finally:
        master.shutdown()


def test_decoded_message_retains_a_readonly_view_of_its_frame(tmp_path):
    master = MasterLogger(LoggerConfig(path=str(tmp_path / "views.shm")))
    try:
        frame = _single_log_frame()
        message = master._decode_worker_message(frame)[0].message
        assert isinstance(message, memoryview)
        assert message.readonly
        assert message.obj is frame
        del frame
        assert bytes(message) == b"hello"
    finally:
        master.shutdown()


def test_malformed_frame_does_not_discard_following_valid_frames(
    tmp_path, monkeypatch, capsys
):
    import threading
    import mm_toolbox.logging.advanced.master as master_module

    delivered = threading.Event()

    class Consumer:
        dropped_count = 0
        sent = False

        def consume_all(self):
            if not self.sent:
                self.sent = True
                return [_single_log_frame(level=255), _single_log_frame()]
            return []

        def close(self):
            pass

    class Capture(BaseLogHandler):
        def __init__(self):
            super().__init__()
            self.logs: list[PyLog] = []

        def push(self, logs: list[PyLog]) -> None:
            self.logs.extend(logs)
            delivered.set()

    monkeypatch.setattr(master_module, "ShmMpscConsumer", lambda **kwargs: Consumer())
    handler = Capture()
    master = MasterLogger(LoggerConfig(path=str(tmp_path / "isolation.shm")), [handler])
    try:
        assert delivered.wait(1)
        assert [bytes(log.message) for log in handler.logs] == [b"hello"]
    finally:
        master.shutdown()
    assert "rejected worker message: Unknown log level: 255" in capsys.readouterr().err
