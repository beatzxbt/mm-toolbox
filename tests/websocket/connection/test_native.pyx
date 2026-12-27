"""Native Cython tests for WsConnection internals.

Tests cdef fields and hot-path behavior that are inaccessible from pure Python:
- Ping/pong tracker state
- Fragment buffer management  
- Transport reference lifecycle
- Should-stop guards
"""
from __future__ import annotations

from libc.stdint cimport int64_t as i64
from picows import WSProtocolError
from picows.picows cimport WSCloseCode, WSMsgType, _make_test_ws_frame

from mm_toolbox.ringbuffer.bytes cimport BytesRingBuffer
from mm_toolbox.websocket.connection cimport (
    ConnectionState,
    WsConnection,
    _ReceiveBuffer,
)

# Python-level import for the config class (msgspec.Struct, not cdef)
from mm_toolbox.websocket.connection import WsConnectionConfig


# =============================================================================
# Test Helpers
# =============================================================================

cdef WsConnection _make_conn(int max_frame_size=1024, double ping_interval_s=0.1):
    """Create a WsConnection with test config for direct state inspection.

    Args:
        max_frame_size: Maximum WebSocket frame size.
        ping_interval_s: Latency ping interval in seconds.

    Returns:
        WsConnection with configured ringbuffer and test config.
    """
    ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
    config = WsConnectionConfig.default(
        wss_url="wss://test.example.com",
        max_frame_size=max_frame_size,
        latency_ping_interval_ms=<int>(ping_interval_s * 1000.0),
    )
    return WsConnection(ringbuffer, config)


cdef WsConnection _make_conn_fast():
    """Create a WsConnection with small ping interval for timeout tests.

    Returns:
        WsConnection with 50ms ping interval.
    """
    return _make_conn(1024, 0.05)


def _mock_latency(WsConnection conn, double latency_ms):
    """Set latency for testing eviction logic.

    Args:
        conn: WsConnection to modify.
        latency_ms: Latency value to set.
    """
    conn._latency_ms = latency_ms
    conn._latency_ema.update(latency_ms)


# =============================================================================
# Ping/Pong Tracker Tests
# =============================================================================

def test_ping_tracker_starts_at_zero():
    """Verify tracker fields are initialized to 0.0 (no ping in flight)."""
    cdef WsConnection conn = _make_conn()
    assert conn._tracker_ping_sent_time_ms == 0.0
    assert conn._tracker_pong_recv_time_ms == 0.0


def expire_ping(WsConnection conn):
    """Arm an expired outstanding ping without sending a real one."""
    from mm_toolbox.time import time_monotonic_ms
    conn._tracker_ping_sent_time_ms = time_monotonic_ms() - 10000.0
    if conn._receive_buffer is not None:
        conn._probe_paused_time_ns = conn._receive_buffer._pause_time_ns()
        conn._probe_pause_generation = conn._receive_buffer._pause_generation


def pause_client_reads(WsConnection conn):
    conn._receive_buffer._prepare(2 * conn._receive_buffer._max_capacity)


def resume_client_reads(WsConnection conn):
    conn._receive_buffer._maybe_resume()


def ping_sent_time(WsConnection conn):
    return conn._tracker_ping_sent_time_ms


def deliver_pong(WsConnection conn, payload=b""):
    conn.on_ws_frame(conn._transport, _make_test_ws_frame(WSMsgType.PONG, payload, True, False))


def arm_probe(WsConnection conn, bytes payload, double age_ms=10000):
    from mm_toolbox.time import time_monotonic_ms
    conn._probe_payload = payload
    conn._tracker_ping_sent_time_ms = time_monotonic_ms() - age_ms
    if conn._receive_buffer is not None:
        conn._probe_paused_time_ns = conn._receive_buffer._pause_time_ns()
        conn._probe_pause_generation = conn._receive_buffer._pause_generation


def replace_probe_payload(WsConnection conn, bytes payload):
    conn._probe_payload = payload


def pending_probe_payload(WsConnection conn):
    return conn._probe_payload


def read_socket(WsConnection conn):
    return conn._read_transport.get_extra_info("socket")


def simulate_completed_read_pause(WsConnection conn, double paused_ms):
    pause_client_reads(conn)
    conn._receive_buffer._pause_started_time_ns -= <i64>(paused_ms * 1000000)
    resume_client_reads(conn)


def test_pong_must_match_outstanding_probe():
    cdef WsConnection conn = _make_conn()
    conn._conn_state = ConnectionState.CONNECTED
    arm_probe(conn, b"new probe", 10)
    deliver_pong(conn, b"old probe")
    assert conn._tracker_ping_sent_time_ms > 0
    assert conn._heartbeat_pongs_received == 1
    assert conn._heartbeat_pongs_matched == 0
    deliver_pong(conn, b"new probe")
    assert conn._tracker_ping_sent_time_ms == 0
    assert conn._heartbeat_pongs_received == 2
    assert conn._heartbeat_pongs_matched == 1
    conn.close()


def test_pause_affected_matching_pongs_refresh_latency():
    cdef _ReceiveBuffer ring = _ReceiveBuffer(8)
    ring.configure(4096)
    cdef WsConnection conn = WsConnection(ring, WsConnectionConfig.default("ws://localhost"))
    conn._conn_state = ConnectionState.CONNECTED
    for index in range(5):
        arm_probe(conn, str(index).encode(), 10)
        conn._latency_ms = -1
        conn._buffer_message(b"market data")
        ring._prepare(16)
        assert ring.is_reading_paused()
        ring._maybe_resume()
        deliver_pong(conn, str(index).encode())
        assert conn.get_latency_ms() >= 0
        assert conn._heartbeat_pongs_matched == index + 1
        assert conn._heartbeat_pause_affected_samples == index + 1
        ring.consume()
    conn.close()


def unfinished_size(WsConnection conn):
    return conn._unfin_msg_size


def in_fragment(WsConnection conn):
    return bool(conn._in_fragment)


def seed_unfin_fragment(WsConnection conn, bytes data):
    conn._unfin_msg_buffer = bytearray(data)
    conn._unfin_msg_size = len(data)
    conn._in_fragment = True


def has_transport(WsConnection conn):
    return conn._transport is not None


def test_receive_tail_reserve_and_retired_transport_cleanup():
    class ReadTransport:
        def __init__(self):
            self.paused = self.resumed = 0
        def pause_reading(self):
            self.paused += 1
        def resume_reading(self):
            self.resumed += 1

    cdef _ReceiveBuffer ring = _ReceiveBuffer(8)
    ring.configure(8192)
    first, second = ReadTransport(), ReadTransport()
    ring._register(first)
    ring._register(second)
    ring.insert(b"one")
    assert not ring.is_reading_paused()
    # Only one queued message, but six possible already-read frames remain.
    ring._prepare(12)
    assert ring.is_reading_paused()
    assert first.paused == second.paused == 1
    ring._unregister(first)
    assert ring.consume() == b"one"
    assert first.resumed == 0
    assert second.resumed == 1
    ring._unregister(second)
    assert ring._read_transports == []


def test_receive_byte_limit_multiple_evictions_and_reference_release():
    cdef _ReceiveBuffer ring = _ReceiveBuffer(8)
    ring.configure(10)
    config = WsConnectionConfig.default("ws://localhost", max_frame_size=10, receive_buffer_max_bytes=10)
    cdef WsConnection conn = WsConnection(ring, config)
    for _ in range(3):
        conn._buffer_message(b"abc")
    conn._buffer_message(b"12345678")
    assert ring.get_dropped_messages() == conn.get_dropped_messages() == 3
    assert ring.get_buffered_bytes() == 8
    assert ring.consume() == b"12345678"
    assert ring.get_buffered_bytes() == 0
    assert all(item == b"" for item in ring._buffer)
    assert ring.get_dropped_messages() == 3


def test_close_unregisters_receive_transport():
    cdef _ReceiveBuffer ring = _ReceiveBuffer(8)
    ring.configure(8192)
    cdef WsConnection conn = WsConnection(ring, WsConnectionConfig.default("ws://localhost"))
    transport = object()
    conn._read_transport = transport
    ring._register(transport)
    conn.close()
    assert ring._read_transports == []


def test_receive_overflow_count():
    """An overwritten payload increments the public loss diagnostic."""
    cdef WsConnection conn = _make_conn()
    for i in range(20):
        conn._buffer_message(str(i).encode())
    assert conn.get_dropped_messages() == 4
    assert conn.get_seq_id() == 20
    assert len(conn.get_ringbuffer()) == 16
    assert conn.get_ringbuffer().consume() == b"4"


def test_spurious_pong_ignored():
    """Verify PONG without matching ping does not update latency."""
    cdef WsConnection conn = _make_conn()
    cdef double original_latency = conn._latency_ms
    conn._conn_state = ConnectionState.CONNECTED

    assert conn._tracker_ping_sent_time_ms == 0.0
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.PONG, b"spurious", True, False)
    )

    assert conn._latency_ms == original_latency
    assert conn._heartbeat_pongs_received == 1
    assert conn._heartbeat_pongs_matched == 0
    assert conn._tracker_ping_sent_time_ms == 0.0
    conn.close()


# =============================================================================
# Fragment Buffer Tests
# =============================================================================

def test_unfin_buffer_cleared_on_close():
    """Verify _unfin_msg_buffer, _unfin_msg_size, and _in_fragment reset on close()."""
    cdef WsConnection conn = _make_conn()
    conn._unfin_msg_buffer = bytearray(b"partial")
    conn._unfin_msg_size = 7
    conn._in_fragment = True

    conn.close()

    assert conn._unfin_msg_buffer == bytearray()
    assert conn._unfin_msg_size == 0
    assert conn._in_fragment is False


def test_unfin_buffer_cleared_on_disconnect():
    """Verify _unfin_msg_buffer, _unfin_msg_size, and _in_fragment reset on disconnect."""
    cdef WsConnection conn = _make_conn()
    conn._conn_state = ConnectionState.CONNECTED
    conn._unfin_msg_buffer = bytearray(b"partial")
    conn._unfin_msg_size = 7
    conn._in_fragment = True

    conn.on_ws_disconnected(None)

    assert conn._unfin_msg_buffer == bytearray()
    assert conn._unfin_msg_size == 0
    assert conn._in_fragment is False
    assert conn._conn_state == ConnectionState.DISCONNECTED


# =============================================================================
# Transport Reference Tests
# =============================================================================

def test_transport_starts_none():
    """Verify _transport starts as None."""
    cdef WsConnection conn = _make_conn()
    assert conn._transport is None


def test_disconnect_sets_transport_none():
    """Verify on_ws_disconnected sets _transport to None."""
    cdef WsConnection conn = _make_conn()
    conn._conn_state = ConnectionState.CONNECTED

    conn.on_ws_disconnected(None)

    assert conn._transport is None
    assert conn._loop is None
    assert conn._conn_state == ConnectionState.DISCONNECTED


# =============================================================================
# Should-Stop Guard Tests
# =============================================================================

def test_should_stop_blocks_frame_processing():
    """Verify _should_stop=True or non-CONNECTED state blocks on_ws_frame processing."""
    cdef WsConnection conn = _make_conn()
    cdef BytesRingBuffer rb = conn._ringbuffer

    # Case 1: _should_stop=True even while state is CONNECTED
    conn._conn_state = ConnectionState.CONNECTED
    conn._should_stop = True
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.TEXT, b"blocked-stop", True, False)
    )
    assert rb.is_empty()
    assert conn.get_seq_id() == 0

    # Case 2: state is DISCONNECTED while _should_stop=False
    conn._should_stop = False
    conn._conn_state = ConnectionState.DISCONNECTED
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.TEXT, b"blocked-state", True, False)
    )
    assert rb.is_empty()
    assert conn.get_seq_id() == 0

    # Contrast: CONNECTED with _should_stop=False delivers frames
    conn._conn_state = ConnectionState.CONNECTED
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.TEXT, b"allowed", True, False)
    )
    assert rb.consume() == b"allowed"
    assert conn.get_seq_id() == 1
    conn.close()


# =============================================================================
# RFC 6455 Fragmentation & Overflow Tests (C2)
# =============================================================================

def test_fragment_3_part_overflow_raises_message_too_big_and_blocks_trailing():
    """A 3-fragment message overflowing max_frame_size raises MESSAGE_TOO_BIG and never delivers trailing fragments."""
    cdef WsConnection conn = _make_conn(max_frame_size=10)
    cdef BytesRingBuffer rb = conn._ringbuffer
    conn._conn_state = ConnectionState.CONNECTED

    conn.on_ws_frame(None, _make_test_ws_frame(WSMsgType.TEXT, b"123456", False, False))
    assert conn._in_fragment is True
    assert conn._unfin_msg_size == 6
    assert rb.is_empty()

    try:
        conn.on_ws_frame(
            None, _make_test_ws_frame(WSMsgType.CONTINUATION, b"789012", False, False)
        )
        raise AssertionError("Expected WSProtocolError(MESSAGE_TOO_BIG)")
    except WSProtocolError as exc:
        assert exc.code == WSCloseCode.MESSAGE_TOO_BIG

    assert conn._in_fragment is False
    assert conn._unfin_msg_size == 0
    assert conn._unfin_msg_buffer == bytearray()
    assert conn._should_stop is True

    # Trailing continuation fragment in the same read batch must never be delivered.
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.CONTINUATION, b"tail", True, False)
    )
    assert rb.is_empty()
    conn.close()


def test_stray_continuation_raises_protocol_error():
    """A CONTINUATION frame without an active fragmented message raises PROTOCOL_ERROR."""
    cdef WsConnection conn
    for fin in (True, False):
        conn = _make_conn(max_frame_size=64)
        conn._conn_state = ConnectionState.CONNECTED
        try:
            conn.on_ws_frame(
                None, _make_test_ws_frame(WSMsgType.CONTINUATION, b"stray", fin, False)
            )
            raise AssertionError("Expected WSProtocolError(PROTOCOL_ERROR)")
        except WSProtocolError as exc:
            assert exc.code == WSCloseCode.PROTOCOL_ERROR
        assert conn._ringbuffer.is_empty()
        assert conn._in_fragment is False
        conn.close()


def test_interleaved_data_frame_during_fragment_raises_protocol_error():
    """Receiving TEXT or BINARY while a fragmented message is active raises PROTOCOL_ERROR."""
    cdef WsConnection conn
    for bad_type in (WSMsgType.TEXT, WSMsgType.BINARY):
        conn = _make_conn(max_frame_size=64)
        conn._conn_state = ConnectionState.CONNECTED
        conn.on_ws_frame(
            None, _make_test_ws_frame(WSMsgType.TEXT, b"part1", False, False)
        )
        assert conn._in_fragment is True
        try:
            conn.on_ws_frame(
                None, _make_test_ws_frame(bad_type, b"interleaved", True, False)
            )
            raise AssertionError("Expected WSProtocolError(PROTOCOL_ERROR)")
        except WSProtocolError as exc:
            assert exc.code == WSCloseCode.PROTOCOL_ERROR
        assert conn._ringbuffer.is_empty()
        assert conn._in_fragment is False
        assert conn._unfin_msg_size == 0
        assert conn._unfin_msg_buffer == bytearray()
        conn.close()


def test_control_frame_interleaved_in_fragment_preserves_state():
    """PING/PONG frames interleaved inside a fragmented message do not break reassembly."""
    cdef WsConnection conn = _make_conn(max_frame_size=64)
    conn._conn_state = ConnectionState.CONNECTED

    conn.on_ws_frame(None, _make_test_ws_frame(WSMsgType.TEXT, b"hello ", False, False))
    assert conn._in_fragment is True

    # Interleaved control frames (PING/PONG) must preserve _in_fragment & buffer
    conn.on_ws_frame(None, _make_test_ws_frame(WSMsgType.PONG, b"pong", True, False))
    conn.on_ws_frame(None, _make_test_ws_frame(WSMsgType.PING, b"ping", True, False))
    assert conn._in_fragment is True
    assert conn._unfin_msg_size == 6

    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.CONTINUATION, b"world", True, False)
    )
    assert conn._in_fragment is False
    assert conn._unfin_msg_size == 0
    assert conn._ringbuffer.consume() == b"hello world"
    conn.close()


def test_empty_first_fragment_reassembles_cleanly():
    """An empty first fragment (fin=0) followed by CONTINUATION (fin=1) delivers properly."""
    cdef WsConnection conn = _make_conn(max_frame_size=64)
    conn._conn_state = ConnectionState.CONNECTED

    conn.on_ws_frame(None, _make_test_ws_frame(WSMsgType.TEXT, b"", False, False))
    assert conn._in_fragment is True
    conn.on_ws_frame(
        None, _make_test_ws_frame(WSMsgType.CONTINUATION, b"body", True, False)
    )
    assert conn._in_fragment is False
    assert conn._ringbuffer.consume() == b"body"
    conn.close()


# =============================================================================
# ReceiveBuffer Failing Transport Isolation (H4) & 64-bit seq_id (M1)
# =============================================================================

def test_receive_buffer_transport_exception_isolation():
    """A failing transport must not block sibling transports from pausing or resuming."""
    class GoodTransport:
        def __init__(self):
            self.paused = 0
            self.resumed = 0

        def pause_reading(self):
            self.paused += 1

        def resume_reading(self):
            self.resumed += 1

    class BrokenTransport:
        def __init__(self):
            self.pause_attempts = 0
            self.resume_attempts = 0

        def pause_reading(self):
            self.pause_attempts += 1
            raise RuntimeError("transport closed")

        def resume_reading(self):
            self.resume_attempts += 1
            raise RuntimeError("transport closed")

    cdef _ReceiveBuffer ring = _ReceiveBuffer(8)
    ring.configure(8192)
    first = GoodTransport()
    broken = BrokenTransport()
    second = GoodTransport()
    ring._register(first)
    ring._register(broken)
    ring._register(second)

    ring.insert(b"one")
    ring._prepare(12)
    assert ring.is_reading_paused()
    assert first.paused == 1
    assert broken.pause_attempts == 1
    assert second.paused == 1

    # Registering another broken transport while paused must not raise
    late_broken = BrokenTransport()
    ring._register(late_broken)
    assert late_broken.pause_attempts == 1

    # Consuming below low watermark must resume siblings despite broken transports
    assert ring.consume() == b"one"
    assert not ring.is_reading_paused()
    assert first.resumed == 1
    assert broken.resume_attempts == 1
    assert second.resumed == 1


def test_seq_id_64bit_no_truncation():
    """get_seq_id() returns full 64-bit signed int without 32-bit overflow."""
    cdef WsConnection conn = _make_conn()
    conn._seq_id = 0x7FFFFFFF  # 2_147_483_647 (INT32_MAX)
    conn._buffer_message(b"tick")
    assert conn.get_seq_id() == 0x80000000

    conn._seq_id = (1 << 40) + 99
    assert conn.get_seq_id() == (1 << 40) + 99
    conn.close()


def test_should_stop_initially_false():
    """Verify _should_stop starts as False."""
    cdef WsConnection conn = _make_conn()
    assert conn._should_stop is False


# =============================================================================
# Flattened State Tests
# =============================================================================

def test_flattened_state_initialized():
    """Verify cdef state fields are initialized correctly."""
    cdef WsConnection conn = _make_conn(2048, 0.2)
    
    assert conn._conn_state == ConnectionState.DISCONNECTED
    assert conn._seq_id == 0
    assert conn._latency_ms == 1000.0
    assert conn._max_frame_size == 2048
    assert conn._latency_ping_interval_s == 0.2
    assert conn._on_connect == []


def test_get_state_returns_enum():
    """Verify get_state() returns the ConnectionState enum directly."""
    cdef WsConnection conn = _make_conn()
    conn._conn_state = ConnectionState.CONNECTED
    
    state = conn.get_state()
    assert state == ConnectionState.CONNECTED


# =============================================================================
# Config Cache Tests
# =============================================================================

def test_config_cache_reflects_updates():
    """Verify set_on_connect updates both _config and cached _on_connect."""
    cdef WsConnection conn = _make_conn()
    new_on_connect = [b'{"sub":"BTC"}']
    
    conn.set_on_connect(new_on_connect)
    
    assert conn._on_connect is new_on_connect
    assert conn._config.on_connect is new_on_connect
