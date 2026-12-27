"""Wrapper to expose native Cython WsConnection tests to pytest.

Layer-1 tests executed against the compiled Cython extension. These cover
internal state that is inaccessible from Python (cdef fields) including:
- Ping/pong tracker lifecycle and spurious-pong handling.
- RFC 6455 fragmentation state machine, 3-fragment overflow, and control interleaving.
- Unfinished-fragment buffer clearing on close, disconnect, and connect.
- ReceiveBuffer backpressure and failing-transport isolation.
- 64-bit seq_id non-truncation.
- Transport reference management and should_stop guards.
- Late handshake completion abortion after cancellation (C1).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import importlib
import os
import sys
from types import SimpleNamespace
from typing import Any, cast

import pytest

import mm_toolbox.websocket.connection as connection_module
from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket import WsSingle
from mm_toolbox.websocket.connection import (
    ConnectionState,
    WsConnection,
    WsConnectionConfig,
    _ReceiveBuffer,
)

# Go up to tests/ directory to find the compiled .so files
test_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if test_dir not in sys.path:
    sys.path.insert(0, test_dir)

try:
    _native: Any = importlib.import_module("cython_test_websocket_connection")
except ImportError as e:
    pytest.skip(
        f"Native Cython test module not built: {e}. Run `make build-test`",
        allow_module_level=True,
    )

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# --------------------------------------------------------------------------- #
# Ping/Pong tracker tests
# --------------------------------------------------------------------------- #


def test_ping_tracker_starts_at_zero():
    """Given a fresh connection, Then the ping tracker is initialised to zero."""
    _native.test_ping_tracker_starts_at_zero()


def test_receive_overflow_count():
    """Receive loss is counted exactly and the oldest payload is overwritten."""
    _native.test_receive_overflow_count()


def test_pong_must_match_outstanding_probe():
    _native.test_pong_must_match_outstanding_probe()


def test_pause_affected_matching_pongs_refresh_latency():
    _native.test_pause_affected_matching_pongs_refresh_latency()


def test_receive_tail_reserve_and_retired_transport_cleanup():
    _native.test_receive_tail_reserve_and_retired_transport_cleanup()


def test_receive_byte_limit_multiple_evictions_and_reference_release():
    _native.test_receive_byte_limit_multiple_evictions_and_reference_release()


def test_close_unregisters_receive_transport():
    _native.test_close_unregisters_receive_transport()


def test_receive_buffer_transport_exception_isolation():
    """H4: One failing transport cannot block sibling transports from pausing/resuming."""
    _native.test_receive_buffer_transport_exception_isolation()


def test_seq_id_64bit_no_truncation():
    """M1: get_seq_id() returns full 64-bit signed integers without 32-bit truncation."""
    _native.test_seq_id_64bit_no_truncation()


@pytest.mark.asyncio
async def test_paused_receive_does_not_expire_unread_pong(
    basic_server, connection_config_factory, monkeypatch
):
    async with basic_server:
        async with WsSingle(connection_config_factory(basic_server)) as client:
            conn = client._ws_conn
            assert conn is not None
            _native.pause_client_reads(conn)
            _native.expire_ping(conn)
            calls = 0

            async def one_tick(interval):
                nonlocal calls
                calls += 1
                if calls > 1:
                    raise asyncio.CancelledError

            with monkeypatch.context() as patched:
                patched.setattr(
                    connection_module,
                    "asyncio",
                    SimpleNamespace(
                        sleep=one_tick, CancelledError=asyncio.CancelledError
                    ),
                )
                await conn._latency_loop()
            assert conn.is_connected()
            assert _native.ping_sent_time(conn) > 0.0
            assert conn._heartbeat_snapshot()["pings_sent"] == 0
            _native.resume_client_reads(conn)


@pytest.mark.asyncio
async def test_partial_fragment_does_not_pause_before_message_can_wake_reader():
    import websockets

    release = asyncio.Event()

    async def source(socket):
        async def parts():
            yield b"x" * 3500
            await release.wait()
            yield b"y" * 400

        await socket.send(parts())
        await socket.wait_closed()

    async with websockets.serve(source, "127.0.0.1", 0, compression=None) as server:
        uri = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        config = WsConnectionConfig.default(
            uri, max_frame_size=4096, receive_buffer_max_bytes=4096
        )
        async with WsSingle(config) as client:
            conn = client._ws_conn
            assert conn is not None
            async with asyncio.timeout(2):
                while _native.unfinished_size(conn) != 3500:
                    await asyncio.sleep(0)
            assert not client._ringbuffer.is_reading_paused()
            release.set()
            assert await asyncio.wait_for(anext(client), 2) == b"x" * 3500 + b"y" * 400
            assert client.get_dropped_messages() == 0


@pytest.mark.asyncio
async def test_missing_pong_disconnects(basic_server, connection_factory):
    """An expired PONG closes the real transport through the latency loop."""
    async with basic_server:
        conn = await connection_factory(basic_server)
        try:
            _native.expire_ping(conn)
            async with asyncio.timeout(2):
                while conn.is_connected():
                    await asyncio.sleep(0.01)
            assert conn.get_state() == ConnectionState.DISCONNECTED
        finally:
            conn.close()


def test_spurious_pong_ignored():
    """Given a PONG without a preceding PING, on_ws_frame ignores it and leaves latency unchanged."""
    _native.test_spurious_pong_ignored()


# --------------------------------------------------------------------------- #
# Fragment buffer & RFC 6455 fragmentation tests
# --------------------------------------------------------------------------- #


def test_unfin_buffer_cleared_on_close():
    """Given an incomplete fragment buffer, When close() is called, Then the buffer is cleared."""
    _native.test_unfin_buffer_cleared_on_close()


def test_unfin_buffer_cleared_on_disconnect():
    """Given an incomplete fragment buffer, When disconnect occurs, Then the buffer is cleared."""
    _native.test_unfin_buffer_cleared_on_disconnect()


@pytest.mark.asyncio
async def test_unfin_buffer_cleared_on_connect(
    basic_server, connection_config_factory, monkeypatch
):
    """Given stale fragment state seeded before handshake completes, When on_ws_connected runs, Then buffer and _in_fragment clear."""
    async with basic_server:
        original_connect = getattr(connection_module, "ws_connect")

        async def seed_before_connect(**kwargs: Any):
            factory = kwargs["ws_listener_factory"]

            def wrapped_factory():
                listener = factory()
                _native.seed_unfin_fragment(listener, b"stale-fragment")
                assert _native.unfinished_size(listener) == len(b"stale-fragment")
                assert _native.in_fragment(listener) is True
                return listener

            kwargs["ws_listener_factory"] = wrapped_factory
            return await original_connect(**kwargs)

        monkeypatch.setattr(connection_module, "ws_connect", seed_before_connect)
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        conn = await WsConnection.new(
            ringbuffer, connection_config_factory(basic_server)
        )
        try:
            assert conn.is_connected()
            assert _native.unfinished_size(conn) == 0
            assert _native.in_fragment(conn) is False
        finally:
            conn.close()


def test_fragment_3_part_overflow_raises_message_too_big_and_blocks_trailing():
    """C2: 3-fragment overflow raises MESSAGE_TOO_BIG and blocks trailing continuation frames."""
    _native.test_fragment_3_part_overflow_raises_message_too_big_and_blocks_trailing()


def test_stray_continuation_raises_protocol_error():
    """C2: Stray CONTINUATION without an active fragment raises PROTOCOL_ERROR."""
    _native.test_stray_continuation_raises_protocol_error()


def test_interleaved_data_frame_during_fragment_raises_protocol_error():
    """C2: Interleaved TEXT or BINARY frame inside an active fragment raises PROTOCOL_ERROR."""
    _native.test_interleaved_data_frame_during_fragment_raises_protocol_error()


def test_control_frame_interleaved_in_fragment_preserves_state():
    """C2: Interleaved PING/PONG frames inside a fragment preserve reassembly."""
    _native.test_control_frame_interleaved_in_fragment_preserves_state()


def test_empty_first_fragment_reassembles_cleanly():
    """C2: Empty first fragment followed by CONTINUATION reassembles cleanly."""
    _native.test_empty_first_fragment_reassembles_cleanly()


# --------------------------------------------------------------------------- #
# Transport reference & guard tests
# --------------------------------------------------------------------------- #


def test_transport_starts_none():
    """Given a fresh connection, Then the transport reference is None."""
    _native.test_transport_starts_none()


def test_disconnect_sets_transport_none():
    """Given a connected transport, When disconnect occurs, Then the transport reference becomes None."""
    _native.test_disconnect_sets_transport_none()


def test_should_stop_blocks_frame_processing():
    """Given should_stop=True or DISCONNECTED state, When on_ws_frame runs, Then frames are ignored."""
    _native.test_should_stop_blocks_frame_processing()


def test_should_stop_initially_false():
    """Given a fresh connection, Then should_stop is False so frames are accepted."""
    _native.test_should_stop_initially_false()


# --------------------------------------------------------------------------- #
# Flattened state & config cache tests
# --------------------------------------------------------------------------- #


def test_flattened_state_initialized():
    """Given a fresh connection, Then the flattened state is initialised to DISCONNECTED."""
    _native.test_flattened_state_initialized()


def test_get_state_returns_enum():
    """Given any state, When get_state is called, Then a ConnectionState enum is returned."""
    _native.test_get_state_returns_enum()


def test_config_cache_reflects_updates():
    """Given a config update, When the cache is read, Then it reflects the new values."""
    _native.test_config_cache_reflects_updates()


# --------------------------------------------------------------------------- #
# Handshake cancellation & zombie-connection prevention (C1)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_connection_open_cancellation_closes_created_listener(monkeypatch):
    listeners = []
    entered = asyncio.Event()

    class Listener:
        def __init__(self, ringbuffer, config):
            self.closed = False
            listeners.append(self)

        def close(self):
            self.closed = True

    async def connect(**kwargs):
        kwargs["ws_listener_factory"]()
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr("mm_toolbox.websocket.connection.ws_connect", connect)
    new_func: Any = WsConnection.new.__func__
    task = asyncio.create_task(
        new_func(
            cast(Any, Listener),
            BytesRingBuffer(8),
            WsConnectionConfig.default("ws://localhost"),
        )
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert listeners and all(listener.closed for listener in listeners)


@pytest.mark.asyncio
async def test_connection_open_cancellation_closes_late_listener_factory(monkeypatch):
    """C1: If picows invokes listener_factory AFTER cancellation, the listener is already closed."""
    captured_factory: list[Any] = []
    entered = asyncio.Event()

    async def connect(**kwargs):
        captured_factory.append(kwargs["ws_listener_factory"])
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr("mm_toolbox.websocket.connection.ws_connect", connect)
    ringbuffer = _ReceiveBuffer(8)
    ringbuffer.configure(4096)
    task = asyncio.create_task(
        WsConnection.new(ringbuffer, WsConnectionConfig.default("ws://localhost"))
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert captured_factory
    late_listener = captured_factory[0]()
    assert not late_listener.is_connected()
    assert late_listener.get_state() == ConnectionState.DISCONNECTED
    assert late_listener._latency_task is None
    # Late listener has _should_stop=True, so frames are blocked immediately
    _native.deliver_pong(late_listener, b"ignored")
    assert late_listener._heartbeat_snapshot()["pongs_received"] == 0


@pytest.mark.asyncio
async def test_real_handshake_cancellation_aborts_late_picows_completion():
    """C1 end-to-end: cancelling WsConnection.new mid-handshake aborts late 101 completion without zombie tasks or frames."""
    request_received = asyncio.Event()
    release_response = asyncio.Event()
    server_saw_close = asyncio.Event()
    server_received_on_connect: list[bytes] = []

    async def slow_upgrade_server(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            request_received.set()
            await asyncio.wait_for(release_response.wait(), timeout=3.0)
            key = ""
            for line in headers.decode("latin1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
                    break
            accept = base64.b64encode(
                hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            payload = b"zombie-frame"
            frame = bytes([0x81, len(payload)]) + payload
            writer.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
                + frame
            )
            await writer.drain()
            # Client must abort immediately without sending on_connect
            data = await asyncio.wait_for(reader.read(1024), timeout=2.0)
            if data:
                server_received_on_connect.append(data)
            server_saw_close.set()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(slow_upgrade_server, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    ringbuffer = _ReceiveBuffer(16)
    ringbuffer.configure(4096)
    config = WsConnectionConfig.default(
        f"ws://127.0.0.1:{port}",
        on_connect=[b"must-not-send"],
        auto_reconnect=False,
        latency_ping_interval_ms=50,
    )
    tasks_before = set(asyncio.all_tasks())
    try:
        open_task = asyncio.create_task(WsConnection.new(ringbuffer, config))
        await asyncio.wait_for(request_received.wait(), timeout=2.0)
        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await open_task

        # Now let the slow server finish the HTTP 101 handshake + push a frame
        release_response.set()
        await asyncio.wait_for(server_saw_close.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        assert ringbuffer.is_empty()
        assert server_received_on_connect == []
        # No leaked latency loop tasks left behind
        leaked_tasks = [
            t for t in (set(asyncio.all_tasks()) - tasks_before) if not t.done()
        ]
        assert leaked_tasks == []
    finally:
        release_response.set()
        server.close()
        await server.wait_closed()
