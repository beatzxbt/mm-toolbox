"""Callback-driven frame-handling tests for WsConnection.

Layer-2 tests exercising the on_connect, on_frame, and on_disconnect
callback paths against local WebSocket servers.

Key coverage:
- on_connect payloads sent immediately after handshake, and failure cleanup (M2).
- Single, fragmented, and compression-enabled-server TEXT frames delivered cleanly.
- Ringbuffer accumulation and exact/max-frame-size boundary rejection.
- Oversized payload and multi-fragment overflow safety (RFC 6455 C2).
- Stray continuation, interleaved data frames, and interleaved control frames (C2).
- Empty payload fast path.
- Graceful disconnect and RFC 6455 close reply on server CLOSE frame (L2).
- Mid-fragment disconnect clearing partial fragment state.
- should_stop guard preventing further frame processing after close.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import struct
from typing import Any

import pytest
import websockets

import mm_toolbox.websocket.connection as connection_module
from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket.connection import (
    ConnectionState,
    WsConnection,
    WsConnectionConfig,
)
from tests.websocket.conftest import _until, wait_for_connection_state
from tests.websocket.connection.test_native import _native

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


async def _raw_ws_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Complete a minimal RFC 6455 server handshake over raw TCP streams."""
    headers = await reader.readuntil(b"\r\n\r\n")
    key = ""
    for line in headers.decode("latin1").split("\r\n"):
        if line.lower().startswith("sec-websocket-key:"):
            key = line.split(":", 1)[1].strip()
            break
    accept = base64.b64encode(
        hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
    ).decode("ascii")
    writer.write(
        (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
    )
    await writer.drain()


def _encode_server_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    """Encode an unmasked server-to-client RFC 6455 frame."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = bytes([b0, length])
    elif length < 65536:
        header = struct.pack("!BBH", b0, 126, length)
    else:
        header = struct.pack("!BBQ", b0, 127, length)
    return header + payload


async def _read_client_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """Read and unmask a single client-to-server RFC 6455 frame."""
    hdr = await reader.readexactly(2)
    opcode = hdr[0] & 0x0F
    masked = bool(hdr[1] & 0x80)
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    mask = await reader.readexactly(4) if masked else b""
    data = bytearray(await reader.readexactly(length))
    if masked:
        for i in range(length):
            data[i] ^= mask[i & 3]
    return opcode, bytes(data)


@pytest.mark.asyncio
class TestWsConnectionCallbacks:
    """Layer-2 tests for WsConnection callback-driven frame handling."""

    async def test_on_connected_with_real_frame(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given on_connect payloads configured, When connection succeeds, Then payloads are transmitted to the server."""
        async with basic_server:
            payload = b'{"type":"hello"}'
            conn = await connection_factory(basic_server, on_connect=[payload])
            try:
                await _until(lambda: payload in basic_server.get_received_messages())
                assert payload in basic_server.get_received_messages()
            finally:
                conn.close()

    async def test_on_connect_send_failure_closes_and_fails_new(
        self,
        basic_server,
        connection_config_factory,
        monkeypatch,
    ) -> None:
        """M2: An error while sending on_connect payloads disconnects immediately and fails WsConnection.new."""
        async with basic_server:
            original_connect = getattr(connection_module, "ws_connect")
            created: list[WsConnection] = []

            async def connect_with_broken_on_connect(**kwargs: Any):
                factory = kwargs["ws_listener_factory"]

                def wrapped_factory():
                    listener = factory()
                    created.append(listener)
                    return listener

                kwargs["ws_listener_factory"] = wrapped_factory
                return await original_connect(**kwargs)

            monkeypatch.setattr(
                connection_module, "ws_connect", connect_with_broken_on_connect
            )
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            # Non-bytes payload triggers TypeError inside transport.send during on_ws_connected
            bad_on_connect: Any = [object()]
            config = connection_config_factory(basic_server, on_connect=bad_on_connect)
            with pytest.raises(RuntimeError, match="disconnected"):
                await WsConnection.new(ringbuffer, config)
            assert created
            listener = created[0]
            assert not listener.is_connected()
            assert listener.get_state() == ConnectionState.DISCONNECTED
            assert listener._latency_task is None or listener._latency_task.done()

    async def test_on_frame_with_single_message(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given one TEXT frame from the server, When it arrives, Then it is placed intact into the ringbuffer."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                await basic_server.send_to_all_clients(b"hello")
                ringbuffer = conn.get_ringbuffer()
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == b"hello"
            finally:
                conn.close()

    async def test_on_frame_with_fragmented_message(
        self,
        server_with_fragmentation,
        connection_factory,
    ) -> None:
        """Given a server that fragments outbound frames, When a message arrives, Then it is reassembled into the original payload."""
        async with server_with_fragmentation:
            conn = await connection_factory(server_with_fragmentation)
            try:
                payload = b"fragmented-message"
                await server_with_fragmentation.send_to_all_clients(payload)
                ringbuffer = conn.get_ringbuffer()
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == payload
            finally:
                conn.close()

    async def test_on_frame_with_compression_capable_server(
        self,
        server_with_compression,
        connection_factory,
    ) -> None:
        """Given a server offering permessage-deflate, picows negotiates uncompressed delivery and delivers payloads intact."""
        async with server_with_compression:
            conn = await connection_factory(server_with_compression)
            try:
                await _until(lambda: bool(server_with_compression._clients))
                server_ws = next(iter(server_with_compression._clients))
                # picows does not advertise permessage-deflate, so no compression extension is active
                assert getattr(server_ws.protocol, "extensions", []) == []
                payload = b"uncompressed-over-deflate-capable-server"
                await server_with_compression.send_to_all_clients(payload)
                ringbuffer = conn.get_ringbuffer()
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == payload
            finally:
                conn.close()

    async def test_on_frame_buffer_accumulation(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given multiple sequential frames, When they arrive, Then all are stored in the ringbuffer without loss."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                payloads = [b"one", b"two", b"three"]
                for payload in payloads:
                    await basic_server.send_to_all_clients(payload)
                ringbuffer = conn.get_ringbuffer()
                received = [
                    await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                    for _ in payloads
                ]
                assert received == payloads
            finally:
                conn.close()

    async def test_on_frame_oversized_message(
        self,
        basic_server,
        connection_factory,
        oversized_payload_factory,
        state_waiter,
    ) -> None:
        """Given a payload larger than max_frame_size, When it arrives, Then it is rejected and the ringbuffer stays empty."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                oversized = oversized_payload_factory()
                await basic_server.send_to_all_clients(oversized)
                await state_waiter(conn, ConnectionState.DISCONNECTED, timeout_s=2.0)
                ringbuffer = conn.get_ringbuffer()
                assert ringbuffer.is_empty()
            finally:
                conn.close()

    async def test_on_disconnected_callback(
        self,
        server_send_close_frame,
        connection_factory,
        state_waiter,
    ) -> None:
        """Given a server that sends a CLOSE frame, When the client processes it, Then state transitions to DISCONNECTED."""
        async with server_send_close_frame:
            conn = await connection_factory(server_send_close_frame)
            try:
                conn.send_data(b"close-me")
                await state_waiter(conn, ConnectionState.DISCONNECTED, timeout_s=2.0)
            finally:
                conn.close()

    async def test_on_disconnected_mid_message(
        self,
        server_send_close_frame,
        connection_factory,
        state_waiter,
    ) -> None:
        """Given a server that closes mid-traffic, When the close arrives, Then the connection ends in a clean DISCONNECTED state."""
        async with server_send_close_frame:
            conn = await connection_factory(server_send_close_frame)
            try:
                conn.send_data(b"partial")
                await state_waiter(conn, ConnectionState.DISCONNECTED, timeout_s=2.0)
            finally:
                conn.close()

    async def test_close_frame_triggers_disconnect(
        self,
        server_send_close_frame,
        connection_factory,
        state_waiter,
    ) -> None:
        """Given a server CLOSE frame, When handled, Then state transitions and background tasks are cleaned up."""
        async with server_send_close_frame:
            conn = await connection_factory(server_send_close_frame)
            try:
                conn.send_data(b"close-me")
                await state_waiter(conn, ConnectionState.DISCONNECTED, timeout_s=2.0)
                assert conn._latency_task is None or conn._latency_task.done()
            finally:
                conn.close()

    @pytest.mark.parametrize(
        ("server_close_payload", "expected_reply_code"),
        [
            (struct.pack("!H", 1001) + b"going away", 1001),
            (b"", 1000),
        ],
    )
    async def test_server_close_frame_receives_rfc6455_close_reply(
        self,
        server_close_payload: bytes,
        expected_reply_code: int,
    ) -> None:
        """L2: Server-initiated CLOSE frame receives an RFC 6455 CLOSE reply before disconnect."""
        reply_code: list[int] = []
        reply_seen = asyncio.Event()

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await _raw_ws_handshake(reader, writer)
                # Wait for client ready frame so WsConnection.new() completes first
                trigger_op, _ = await asyncio.wait_for(
                    _read_client_frame(reader), timeout=2.0
                )
                assert trigger_op == 0x1
                writer.write(_encode_server_frame(0x8, server_close_payload, fin=True))
                await writer.drain()
                opcode, payload = await asyncio.wait_for(
                    _read_client_frame(reader), timeout=2.0
                )
                assert opcode == 0x8
                assert len(payload) >= 2
                reply_code.append(struct.unpack("!H", payload[:2])[0])
                reply_seen.set()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}", auto_reconnect=False
        )
        conn: WsConnection | None = None
        try:
            conn = await WsConnection.new(ringbuffer, config)
            conn.send_data(b"ready-for-close")
            await asyncio.wait_for(reply_seen.wait(), timeout=2.0)
            await wait_for_connection_state(
                conn, ConnectionState.DISCONNECTED, timeout_s=2.0
            )
            assert reply_code == [expected_reply_code]
        finally:
            if conn is not None:
                conn.close()
            server.close()
            await server.wait_closed()

    async def test_should_stop_blocks_frame_processing(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given the connection is closed, When close() is invoked, Then no subsequent frames enter the ringbuffer."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                await _until(lambda: bool(basic_server._clients))
                server_ws = next(iter(basic_server._clients))
                ringbuffer = conn.get_ringbuffer()
                conn.close()
                with contextlib.suppress(websockets.exceptions.ConnectionClosed):
                    await server_ws.send("after-close")
                await _until(lambda: not basic_server._clients)
                assert len(ringbuffer) == 0
            finally:
                conn.close()

    async def test_mid_fragment_disconnect_clears_buffer(self) -> None:
        """Given an incomplete fragmented message, When the peer disconnects mid-fragment, Then partial buffer and state clear."""
        abort_now = asyncio.Event()

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await _raw_ws_handshake(reader, writer)
                # Send first fragment (TEXT, fin=0) and hold connection open until client buffers it
                writer.write(_encode_server_frame(0x1, b"partial-chunk", fin=False))
                await writer.drain()
                await asyncio.wait_for(abort_now.wait(), timeout=2.0)
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}", auto_reconnect=False
        )
        conn: WsConnection | None = None
        try:
            conn = await WsConnection.new(ringbuffer, config)
            await _until(lambda: _native.unfinished_size(conn) == len(b"partial-chunk"))
            assert _native.in_fragment(conn) is True
            assert ringbuffer.is_empty()

            abort_now.set()
            await wait_for_connection_state(
                conn, ConnectionState.DISCONNECTED, timeout_s=2.0
            )
            assert _native.unfinished_size(conn) == 0
            assert _native.in_fragment(conn) is False
            assert ringbuffer.is_empty()
        finally:
            abort_now.set()
            if conn is not None:
                conn.close()
            server.close()
            await server.wait_closed()

    async def test_wire_3_fragment_overflow_sends_message_too_big_and_drops_trailing(
        self,
    ) -> None:
        """C2 wire-level: 3-fragment overflow sends CLOSE(1009) and never delivers the trailing fragment."""
        close_codes: list[int] = []
        done = asyncio.Event()

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await _raw_ws_handshake(reader, writer)
                # Each fragment is <= 1024B so picows forwards all of them to on_ws_frame;
                # combined payload exceeds max_frame_size=1024 on fragment 2.
                batch = (
                    _encode_server_frame(0x1, b"a" * 600, fin=False)
                    + _encode_server_frame(0x0, b"b" * 600, fin=False)
                    + _encode_server_frame(0x0, b"c" * 200, fin=True)
                )
                writer.write(batch)
                await writer.drain()
                opcode, payload = await asyncio.wait_for(
                    _read_client_frame(reader), timeout=2.0
                )
                assert opcode == 0x8
                close_codes.append(struct.unpack("!H", payload[:2])[0])
                done.set()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}",
            auto_reconnect=False,
            max_frame_size=1024,
        )
        conn: WsConnection | None = None
        try:
            conn = await WsConnection.new(ringbuffer, config)
            await asyncio.wait_for(done.wait(), timeout=2.0)
            await wait_for_connection_state(
                conn, ConnectionState.DISCONNECTED, timeout_s=2.0
            )
            assert close_codes == [1009]
            assert ringbuffer.is_empty()
        finally:
            if conn is not None:
                conn.close()
            server.close()
            await server.wait_closed()

    @pytest.mark.parametrize(
        "frames",
        [
            [_encode_server_frame(0x0, b"stray-cont", fin=True)],
            [
                _encode_server_frame(0x1, b"start", fin=False),
                _encode_server_frame(0x1, b"interleaved-text", fin=True),
            ],
            [
                _encode_server_frame(0x1, b"start", fin=False),
                _encode_server_frame(0x2, b"interleaved-bin", fin=True),
            ],
        ],
    )
    async def test_wire_rfc6455_fragment_protocol_errors_send_1002(
        self, frames: list[bytes]
    ) -> None:
        """C2 wire-level: stray CONTINUATION and interleaved TEXT/BINARY close with 1002 PROTOCOL_ERROR."""
        close_codes: list[int] = []
        done = asyncio.Event()

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await _raw_ws_handshake(reader, writer)
                writer.write(b"".join(frames))
                await writer.drain()
                opcode, payload = await asyncio.wait_for(
                    _read_client_frame(reader), timeout=2.0
                )
                assert opcode == 0x8
                close_codes.append(struct.unpack("!H", payload[:2])[0])
                done.set()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}", auto_reconnect=False
        )
        conn: WsConnection | None = None
        try:
            conn = await WsConnection.new(ringbuffer, config)
            await asyncio.wait_for(done.wait(), timeout=2.0)
            await wait_for_connection_state(
                conn, ConnectionState.DISCONNECTED, timeout_s=2.0
            )
            assert close_codes == [1002]
            assert ringbuffer.is_empty()
        finally:
            if conn is not None:
                conn.close()
            server.close()
            await server.wait_closed()

    async def test_wire_interleaved_ping_inside_fragment_succeeds(self) -> None:
        """C2 wire-level: RFC 6455 PING interleaved between fragments gets a PONG and preserves message reassembly."""
        pong_payloads: list[bytes] = []
        pong_seen = asyncio.Event()

        async def handle(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await _raw_ws_handshake(reader, writer)
                writer.write(
                    _encode_server_frame(0x1, b"part-1-", fin=False)
                    + _encode_server_frame(0x9, b"mid-ping", fin=True)
                    + _encode_server_frame(0x0, b"part-2", fin=True)
                )
                await writer.drain()
                opcode, payload = await asyncio.wait_for(
                    _read_client_frame(reader), timeout=2.0
                )
                assert opcode == 0xA
                pong_payloads.append(payload)
                pong_seen.set()
                await asyncio.sleep(0.05)
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}", auto_reconnect=False
        )
        conn: WsConnection | None = None
        try:
            conn = await WsConnection.new(ringbuffer, config)
            msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=2.0)
            await asyncio.wait_for(pong_seen.wait(), timeout=2.0)
            assert msg == b"part-1-part-2"
            assert pong_payloads == [b"mid-ping"]
        finally:
            if conn is not None:
                conn.close()
            server.close()
            await server.wait_closed()

    async def test_empty_payload_fast_path(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given an empty TEXT frame, When it arrives, Then it is stored as an empty bytes object in the ringbuffer."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                await basic_server.send_to_all_clients(b"")
                ringbuffer = conn.get_ringbuffer()
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == b""
            finally:
                conn.close()

    async def test_exact_max_frame_size_boundary(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given max_frame_size=1024, When payloads of 1023, 1024, and 1025 bytes arrive, Then only the 1025-byte payload is rejected."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            config.max_frame_size = 1024
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            conn = await WsConnection.new(ringbuffer, config)
            try:
                await wait_for_connection_state(
                    conn, ConnectionState.CONNECTED, timeout_s=2.0
                )

                await basic_server.send_to_all_clients(b"x" * 1023)
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == b"x" * 1023

                await basic_server.send_to_all_clients(b"x" * 1024)
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == b"x" * 1024

                await basic_server.send_to_all_clients(b"x" * 1025)
                await wait_for_connection_state(
                    conn, ConnectionState.DISCONNECTED, timeout_s=2.0
                )
                assert ringbuffer.is_empty()
            finally:
                conn.close()

    async def test_ping_with_payload(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a server PING with a custom payload, When the client responds, Then a matching PONG is received by the server."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                await _until(lambda: bool(basic_server._clients))
                client = next(iter(basic_server._clients))
                pong_waiter = await client.ping(b"ping-payload")
                await asyncio.wait_for(pong_waiter, timeout=1.0)
            finally:
                conn.close()
