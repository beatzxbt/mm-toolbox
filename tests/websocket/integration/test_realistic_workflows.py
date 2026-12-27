"""End-to-end workflow tests for websocket components.

Layer-3 tests exercising realistic connect/send/receive/error workflows
through the WsSingle high-level wrapper and the WsConnection reconnect
iterator.

Key coverage:
- Full connect->send->receive->close workflow via WsSingle.
- Reconnection after explicit close using the async generator.
- Recovery after protocol errors (invalid frames) by switching to a
  healthy server mid-iteration.
"""

from __future__ import annotations

import asyncio

import pytest

from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket.connection import ConnectionState, WsConnection
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _until


@pytest.mark.asyncio
class TestWebSocketWorkflows:
    """Layer-3 tests for realistic connect/send/receive/error workflows."""

    async def test_connect_send_receive_disconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a local echo server, When WsSingle is used to connect, send, and iterate, Then the expected message is received and the connection closes cleanly."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            collected: list[bytes] = []
            target = b"welcome"

            async with WsSingle(config) as ws:
                await _until(lambda: bool(basic_server._clients))

                async def _collector() -> None:
                    async for msg in ws:
                        if msg == target:
                            collected.append(msg)
                            break

                task = asyncio.create_task(_collector())
                try:
                    ws.send_data(b"hello")
                    await basic_server.send_to_all_clients(b"welcome")
                    await asyncio.wait_for(task, timeout=2.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

            assert collected == [target]
            assert b"hello" in basic_server.get_received_messages()

    async def test_reconnect_after_disconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a closed WsConnection, When the reconnect iterator is resumed, Then a new CONNECTED instance is yielded and messages flow again."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            iterator = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                conn1 = await anext(iterator)
                assert conn1.get_state() == ConnectionState.CONNECTED
                conn1.close()

                conn2 = await anext(iterator)
                assert conn2.get_state() == ConnectionState.CONNECTED
                conn2.send_data(b"reconnected")
                await _until(
                    lambda: b"reconnected" in basic_server.get_received_messages()
                )
                assert b"reconnected" in basic_server.get_received_messages()
                conn2.close()
            finally:
                await iterator.aclose()

    async def test_error_then_recover_with_reconnect(
        self,
        server_send_invalid_frames,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a server that sends invalid frames, When the reconnect iterator switches to a healthy server, Then recovery succeeds."""
        async with server_send_invalid_frames:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(server_send_invalid_frames)
            iterator = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                conn1 = await anext(iterator)
                conn1.send_data(b"trigger-invalid")
                await _until(lambda: conn1.get_state() == ConnectionState.DISCONNECTED)
                conn1.close()

                async with basic_server:
                    config.wss_url = basic_server.uri
                    conn2 = await anext(iterator)
                    assert conn2.get_state() == ConnectionState.CONNECTED
                    conn2.close()
            finally:
                await iterator.aclose()
