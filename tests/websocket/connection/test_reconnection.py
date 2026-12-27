"""Reconnect behavior tests for WsConnection.

Layer-2 tests for the WsConnection.new_with_reconnect async generator.
Covers backoff timing, eventual success after transient failures, exact
exponential backoff clamping to 30s, reset after success, and connection
rejection handling.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import mm_toolbox.websocket.connection as connection_module
from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket.connection import (
    ConnectionState,
    WsConnection,
    WsConnectionConfig,
)


@pytest.mark.asyncio
class TestWsConnectionReconnection:
    """Layer-2 tests for WsConnection reconnect generator behavior."""

    async def test_reconnect_backoff_delays(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a closed connection, When the reconnect generator yields the next one, Then at least the configured backoff has elapsed."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            iterator = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                conn1 = await anext(iterator)
                conn1.close()
                start = time.monotonic()
                conn2 = await anext(iterator)
                elapsed = time.monotonic() - start
                assert elapsed >= 1.0
                assert elapsed < 2.5
                conn2.close()
            finally:
                await iterator.aclose()

    async def test_reconnect_eventual_success(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a closed connection, When the reconnect generator runs, Then it eventually yields a new CONNECTED connection."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            iterator = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                conn1 = await anext(iterator)
                conn1.close()
                conn2 = await anext(iterator)
                assert conn2.get_state() == ConnectionState.CONNECTED
                conn2.close()
            finally:
                await iterator.aclose()

    async def test_reconnect_respects_max_backoff(
        self,
        monkeypatch,
    ) -> None:
        """Given repeated connection failures, backoff doubles 1->2->4->8->16->30->30 and resets to 1 after success."""
        delays: list[float] = []
        attempts = 0

        class _FakeConn:
            def __init__(self) -> None:
                self.connected = True
                self.closed = False

            def is_connected(self) -> bool:
                return self.connected

            def close(self) -> None:
                self.connected = False
                self.closed = True

        class _MockReconnectConn(WsConnection):
            @classmethod
            async def new(cls, ringbuffer, config):  # type: ignore[override]
                nonlocal attempts
                attempts += 1
                if attempts <= 7:
                    raise OSError(f"attempt {attempts} failed")
                return _FakeConn()

        async def fake_sleep(delay: float) -> None:
            delays.append(delay)

        monkeypatch.setattr(
            connection_module,
            "asyncio",
            SimpleNamespace(sleep=fake_sleep),
        )

        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default("ws://localhost", auto_reconnect=True)
        iterator = _MockReconnectConn.new_with_reconnect(ringbuffer, config)
        try:
            conn1 = await anext(iterator)
            assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
            assert attempts == 8

            # After a successful connection closes, delay must reset back to 1.0
            conn1.close()
            conn2 = await anext(iterator)
            assert delays[-1] == 1.0
            conn2.close()
        finally:
            await iterator.aclose()

    async def test_reconnect_with_connection_rejection(
        self,
        server_reject_connections,
        connection_config_factory,
    ) -> None:
        """A rejecting server is retried without yielding a dead connection."""
        async with server_reject_connections:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(server_reject_connections)
            conn_iter = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(anext(conn_iter), timeout=1.3)
            finally:
                await conn_iter.aclose()
