"""State machine and snapshot tests for WsConnection.

Layer-1 and Layer-2 tests exercising ConnectionState enum semantics,
WsConnection property access, live state transitions, CONNECTING state
observability on WsPool, and native transport cleanup on disconnect.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import mm_toolbox.websocket.pool as pool_module
from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket.connection import (
    ConnectionState,
    WsConnection,
    WsConnectionConfig,
)
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from tests.websocket.conftest import _Connection, _until
from tests.websocket.connection.test_native import _native


class TestConnectionStateEnum:
    """Layer-1 tests for ConnectionState enum values and ordering."""

    def test_enum_values(self) -> None:
        """Given the ConnectionState enum, Then its integer values match the expected constants."""
        assert ConnectionState.DISCONNECTED == 0
        assert ConnectionState.CONNECTING == 1
        assert ConnectionState.CONNECTED == 2

    def test_enum_ordering(self) -> None:
        """Given the ConnectionState enum, Then DISCONNECTED < CONNECTING < CONNECTED."""
        assert ConnectionState.DISCONNECTED < ConnectionState.CONNECTING
        assert ConnectionState.CONNECTING < ConnectionState.CONNECTED

    def test_enum_equality(self) -> None:
        """Given integer comparisons, Then enum members compare correctly to their underlying values."""
        assert ConnectionState.CONNECTED == 2
        assert ConnectionState.DISCONNECTED != 1


class TestWsConnectionProperties:
    """Layer-1 tests for WsConnection direct property access."""

    def test_initial_properties(self) -> None:
        """Given a freshly constructed WsConnection, Then seq_id=0, latency_ms=1000.0, is_connected=False, and the ringbuffer is the one supplied."""
        ringbuffer = BytesRingBuffer(max_capacity=64, only_insert_unique=False)
        config = WsConnectionConfig.default("wss://test.example.com")
        conn = WsConnection(ringbuffer, config)
        assert conn.get_seq_id() == 0
        assert conn.get_latency_ms() == 1000.0
        assert conn.is_connected() is False
        assert conn.get_ringbuffer() is ringbuffer

    @pytest.mark.asyncio
    async def test_property_updates_after_connect(
        self,
        basic_server,
        connection_config_factory,
        latency_waiter,
    ) -> None:
        """Given a live connection, Then is_connected, seq_id, and latency_ms reflect live traffic and updates."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            config.latency_ping_interval_ms = 50
            conn = await WsConnection.new(ringbuffer, config)
            try:
                assert conn.is_connected() is True
                assert conn.get_seq_id() == 0
                conn.send_data(b"prop-check")
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                assert msg == b"prop-check"
                assert conn.get_seq_id() == 1
                await latency_waiter(conn, timeout_s=2.0)
                assert 0.0 <= conn.get_latency_ms() < 1000.0
            finally:
                conn.close()
            assert conn.is_connected() is False


@pytest.mark.asyncio
class TestWsConnectionStateMachine:
    """Layer-2 tests for live connection state transitions."""

    async def test_state_transitions(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a live server, When a connection is established and then closed, Then state moves from CONNECTED to DISCONNECTED."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                assert conn.get_state() == ConnectionState.CONNECTED
            finally:
                conn.close()
            assert conn.get_state() == ConnectionState.DISCONNECTED

    async def test_get_state_returns_enum(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a live connection, When get_state is called, Then a ConnectionState enum instance is returned."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                state = conn.get_state()
                assert isinstance(state, ConnectionState)
                assert state == ConnectionState.CONNECTED
            finally:
                conn.close()

    async def test_state_changes_during_callback_execution(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given concurrent message handling, When state is read mid-frame, Then it remains valid (CONNECTED or DISCONNECTED)."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                ringbuffer = conn.get_ringbuffer()
                payloads = [b"a", b"b", b"c"]
                seen_states: list[ConnectionState] = []

                async def _consume() -> None:
                    for _ in payloads:
                        await asyncio.wait_for(ringbuffer.aconsume(), timeout=1.0)
                        seen_states.append(conn.get_state())

                task = asyncio.create_task(_consume())
                for payload in payloads:
                    await basic_server.send_to_all_clients(payload)
                await asyncio.wait_for(task, timeout=2.0)
                assert seen_states == [ConnectionState.CONNECTED] * len(payloads)
            finally:
                conn.close()

    async def test_connecting_state_observable_during_pool_startup(
        self, monkeypatch
    ) -> None:
        """Given a slow handshake, WsPool reports CONNECTING while opening sockets and CONNECTED once established."""
        entered = asyncio.Event()
        release = asyncio.Event()

        async def slow_connect(ringbuffer, config):
            entered.set()
            await release.wait()
            return _Connection(config)

        monkeypatch.setattr(
            pool_module, "WsConnection", SimpleNamespace(new=slow_connect)
        )
        pool = WsPool(
            WsConnectionConfig.default("ws://localhost"),
            pool_config=WsPoolConfig(num_connections=2, evict_interval_s=60),
        )
        assert pool.get_state() == ConnectionState.DISCONNECTED
        enter_task = asyncio.create_task(pool.__aenter__())
        try:
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            assert pool.get_state() == ConnectionState.CONNECTING
            release.set()
            await asyncio.wait_for(enter_task, timeout=1.0)
            assert pool.get_state() == ConnectionState.CONNECTED
        finally:
            release.set()
            if not enter_task.done():
                enter_task.cancel()
                await asyncio.gather(enter_task, return_exceptions=True)
            await pool.__aexit__(None, None, None)
        assert pool.get_state() == ConnectionState.DISCONNECTED

    async def test_transport_cleared_after_disconnect(
        self,
        basic_server,
        server_send_close_frame,
        connection_factory,
    ) -> None:
        """Given a live connection, _transport is set while connected and cleared to None on both close() and server disconnect."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                assert _native.has_transport(conn) is True
            finally:
                conn.close()
            assert _native.has_transport(conn) is False

        async with server_send_close_frame:
            conn2 = await connection_factory(server_send_close_frame)
            try:
                assert _native.has_transport(conn2) is True
                conn2.send_data(b"trigger-close")
                await _until(lambda: conn2.get_state() == ConnectionState.DISCONNECTED)
                assert _native.has_transport(conn2) is False
            finally:
                conn2.close()
