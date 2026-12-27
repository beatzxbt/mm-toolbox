"""Error scenario tests for WsPool.

Layer-2 tests validating that WsPool degrades gracefully under failures:
all-or-nothing startup rejection, single-socket mid-stream disconnect and
protocol error isolation without reconnect, closed-pool sends, zero-connection
sends, and pending replacement tasks during close.
"""

from __future__ import annotations

import asyncio

import pytest

from mm_toolbox.websocket.connection import ConnectionState
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from tests.websocket.conftest import _until


def noop_message_handler(msg: bytes) -> None:
    """No-op message handler for pool tests."""
    return None


@pytest.mark.asyncio
class TestWsPoolErrorScenarios:
    """Layer-2 tests for error handling paths in WsPool."""

    async def test_pool_connection_failures(
        self,
        server_reject_connections,
        connection_config_factory,
    ) -> None:
        """Given a rejecting server, startup fails all-or-nothing with RuntimeError and leaves zero live connections."""
        async with server_reject_connections:
            config = connection_config_factory(server_reject_connections)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            with pytest.raises(RuntimeError, match="every WebSocket connection"):
                async with pool:
                    pytest.fail("startup must fail")
            assert pool.get_connection_count() == 0
            assert pool.get_state() == ConnectionState.DISCONNECTED

    async def test_pool_mid_stream_disconnect(
        self,
        server_send_close_frame,
        connection_config_factory,
    ) -> None:
        """Given a 2-connection pool with auto_reconnect=False, dropping ONE socket keeps the surviving socket CONNECTED."""
        async with server_send_close_frame:
            config = connection_config_factory(
                server_send_close_frame, auto_reconnect=False
            )
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_connection_count() == 2
                # Trigger server close on ONLY the fastest socket
                pool.send_data(b"trigger-close", only_fastest=True)
                await _until(lambda: pool.get_connection_count() == 1, timeout=2.0)
                assert pool.get_connection_count() == 1
                assert pool.get_state() == ConnectionState.CONNECTED

    async def test_pool_protocol_error_invalid_frame(
        self,
        server_send_invalid_frames,
        connection_config_factory,
    ) -> None:
        """Given a 2-connection pool with auto_reconnect=False, a malformed frame on ONE socket isolates the failure to that socket."""
        async with server_send_invalid_frames:
            config = connection_config_factory(
                server_send_invalid_frames, auto_reconnect=False
            )
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_connection_count() == 2
                # Trigger invalid frame on ONLY the fastest socket
                pool.send_data(b"trigger-invalid", only_fastest=True)
                await _until(lambda: pool.get_connection_count() == 1, timeout=2.0)
                assert pool.get_connection_count() == 1
                assert pool.get_state() == ConnectionState.CONNECTED

    async def test_pool_send_data_when_closed(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a closed pool, When send_data is called, Then RuntimeError is raised."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_state() == ConnectionState.CONNECTED
            with pytest.raises(RuntimeError):
                pool.send_data(b"fail", only_fastest=False)

    async def test_send_data_raises_when_zero_connections(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool where all connections were manually closed, When send_data is called, Then RuntimeError is raised."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=False)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                for conn in list(pool._conns.values()):
                    conn.close()
                pool._conns.clear()
                pool._fast_conn = None
                with pytest.raises(RuntimeError, match="No live connections"):
                    pool.send_data(b"fail", only_fastest=False)

    async def test_close_while_open_tasks_in_flight(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given pending replacement tasks, When close() is called, Then teardown is safe and ends in DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                pool._schedule_replacements(1)
                await asyncio.sleep(0)
                pool.close()
                assert pool.get_state() == ConnectionState.DISCONNECTED
            assert not pool._tasks
