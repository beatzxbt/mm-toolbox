"""Async iteration tests for WsPool.

Layer-2 tests validating that WsPool correctly exposes an async iterator
over deduplicated messages from its underlying connections.

Key coverage:
- Basic async iteration yields messages from the pool ringbuffer.
- Arrival validation (all expected payloads arrive, ordering is relaxed).
- H1: Disconnect handling when auto_reconnect=False drains buffered messages
  and raises StopAsyncIteration instead of deadlocking.
- StopAsyncIteration raised after pool.close().
- Prompt wake-up of __anext__ when pool closes.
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
class TestWsPoolAsyncIteration:
    """Layer-2 tests for async iteration over the pool ringbuffer."""

    async def test_async_iteration_over_pool_ringbuffer(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool with 2 connections, When the server broadcasts 3 messages, Then async iteration yields all 3."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            expected = {b"p1", b"p2", b"p3"}
            seen: set[bytes] = set()

            async with pool:
                await _until(lambda: len(basic_server._clients) >= 2)

                async def _collector() -> None:
                    async for msg in pool:
                        if msg in expected:
                            seen.add(msg)
                        if expected.issubset(seen):
                            break

                collect_task = asyncio.create_task(_collector())
                try:
                    await basic_server.send_to_all_clients(b"p1")
                    await basic_server.send_to_all_clients(b"p2")
                    await basic_server.send_to_all_clients(b"p3")
                    await asyncio.wait_for(collect_task, timeout=3.0)
                finally:
                    if not collect_task.done():
                        collect_task.cancel()
                        await asyncio.gather(collect_task, return_exceptions=True)

            assert seen == expected

    async def test_async_iteration_arrival_validation(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool with 2 connections, When multiple messages are broadcast, Then all arrive even if ordering varies."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            payloads = [b"a", b"b", b"c"]
            expected = set(payloads)
            seen: set[bytes] = set()

            async with pool:
                await _until(lambda: len(basic_server._clients) >= 2)

                async def _collector() -> None:
                    async for msg in pool:
                        if msg in expected:
                            seen.add(msg)
                        if expected.issubset(seen):
                            break

                collect_task = asyncio.create_task(_collector())
                try:
                    for payload in payloads:
                        await basic_server.send_to_all_clients(payload)
                    await asyncio.wait_for(collect_task, timeout=3.0)
                finally:
                    if not collect_task.done():
                        collect_task.cancel()
                        await asyncio.gather(collect_task, return_exceptions=True)

            assert seen == expected

    async def test_async_iteration_stops_on_disconnect(
        self,
        server_send_close_frame,
        connection_config_factory,
    ) -> None:
        """H1: With auto_reconnect=False, when all pool sockets disconnect, iteration drains then raises StopAsyncIteration."""
        async with server_send_close_frame:
            config = connection_config_factory(
                server_send_close_frame, auto_reconnect=False
            )
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )

            async with pool:
                await _until(lambda: len(server_send_close_frame._clients) >= 2)
                pool.send_data(b"trigger-close", only_fastest=False)
                first = await asyncio.wait_for(anext(pool), timeout=2.0)
                assert first == b"trigger-close"
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(pool), timeout=2.0)
                assert pool.get_connection_count() == 0
                assert pool.get_state() == ConnectionState.DISCONNECTED

    async def test_anext_stop_async_iteration(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a closed pool, When __anext__ is called, Then StopAsyncIteration is raised immediately."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                pool.close()
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(pool), timeout=1.0)

    async def test_anext_timeout_behavior(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pending __anext__ reader, When pool.close() is called, Then it wakes immediately with StopAsyncIteration."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                reader = asyncio.create_task(anext(pool))
                await asyncio.sleep(0)
                start = asyncio.get_running_loop().time()
                pool.close()
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(reader, timeout=1.5)
                elapsed = asyncio.get_running_loop().time() - start
                assert elapsed < 0.5
