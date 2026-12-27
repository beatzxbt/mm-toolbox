"""Async iteration tests for WsSingle.

Layer-2 tests validating that WsSingle correctly exposes an async iterator
over messages from its underlying connection.

Key coverage:
- async for loop consumes all expected messages.
- Arrival validation (completeness, not strict ordering).
- Iteration drains buffered payloads and raises StopAsyncIteration on disconnect
  when auto_reconnect=False.
- Concurrent send and iterate paths do not interfere.
- Large message bursts are consumed correctly.
"""

from __future__ import annotations

import asyncio

import pytest

from mm_toolbox.websocket.connection import ConnectionState
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _until


@pytest.mark.asyncio
class TestWsSingleAsyncIteration:
    """Layer-2 tests for async iteration over WsSingle messages."""

    async def test_async_for_loop_consumes_messages(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given 3 broadcast messages, When iterating with async for, Then all 3 are collected."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            collected: list[bytes] = []

            async with WsSingle(config) as ws:
                await _until(lambda: bool(basic_server._clients))

                async def _collector() -> None:
                    async for msg in ws:
                        collected.append(msg)
                        if len(collected) >= 3:
                            break

                collect_task = asyncio.create_task(_collector())
                try:
                    await basic_server.send_to_all_clients(b"msg1")
                    await basic_server.send_to_all_clients(b"msg2")
                    await basic_server.send_to_all_clients(b"msg3")
                    await asyncio.wait_for(collect_task, timeout=2.0)
                finally:
                    if not collect_task.done():
                        collect_task.cancel()
                        await asyncio.gather(collect_task, return_exceptions=True)

            assert collected == [b"msg1", b"msg2", b"msg3"]

    async def test_async_iteration_arrival_validation(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given 4 broadcast messages, When iterating, Then all 4 payloads arrive intact."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            payloads = [b"a", b"b", b"c", b"d"]
            collected: list[bytes] = []

            async with WsSingle(config) as ws:
                await _until(lambda: bool(basic_server._clients))

                async def _collector() -> None:
                    async for msg in ws:
                        collected.append(msg)
                        if len(collected) >= len(payloads):
                            break

                collect_task = asyncio.create_task(_collector())
                try:
                    for payload in payloads:
                        await basic_server.send_to_all_clients(payload)
                    await asyncio.wait_for(collect_task, timeout=2.0)
                finally:
                    if not collect_task.done():
                        collect_task.cancel()
                        await asyncio.gather(collect_task, return_exceptions=True)

            assert set(collected) == set(payloads)

    async def test_async_iteration_stops_on_disconnect(
        self,
        server_send_close_frame,
        connection_config_factory,
    ) -> None:
        """Given auto_reconnect=False and a server close, iteration drains the last message then raises StopAsyncIteration."""
        async with server_send_close_frame:
            config = connection_config_factory(
                server_send_close_frame, auto_reconnect=False
            )
            async with WsSingle(config) as ws:
                ws.send_data(b"trigger-close")
                last_msg = await asyncio.wait_for(anext(ws), timeout=2.0)
                assert last_msg == b"trigger-close"
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(ws), timeout=2.0)
                assert ws.get_state() == ConnectionState.DISCONNECTED

    async def test_async_iteration_concurrent_with_send(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given concurrent send_data and async iteration, When traffic flows, Then both paths work without interference."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            expected = {b"srv1", b"srv2"}
            seen: set[bytes] = set()

            async with WsSingle(config) as ws:
                await _until(lambda: bool(basic_server._clients))

                async def _collector() -> None:
                    async for msg in ws:
                        if msg in expected:
                            seen.add(msg)
                        if expected.issubset(seen):
                            break

                collect_task = asyncio.create_task(_collector())
                try:
                    ws.send_data(b"client-msg")
                    await basic_server.send_to_all_clients(b"srv1")
                    await basic_server.send_to_all_clients(b"srv2")
                    await asyncio.wait_for(collect_task, timeout=2.0)
                finally:
                    if not collect_task.done():
                        collect_task.cancel()
                        await asyncio.gather(collect_task, return_exceptions=True)

            assert seen == expected
            assert b"client-msg" in basic_server.get_received_messages()

    async def test_async_iterator_with_large_message_burst(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a burst of 10 messages, When iterated, Then all are collected without drops."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            payloads = [f"msg-{idx}".encode("utf-8") for idx in range(10)]
            collected: list[bytes] = []

            async with WsSingle(config) as ws:
                await _until(lambda: bool(basic_server._clients))

                async def _collector() -> None:
                    async for msg in ws:
                        collected.append(msg)
                        if len(collected) >= len(payloads):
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

            assert set(collected) == set(payloads)
