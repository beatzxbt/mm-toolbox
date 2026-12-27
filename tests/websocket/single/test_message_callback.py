"""Message callback tests for WsSingle.

Layer-2 tests validating on_message signature validation (M6), callback
invocation, exception logging via logging (not stdout print), fragmented
message delivery, concurrent callback + iteration, and set_on_connect propagation.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any

import pytest

from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _until


async def shutdown_ws_task(ws: WsSingle, task: asyncio.Task[None]) -> None:
    """Stop a WsSingle start() task gracefully."""
    ws.close()
    if not task.done():
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2.0)


class _SyncCallableHandler:
    def __call__(self, msg: bytes) -> None:
        return None


class _AsyncCallableHandler:
    async def __call__(self, msg: bytes) -> None:
        return None


class TestWsSingleCallbackValidation:
    """Layer-1/2 tests for WsSingle callback signature validation (M6)."""

    def test_valid_callbacks_accepted(self) -> None:
        """Valid synchronous single-positional-bytes callables are accepted."""
        config = WsConnectionConfig.default("wss://test.com")

        def standard_cb(msg: bytes) -> None:
            return None

        def pos_only_cb(msg: bytes, /) -> None:
            return None

        def default_cb(msg: bytes = b"") -> None:
            return None

        callable_obj = _SyncCallableHandler()

        for cb in (standard_cb, pos_only_cb, default_cb, callable_obj):
            ws = WsSingle(config, on_message=cb)
            assert ws._on_message is cb

    def test_invalid_callbacks_rejected(self) -> None:
        """M6: Async callables, keyword-only/varargs signatures, wrong arity, and non-bytes annotations raise ValueError."""
        config = WsConnectionConfig.default("wss://test.com")

        def invalid_no_args() -> None:
            return None

        def invalid_two_args(_one: bytes, _two: bytes) -> None:
            return None

        def invalid_unannotated(_msg) -> None:
            return None

        def invalid_str_type(_msg: str) -> None:
            return None

        def invalid_kwonly(*, msg: bytes) -> None:
            return None

        def invalid_varargs(*args: bytes) -> None:
            return None

        def invalid_varkwargs(**kwargs: bytes) -> None:
            return None

        async def invalid_async(msg: bytes) -> None:
            return None

        invalid_cases: list[Any] = [
            invalid_no_args,
            invalid_two_args,
            invalid_unannotated,
            lambda msg: None,
            invalid_str_type,
            invalid_kwonly,
            invalid_varargs,
            invalid_varkwargs,
            invalid_async,
            _AsyncCallableHandler(),
            123,
        ]
        for bad_cb in invalid_cases:
            with pytest.raises(ValueError):
                WsSingle(config, on_message=bad_cb)


@pytest.mark.asyncio
class TestWsSingleMessageCallbacks:
    """Layer-2 tests for on_message callback behavior."""

    async def test_on_message_callback_invoked(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given an on_message callback, When messages arrive, Then the callback fires for each one."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            received: list[bytes] = []

            def on_message(msg: bytes) -> None:
                received.append(msg)

            ws = WsSingle(config, on_message=on_message)
            task = asyncio.create_task(ws.start())
            try:
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                await basic_server.send_to_all_clients(b"m1")
                await basic_server.send_to_all_clients(b"m2")
                await _until(lambda: len(received) >= 2)
                assert received[:2] == [b"m1", b"m2"]
            finally:
                await shutdown_ws_task(ws, task)

    async def test_on_message_callback_exception_handling(
        self,
        basic_server,
        connection_config_factory,
        caplog,
        capsys,
    ) -> None:
        """M6: Callback exceptions are logged via _logger.exception (not print) and keep the connection CONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            calls = 0

            def on_message(_msg: bytes) -> None:
                nonlocal calls
                calls += 1
                raise ValueError("boom")

            ws = WsSingle(config, on_message=on_message)
            task = asyncio.create_task(ws.start())
            try:
                with caplog.at_level(
                    logging.ERROR, logger="mm_toolbox.websocket.single"
                ):
                    await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                    await basic_server.send_to_all_clients(b"oops")
                    await _until(lambda: calls >= 1)
                assert ws.get_state() == ConnectionState.CONNECTED
                assert any(
                    "Error in on_message callback" in rec.message
                    and rec.exc_info is not None
                    for rec in caplog.records
                )
                assert "Error in on_message callback" not in capsys.readouterr().out
            finally:
                await shutdown_ws_task(ws, task)

    async def test_on_message_with_fragmented_message(
        self,
        server_with_fragmentation,
        connection_config_factory,
    ) -> None:
        """Given a fragmenting server, When a message arrives, Then the callback receives the reassembled payload."""
        async with server_with_fragmentation:
            config = connection_config_factory(server_with_fragmentation)
            received: list[bytes] = []

            def on_message(msg: bytes) -> None:
                received.append(msg)

            ws = WsSingle(config, on_message=on_message)
            task = asyncio.create_task(ws.start())
            try:
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                await server_with_fragmentation.send_to_all_clients(b"fragmented")
                await _until(lambda: len(received) >= 1)
                assert received == [b"fragmented"]
            finally:
                await shutdown_ws_task(ws, task)

    async def test_on_message_concurrent_with_async_iteration(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given one WsSingle with a callback and another with async iteration, When a message is broadcast, Then both receive it."""
        async with basic_server:
            config1 = connection_config_factory(basic_server)
            config2 = connection_config_factory(basic_server)
            received_cb: list[bytes] = []
            received_iter: list[bytes] = []

            def on_message(msg: bytes) -> None:
                received_cb.append(msg)

            ws_cb = WsSingle(config1, on_message=on_message)
            ws_iter = WsSingle(config2)
            task_cb = asyncio.create_task(ws_cb.start())
            try:
                async with ws_iter:
                    await _until(lambda: len(basic_server._clients) >= 2)

                    async def _collector() -> None:
                        async for msg in ws_iter:
                            received_iter.append(msg)
                            if len(received_iter) >= 1:
                                break

                    collect_task = asyncio.create_task(_collector())
                    try:
                        await basic_server.send_to_all_clients(b"shared")
                        await asyncio.wait_for(collect_task, timeout=2.0)
                    finally:
                        if not collect_task.done():
                            collect_task.cancel()
                            await asyncio.gather(collect_task, return_exceptions=True)

                await _until(lambda: b"shared" in received_cb)
                assert received_iter == [b"shared"]
                assert b"shared" in received_cb
            finally:
                await shutdown_ws_task(ws_cb, task_cb)

    async def test_consume_callbacks_state_check(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a running WsSingle, When it is shut down, Then the internal callback consumer exits cleanly."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            ws = WsSingle(config)
            task = asyncio.create_task(ws.start())
            try:
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
            finally:
                await shutdown_ws_task(ws, task)

    async def test_set_on_connect_propagates(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a connected WsSingle, When set_on_connect is called, Then the update propagates to both wrapper and underlying connection."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            async with WsSingle(config) as ws:
                assert ws.get_state() == ConnectionState.CONNECTED
                new_payload = [b'{"sub": "test"}']
                ws.set_on_connect(new_payload)
                assert ws.get_config().on_connect == new_payload
                assert ws._ws_conn is not None
                assert ws._ws_conn.get_config().on_connect == new_payload

    async def test_empty_message_callback(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given an empty payload broadcast, When the callback fires, Then it receives an empty bytes object."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            received: list[bytes] = []

            def on_message(msg: bytes) -> None:
                received.append(msg)

            ws = WsSingle(config, on_message=on_message)
            task = asyncio.create_task(ws.start())
            try:
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                await basic_server.send_to_all_clients(b"")
                await _until(lambda: b"" in received)
                assert b"" in received
            finally:
                await shutdown_ws_task(ws, task)
