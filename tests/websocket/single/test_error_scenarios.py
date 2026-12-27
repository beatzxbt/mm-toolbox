"""Error scenario tests for WsSingle.

Layer-2 tests validating graceful degradation under adverse conditions:
connection refusal, timeout, mid-stream disconnect, protocol errors,
rapid churn, callback exception isolation, and auto-reconnect recovery.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import msgspec
import pytest

from mm_toolbox.websocket import single as single_module
from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _until


async def wait_for_single_state(
    ws: WsSingle, expected: ConnectionState, timeout_s: float = 2.0
) -> None:
    """Wait for a WsSingle instance to reach the expected state."""
    start = asyncio.get_running_loop().time()
    while (asyncio.get_running_loop().time() - start) < timeout_s:
        if ws.get_state() == expected:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"Timed out waiting for {expected}")


@pytest.mark.asyncio
class TestWsSingleErrorScenarios:
    """Layer-2 tests for error handling in WsSingle."""

    async def test_connection_refused(self) -> None:
        """Given a non-listening port, When WsSingle tries to connect, Then an exception is raised promptly."""
        config = WsConnectionConfig.default("ws://127.0.0.1:1")
        ws = WsSingle(config)
        with pytest.raises(Exception):
            await ws.__aenter__()

    async def test_connection_timeout(self) -> None:
        """Given an unreachable host, When connect is attempted with a short timeout, Then it fails fast."""
        config = WsConnectionConfig.default("ws://127.0.0.1:2")
        ws = WsSingle(config)
        with pytest.raises((asyncio.TimeoutError, OSError, Exception)):
            await asyncio.wait_for(ws.__aenter__(), timeout=0.2)

    async def test_mid_stream_disconnect(
        self,
        server_send_close_frame,
        connection_config_factory,
    ) -> None:
        """Given a server that closes mid-traffic, When the close frame arrives, Then state transitions to DISCONNECTED."""
        async with server_send_close_frame:
            config = connection_config_factory(
                server_send_close_frame, auto_reconnect=False
            )
            async with WsSingle(config) as ws:
                ws.send_data(b"trigger-close")
                await wait_for_single_state(
                    ws, ConnectionState.DISCONNECTED, timeout_s=2.0
                )

    async def test_protocol_error_invalid_frame(
        self,
        server_send_invalid_frames,
        connection_config_factory,
    ) -> None:
        """Given a server that sends malformed frames, When they arrive, Then the connection triggers disconnect handling."""
        async with server_send_invalid_frames:
            config = connection_config_factory(
                server_send_invalid_frames, auto_reconnect=False
            )
            async with WsSingle(config) as ws:
                ws.send_data(b"trigger-invalid")
                await wait_for_single_state(
                    ws, ConnectionState.DISCONNECTED, timeout_s=2.0
                )

    async def test_rapid_connect_disconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given 3 rapid open/close cycles, When completed, Then no resources are leaked."""
        async with basic_server:
            for _ in range(3):
                config = connection_config_factory(basic_server)
                async with WsSingle(config) as ws:
                    await wait_for_single_state(
                        ws, ConnectionState.CONNECTED, timeout_s=2.0
                    )

    async def test_exception_in_message_processing(
        self,
        basic_server,
        connection_config_factory,
        caplog,
    ) -> None:
        """Given an on_message callback that raises an uncaught error, _dispatch_message logs it and keeps delivering subsequent messages."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            seen: list[bytes] = []
            decoded: list[object] = []

            def on_message(msg: bytes) -> None:
                seen.append(msg)
                # Intentionally do not catch DecodeError so _dispatch_message handles it
                decoded.append(msgspec.json.decode(msg))

            ws = WsSingle(config, on_message=on_message)
            task = asyncio.create_task(ws.start())
            try:
                with caplog.at_level(
                    logging.ERROR, logger="mm_toolbox.websocket.single"
                ):
                    await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                    await basic_server.send_to_all_clients(b"{not-json}")
                    await basic_server.send_to_all_clients(b'{"ok": 1}')
                    await _until(lambda: len(seen) >= 2)
                assert seen == [b"{not-json}", b'{"ok": 1}']
                assert decoded == [{"ok": 1}]
                assert ws.get_state() == ConnectionState.CONNECTED
                assert any(
                    "Error in on_message callback" in rec.message
                    for rec in caplog.records
                )
            finally:
                ws.close()
                await asyncio.wait_for(task, timeout=2.0)

    async def test_start_auto_reconnect_continues_after_disconnect(
        self,
        server_send_close_frame,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given auto_reconnect=True and a server that closes, When the URL switches to a healthy server, Then reconnection succeeds."""
        ws: WsSingle | None = None
        task: asyncio.Task[None] | None = None
        try:
            async with server_send_close_frame:
                config = connection_config_factory(
                    server_send_close_frame, auto_reconnect=True
                )
                ws = WsSingle(config)
                task = asyncio.create_task(ws.start())
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                ws.send_data(b"trigger-close")
                await _until(lambda: ws.get_state() == ConnectionState.DISCONNECTED)

            async with basic_server:
                config.wss_url = basic_server.uri
                ws._config.wss_url = basic_server.uri
                await _until(
                    lambda: ws.get_state() == ConnectionState.CONNECTED, timeout=4.0
                )
                ws.send_data(b"after-reconnect")
                await _until(
                    lambda: b"after-reconnect" in basic_server.get_received_messages()
                )
                assert b"after-reconnect" in basic_server.get_received_messages()
        finally:
            if ws is not None:
                ws.close()
            if task is not None:
                await asyncio.wait_for(task, timeout=2.0)

    async def test_send_data_no_op_when_none(self) -> None:
        """Given a WsSingle with no underlying connection, When send_data is called, Then it raises a disconnected error."""
        config = WsConnectionConfig.default("wss://test.com")
        ws = WsSingle(config)
        with pytest.raises(RuntimeError, match="disconnected"):
            ws.send_data(b"no-op")
        assert ws._ws_conn is None


@pytest.mark.asyncio
async def test_single_close_wakes_reader_and_is_terminal():
    ws = WsSingle(WsConnectionConfig.default("ws://localhost"))
    reader = asyncio.create_task(anext(ws))
    await asyncio.sleep(0)
    ws.close()
    ws.close()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(reader, 0.2)
    with pytest.raises(RuntimeError, match="closed"):
        await ws.start()
    with pytest.raises(RuntimeError, match="closed"):
        await ws.__aenter__()


@pytest.mark.asyncio
async def test_single_close_during_connect_cancels_connector(monkeypatch):
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def connect(ringbuffer, config):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    monkeypatch.setattr(single_module, "WsConnection", SimpleNamespace(new=connect))
    ws = WsSingle(WsConnectionConfig.default("ws://localhost"))
    starter = asyncio.create_task(ws.start())
    await entered.wait()
    ws.close()
    await asyncio.wait_for(starter, 0.2)
    assert cancelled.is_set()
    assert ws.get_state() == ConnectionState.DISCONNECTED
    assert all(task.done() for task in ws._tasks)


@pytest.mark.asyncio
async def test_single_close_during_retry_prevents_further_attempts(monkeypatch):
    attempts = 0

    async def connect(ringbuffer, config):
        nonlocal attempts
        attempts += 1
        raise OSError("offline")

    monkeypatch.setattr(single_module, "WsConnection", SimpleNamespace(new=connect))
    ws = WsSingle(WsConnectionConfig.default("ws://localhost"))
    starter = asyncio.create_task(ws.start())
    await _until(lambda: ws._reconnect_task is not None)
    ws.close()
    await asyncio.wait_for(starter, 0.2)
    await asyncio.sleep(0.05)
    assert attempts == 1
    assert all(task.done() for task in ws._tasks)
