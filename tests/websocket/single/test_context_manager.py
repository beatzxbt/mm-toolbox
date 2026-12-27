"""Async context manager and lifecycle tests for WsSingle.

Layer-2 tests validating WsSingle async context manager semantics,
getter freshness across disconnect/close (M5), close inside on_message (M5),
handshake cancellation cleanup (C1), and shared _connect_task waiter safety (L3).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
from types import SimpleNamespace
from typing import Any, cast

import pytest

import mm_toolbox.websocket.single as single_module
from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _Connection, _until

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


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


class TestWsSingleInterface:
    """Layer-2 tests for WsSingle interface behaviors that do not require a connection."""

    @pytest.fixture
    def config(self) -> WsConnectionConfig:
        return WsConnectionConfig.default("wss://test.com")

    def test_initialization(self, config: WsConnectionConfig) -> None:
        """Given a fresh WsSingle, Then config and state accessors return the expected defaults."""
        ws = WsSingle(config)
        assert ws.get_config() is config
        assert ws.get_state() == ConnectionState.DISCONNECTED
        assert ws.get_connection_count() == 0
        assert ws.get_latency_ms() == 0.0
        assert ws.get_seq_id() == 0

    def test_configuration_updates(self, config: WsConnectionConfig) -> None:
        """Given a WsSingle, When set_on_connect is called, Then the config is updated."""
        ws = WsSingle(config)
        new_messages = [b'{"subscribe": "BTCUSDT"}']
        ws.set_on_connect(new_messages)
        assert ws.get_config().on_connect == new_messages

    def test_operations_when_disconnected(self, config: WsConnectionConfig) -> None:
        """Given a disconnected WsSingle, When send_data or close is called, Then sending raises and close remains safe."""
        ws = WsSingle(config)
        with pytest.raises(RuntimeError, match="disconnected"):
            ws.send_data(b'{"test": "message"}')
        ws.close()
        assert ws.get_state() == ConnectionState.DISCONNECTED


@pytest.mark.asyncio
class TestWsSingleAsyncContextManager:
    """Layer-2 tests for WsSingle async context manager behavior."""

    async def test_async_with_normal_exit(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a local server, When WsSingle is used with async with, Then it connects, sends, and exits to DISCONNECTED cleanly."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            async with WsSingle(config) as ws:
                await wait_for_single_state(
                    ws, ConnectionState.CONNECTED, timeout_s=2.0
                )
                ws.send_data(b"test")
                await _until(lambda: b"test" in basic_server.get_received_messages())
            assert ws.get_state() == ConnectionState.DISCONNECTED

    async def test_async_with_exception_in_body(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given an exception inside the context body, When raised, Then the client cleans up and ends in DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            with pytest.raises(ValueError):
                async with WsSingle(config) as ws:
                    await wait_for_single_state(
                        ws, ConnectionState.CONNECTED, timeout_s=2.0
                    )
                    raise ValueError("test error")
            assert ws.get_state() == ConnectionState.DISCONNECTED

    async def test_async_with_close_exception(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a connection whose close() raises, When the context exits, Then the exception is swallowed and state ends DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            ws = WsSingle(config)
            async with ws:
                await wait_for_single_state(
                    ws, ConnectionState.CONNECTED, timeout_s=2.0
                )

                original_conn = ws._ws_conn
                assert original_conn is not None

                class _CloseFailConn:
                    """Proxy connection that raises on close."""

                    def __init__(self, conn) -> None:
                        self._conn = conn

                    def close(self) -> None:
                        raise RuntimeError("boom")

                    def get_state(self):
                        return self._conn.get_state()

                ws._ws_conn = cast(Any, _CloseFailConn(original_conn))
            original_conn.close()
            ws._ws_conn = original_conn
            assert ws.get_state() == ConnectionState.DISCONNECTED

    async def test_nested_async_contexts(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given two WsSingle instances, When nested in async with blocks, Then both connect and send concurrently without interference."""
        async with basic_server:
            config1 = connection_config_factory(basic_server)
            config2 = connection_config_factory(basic_server)
            async with WsSingle(config1) as ws1:
                async with WsSingle(config2) as ws2:
                    await wait_for_single_state(
                        ws1, ConnectionState.CONNECTED, timeout_s=2.0
                    )
                    await wait_for_single_state(
                        ws2, ConnectionState.CONNECTED, timeout_s=2.0
                    )
                    ws1.send_data(b"1")
                    ws2.send_data(b"2")
                    await _until(
                        lambda: {b"1", b"2"}.issubset(
                            set(basic_server.get_received_messages())
                        )
                    )
            assert ws1.get_state() == ConnectionState.DISCONNECTED
            assert ws2.get_state() == ConnectionState.DISCONNECTED

    async def test_context_manager_with_reconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given auto_reconnect=True, When WsSingle is used with async with, Then it connects and exits cleanly."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=True)
            async with WsSingle(config) as ws:
                await wait_for_single_state(
                    ws, ConnectionState.CONNECTED, timeout_s=2.0
                )
            assert ws.get_state() == ConnectionState.DISCONNECTED

    async def test_aenter_fallback_when_reconnect_fails(
        self,
        basic_server,
        connection_config_factory,
        monkeypatch,
    ) -> None:
        """Given auto_reconnect=True and a failing connect, When __aenter__ runs, Then it raises RuntimeError rather than hanging."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=True)

            async def _raising_reconnect(*args, **kwargs):
                raise RuntimeError("reconnect fail")

            monkeypatch.setattr(
                "mm_toolbox.websocket.connection.ws_connect",
                _raising_reconnect,
            )
            ws = WsSingle(config)
            with pytest.raises(RuntimeError):
                async with ws:
                    pass

    async def test_getters_return_zero_after_disconnect_and_close(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """M5: get_latency_ms() and get_seq_id() return 0.0 / 0 after disconnect or close."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=False)
            ws = WsSingle(config)
            async with ws:
                ws.send_data(b"count-me")
                assert await asyncio.wait_for(anext(ws), timeout=1.0) == b"count-me"
                assert ws.get_seq_id() >= 1
                assert ws.get_latency_ms() > 0.0

                # Underlying disconnect without closing WsSingle
                assert ws._ws_conn is not None
                ws._ws_conn.close()
                assert ws.get_connection_count() == 0
                assert ws.get_seq_id() == 0
                assert ws.get_latency_ms() == 0.0

            assert ws.get_seq_id() == 0
            assert ws.get_latency_ms() == 0.0

    async def test_close_inside_on_message_awaits_owned_tasks(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """M5: Calling ws.close() inside on_message exits start() cleanly with all owned tasks done."""
        async with basic_server:
            received: list[bytes] = []
            ws_holder: list[WsSingle] = []

            def on_message(msg: bytes) -> None:
                received.append(msg)
                ws_holder[0].close()

            config = connection_config_factory(basic_server, auto_reconnect=True)
            ws = WsSingle(config, on_message=on_message)
            ws_holder.append(ws)
            start_task = asyncio.create_task(ws.start())
            try:
                await _until(lambda: ws.get_state() == ConnectionState.CONNECTED)
                reconnect_task = ws._reconnect_task
                assert reconnect_task is not None
                await basic_server.send_to_all_clients(b"stop-now")
                await asyncio.wait_for(start_task, timeout=2.0)
                assert received == [b"stop-now"]
                assert reconnect_task.done()
                assert not ws._tasks
                assert ws.get_state() == ConnectionState.DISCONNECTED
            finally:
                ws.close()
                if not start_task.done():
                    start_task.cancel()
                    await asyncio.gather(start_task, return_exceptions=True)

    async def test_single_handshake_cancellation_aborts_late_completion(self) -> None:
        """C1: Cancelling WsSingle.__aenter__ mid-handshake aborts late HTTP 101 without zombie tasks or frames."""
        request_received = asyncio.Event()
        release_response = asyncio.Event()
        server_saw_close = asyncio.Event()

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
                payload = b"late-single-frame"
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
                await asyncio.wait_for(reader.read(1024), timeout=2.0)
                server_saw_close.set()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

        server = await asyncio.start_server(slow_upgrade_server, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        ws = WsSingle(
            WsConnectionConfig.default(
                f"ws://127.0.0.1:{port}",
                auto_reconnect=False,
                latency_ping_interval_ms=50,
            )
        )
        tasks_before = set(asyncio.all_tasks())
        try:
            enter_task = asyncio.create_task(ws.__aenter__())
            await asyncio.wait_for(request_received.wait(), timeout=2.0)
            enter_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await enter_task

            release_response.set()
            await asyncio.wait_for(server_saw_close.wait(), timeout=2.0)
            await asyncio.sleep(0.05)

            assert ws.get_state() == ConnectionState.DISCONNECTED
            assert ws._ringbuffer.is_empty()
            leaked = [
                t for t in (set(asyncio.all_tasks()) - tasks_before) if not t.done()
            ]
            assert leaked == []
        finally:
            release_response.set()
            ws.close()
            server.close()
            await server.wait_closed()

    async def test_shared_connect_task_cancelling_second_waiter_preserves_live_conn(
        self, monkeypatch
    ) -> None:
        """L3: Cancelling one waiter on a shared _connect_task must not cancel or close the socket returned to another waiter."""
        started = asyncio.Event()
        release = asyncio.Event()
        created: list[_Connection] = []

        async def connect(ringbuffer, config):
            started.set()
            await release.wait()
            conn = _Connection(config)
            created.append(conn)
            return conn

        monkeypatch.setattr(single_module, "WsConnection", SimpleNamespace(new=connect))
        ws = WsSingle(WsConnectionConfig.default("ws://localhost"))
        try:
            waiter1 = asyncio.create_task(ws._connect())
            await asyncio.wait_for(started.wait(), timeout=1.0)
            waiter2 = asyncio.create_task(ws._connect())
            await asyncio.sleep(0)

            # Cancel waiter2 while waiter1 is still awaiting the shared task
            waiter2.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter2

            # Now let the shared connect complete; waiter1 must receive a live connection
            release.set()
            await asyncio.wait_for(waiter1, timeout=1.0)
            assert len(created) == 1
            assert created[0].live is True
            assert ws._ws_conn is created[0]
        finally:
            release.set()
            ws.close()

    async def test_shared_connect_task_post_completion_cancel_preserves_claimed_conn(
        self, monkeypatch
    ) -> None:
        """L3: If waiter1 claims the socket and waiter2 is cancelled on the same tick, the live socket is not closed."""
        started = asyncio.Event()
        release = asyncio.Event()
        created: list[_Connection] = []

        async def connect(ringbuffer, config):
            started.set()
            await release.wait()
            conn = _Connection(config)
            created.append(conn)
            return conn

        monkeypatch.setattr(single_module, "WsConnection", SimpleNamespace(new=connect))
        ws = WsSingle(WsConnectionConfig.default("ws://localhost"))
        try:
            waiter1 = asyncio.create_task(ws._connect())
            await asyncio.wait_for(started.wait(), timeout=1.0)
            waiter2 = asyncio.create_task(ws._connect())
            await asyncio.sleep(0)

            # Release the shared connect task and immediately cancel waiter2 on the same turn
            release.set()
            waiter2.cancel()
            await asyncio.wait_for(waiter1, timeout=1.0)
            with contextlib.suppress(asyncio.CancelledError):
                await waiter2

            assert len(created) == 1
            assert created[0].live is True
            assert ws._ws_conn is created[0]
        finally:
            release.set()
            ws.close()
