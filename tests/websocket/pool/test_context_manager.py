"""Async context manager and startup lifecycle tests for WsPool.

Layer-2 tests validating WsPool async context manager semantics:
- Normal startup, exception cleanup, and reentrant usage.
- All-or-nothing startup rollback on rejection or partial failure (including C1).
- M3: Concurrent __aenter__ rejection, close() inside async with still awaiting
  all background tasks in __aexit__, external close() during __aenter__ raising
  RuntimeError instead of CancelledError, and caller cancellation propagating
  CancelledError cleanly.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
from types import SimpleNamespace

import pytest

from mm_toolbox.websocket import pool as pool_module
from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from tests.websocket.conftest import _Connection

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def noop_message_handler(msg: bytes) -> None:
    """No-op message handler for pool tests."""
    return None


@pytest.mark.asyncio
class TestWsPoolContextManager:
    """Layer-2 tests for WsPool async context manager behavior."""

    async def test_context_manager_starts_pool(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool, When entered via async with, Then it starts all connections and exits to DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_state() == ConnectionState.CONNECTED
                assert pool.get_connection_count() == pool_config.num_connections
            assert pool.get_state() == ConnectionState.DISCONNECTED
            assert not pool._tasks

    async def test_context_manager_cleanup_on_exception(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given an exception inside the context body, When raised, Then the pool cleans up and ends in DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            with pytest.raises(ValueError):
                async with pool:
                    raise ValueError("boom")
            assert pool.get_state() == ConnectionState.DISCONNECTED
            assert not pool._tasks

    async def test_context_manager_reentrant_usage(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool, When started and stopped twice, Then each cycle is independent and ends in DISCONNECTED."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            for _ in range(2):
                async with pool:
                    assert pool.get_state() == ConnectionState.CONNECTED
                    assert pool.get_connection_count() == 2
                assert pool.get_state() == ConnectionState.DISCONNECTED
                assert not pool._tasks

    async def test_aenter_raises_when_all_connections_fail(
        self,
        server_reject_connections,
        connection_config_factory,
    ) -> None:
        """Given a rejecting server, __aenter__ fails all-or-nothing with RuntimeError and leaves zero live sockets."""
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
            assert not pool._tasks


@pytest.mark.asyncio
async def test_pool_partial_start_rolls_back_and_cancels_pending_open(monkeypatch):
    created = []
    cancelled = asyncio.Event()
    calls = 0

    async def connect(ringbuffer, config):
        nonlocal calls
        calls += 1
        if calls == 2:
            await asyncio.sleep(0)
            raise OSError("refused")
        if calls == 3:
            try:
                await asyncio.Future()
            finally:
                cancelled.set()
        conn = _Connection(config)
        created.append(conn)
        return conn

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"), pool_config=WsPoolConfig(3, 60)
    )
    with pytest.raises(RuntimeError, match="every WebSocket connection"):
        await pool.__aenter__()
    assert cancelled.is_set()
    assert created and all(not conn.live for conn in created)
    assert pool.get_connection_count() == 0
    assert pool.get_state() == ConnectionState.DISCONNECTED
    assert not pool._opening_tasks
    assert not pool._replacement_tasks
    assert not pool._tasks


@pytest.mark.asyncio
async def test_pool_concurrent_aenter_rejected_without_corrupting_startup(monkeypatch):
    """M3: A concurrent __aenter__ while startup is in progress raises RuntimeError without disrupting the first startup."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def connect(ringbuffer, config):
        entered.set()
        await release.wait()
        return _Connection(config)

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"), pool_config=WsPoolConfig(2, 60)
    )
    first_enter = asyncio.create_task(pool.__aenter__())
    try:
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        with pytest.raises(RuntimeError, match="already starting"):
            await pool.__aenter__()

        release.set()
        entered_pool = await asyncio.wait_for(first_enter, timeout=1.0)
        assert entered_pool is pool
        assert pool.get_state() == ConnectionState.CONNECTED
        assert pool.get_connection_count() == 2
    finally:
        release.set()
        if not first_enter.done():
            first_enter.cancel()
            await asyncio.gather(first_enter, return_exceptions=True)
        await pool.__aexit__(None, None, None)
    assert not pool._tasks


@pytest.mark.asyncio
async def test_pool_close_inside_async_with_still_awaits_owned_tasks(monkeypatch):
    """M3: Calling pool.close() inside async with still awaits cancellation of eviction/replacement tasks on __aexit__."""
    replacement_started = asyncio.Event()

    async def connect(ringbuffer, config):
        return _Connection(config)

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"), pool_config=WsPoolConfig(2, 60)
    )
    captured_tasks: list[asyncio.Task] = []

    async with pool:
        assert pool._eviction_task is not None
        captured_tasks.append(pool._eviction_task)

        # Spawn a slow replacement task that blocks in cleanup briefly
        async def slow_replace():
            replacement_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await asyncio.sleep(0.02)
                raise

        monkeypatch.setattr(pool, "_replace_connection", slow_replace)
        one_conn = next(iter(pool._conns.values()))
        one_conn.close()
        pool._conns.pop(one_conn.get_config().conn_id, None)
        pool._schedule_replacements(1)
        await asyncio.wait_for(replacement_started.wait(), timeout=1.0)
        captured_tasks.extend(pool._replacement_tasks)

        # Close synchronously inside the context body
        pool.close()
        # Tasks have been requested to cancel but may still be unwinding
        assert pool.get_state() == ConnectionState.DISCONNECTED

    # Upon __aexit__ completion, every owned task MUST be fully awaited and done
    assert all(task.done() for task in captured_tasks)
    assert not pool._tasks
    assert not pool._replacement_tasks
    assert not pool._opening_tasks


@pytest.mark.asyncio
async def test_pool_external_close_during_aenter_raises_runtime_error_not_cancelled(
    monkeypatch,
):
    """M3: External pool.close() while __aenter__ is awaiting raises RuntimeError instead of leaking CancelledError."""
    entered = asyncio.Event()

    async def connect(ringbuffer, config):
        entered.set()
        await asyncio.Future()

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"), pool_config=WsPoolConfig(2, 60)
    )
    enter_task = asyncio.create_task(pool.__aenter__())
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    pool.close()
    with pytest.raises(RuntimeError, match="closed during startup"):
        await asyncio.wait_for(enter_task, timeout=1.0)

    assert not pool._starting
    assert not pool._started
    assert not pool._tasks
    assert not pool._opening_tasks
    assert pool.get_state() == ConnectionState.DISCONNECTED


@pytest.mark.asyncio
async def test_pool_partial_failure_aborts_late_picows_handshake_c1():
    """C1 on WsPool: when one socket fails during startup and a sibling handshake finishes late, no zombie socket/task leaks."""
    conn_num = 0
    slow_request_received = asyncio.Event()
    release_slow = asyncio.Event()
    slow_saw_close = asyncio.Event()

    async def mixed_server(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        nonlocal conn_num
        conn_num += 1
        my_id = conn_num
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            if my_id == 1:
                # Immediately reject with HTTP 503 so pool startup fails
                writer.write(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n"
                )
                await writer.drain()
                return
            # Second connection stalls until after pool startup has rolled back
            slow_request_received.set()
            await asyncio.wait_for(release_slow.wait(), timeout=3.0)
            key = ""
            for line in headers.decode("latin1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
                    break
            accept = base64.b64encode(
                hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            payload = b"late-pool-zombie"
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
            slow_saw_close.set()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(mixed_server, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    pool = WsPool(
        WsConnectionConfig.default(
            f"ws://127.0.0.1:{port}",
            auto_reconnect=False,
            latency_ping_interval_ms=50,
        ),
        pool_config=WsPoolConfig(num_connections=2, evict_interval_s=60),
    )
    tasks_before = set(asyncio.all_tasks())
    try:
        with pytest.raises(RuntimeError, match="every WebSocket connection"):
            await pool.__aenter__()

        # Release the stalled sibling handshake AFTER startup failed
        release_slow.set()
        if slow_request_received.is_set():
            await asyncio.wait_for(slow_saw_close.wait(), timeout=2.0)
        await asyncio.sleep(0.05)

        assert pool.get_connection_count() == 0
        assert pool.get_state() == ConnectionState.DISCONNECTED
        assert pool._ringbuffer.is_empty()
        leaked = [t for t in (set(asyncio.all_tasks()) - tasks_before) if not t.done()]
        assert leaked == []
    finally:
        release_slow.set()
        pool.close()
        server.close()
        await server.wait_closed()
