"""Connection management tests for WsPool.

Layer-2 tests validating WsPool interface behaviors, callback signature
validation (M6), connection lifecycle, pool-local conn_id uniqueness (H2),
outage recovery, and auto_reconnect=False shutdown (H1).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from mm_toolbox.websocket import pool as pool_module
from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from tests.websocket.conftest import _Connection, _until


def noop_message_handler(msg: bytes) -> None:
    """No-op message handler for pool tests."""
    return None


class _SyncCallableHandler:
    def __call__(self, msg: bytes) -> None:
        return None


class _AsyncCallableHandler:
    async def __call__(self, msg: bytes) -> None:
        return None


class TestWsPoolInterface:
    """Layer-2 tests for WsPool interface behaviors without starting connections."""

    @pytest.fixture
    def config(self) -> WsConnectionConfig:
        return WsConnectionConfig.default("wss://test.com")

    def test_initialization(self, config: WsConnectionConfig) -> None:
        """Given a fresh WsPool, Then state is DISCONNECTED and connection count is zero."""
        pool = WsPool(config, on_message=noop_message_handler)
        assert pool.get_state() == ConnectionState.DISCONNECTED
        assert pool.get_connection_count() == 0

    def test_callback_validation(self, config: WsConnectionConfig) -> None:
        """M6: Valid sync single-positional-bytes callables succeed; async, kw-only, varargs, and bad annotations fail."""

        def pos_only_cb(msg: bytes, /) -> None:
            return None

        def default_cb(msg: bytes = b"") -> None:
            return None

        for valid_cb in (
            noop_message_handler,
            pos_only_cb,
            default_cb,
            _SyncCallableHandler(),
        ):
            WsPool(config, on_message=valid_cb)

        def invalid_no_args() -> None:
            return None

        def invalid_two_args(_a: bytes, _b: bytes) -> None:
            return None

        def invalid_unannotated(_msg) -> None:
            return None

        def invalid_str(_msg: str) -> None:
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
            invalid_str,
            invalid_kwonly,
            invalid_varargs,
            invalid_varkwargs,
            invalid_async,
            _AsyncCallableHandler(),
            42,
        ]
        for bad_cb in invalid_cases:
            with pytest.raises(ValueError):
                WsPool(config, on_message=bad_cb)

    def test_configuration_updates(self, config: WsConnectionConfig) -> None:
        """Given a pool, When set_on_connect is called, Then the config is updated."""
        pool = WsPool(config, on_message=noop_message_handler)
        new_messages = [b'{"subscribe": "ETHUSDT"}']
        pool.set_on_connect(new_messages)
        assert pool._config.on_connect == new_messages

    def test_operations_when_disconnected(self, config: WsConnectionConfig) -> None:
        """Given a disconnected pool, When send_data is called, Then RuntimeError is raised."""
        pool = WsPool(config, on_message=noop_message_handler)
        with pytest.raises(RuntimeError):
            pool.send_data(b'{"test": "message"}')
        pool.close()


@pytest.mark.asyncio
class TestWsPoolConnectionManagement:
    """Layer-2 tests for pool connection lifecycle behavior."""

    async def test_pool_opens_num_connections(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool configured for N connections, When started, Then exactly N connections are reported healthy."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_connection_count() == pool_config.num_connections

    async def test_pool_adds_connection_to_pool(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a started pool, When connections are established, Then they are stored in the internal map."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert len(pool._conns) == pool_config.num_connections

    async def test_pool_removes_failed_connection(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool with an active connection, When that connection is closed and removed, Then the fastest connection updates."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                conn = next(iter(pool._conns.values()))
                conn.close()
                pool._conns.pop(conn.get_config().conn_id, None)
                pool._update_fast_connection()
                assert conn not in pool._conns.values()
                assert pool._fast_conn is not conn

    async def test_pool_concurrent_connection_setup(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool configured for 4 connections, When started, Then all 4 initialise concurrently without deadlock."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=4, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_connection_count() == pool_config.num_connections


@pytest.mark.asyncio
async def test_pool_open_guarantees_unique_conn_ids_even_on_factory_collision(
    monkeypatch,
):
    """H2: Even if WsConnectionConfig.default collides on conn_id, WsPool never overwrites a live socket."""
    opened: list[_Connection] = []

    def colliding_default(wss_url: str, **kwargs: Any) -> WsConnectionConfig:
        return WsConnectionConfig(
            conn_id=999,
            wss_url=wss_url,
            on_connect=kwargs.get("on_connect") or [],
            auto_reconnect=(
                kwargs["auto_reconnect"]
                if kwargs.get("auto_reconnect") is not None
                else True
            ),
            max_frame_size=kwargs.get("max_frame_size") or 1_048_576,
            latency_ping_interval_ms=kwargs.get("latency_ping_interval_ms") or 1000,
            receive_buffer_capacity=kwargs.get("receive_buffer_capacity") or 4096,
            receive_buffer_max_bytes=kwargs.get("receive_buffer_max_bytes")
            or 16 * 1024 * 1024,
        )

    async def connect(ringbuffer, config):
        await asyncio.sleep(0)
        conn = _Connection(config)
        opened.append(conn)
        return conn

    monkeypatch.setattr(
        pool_module,
        "WsConnectionConfig",
        SimpleNamespace(default=colliding_default),
    )
    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))

    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"),
        pool_config=WsPoolConfig(num_connections=4, evict_interval_s=60),
    )
    async with pool:
        assert len(opened) == 4
        assert len(pool._conns) == 4
        assert pool.get_connection_count() == 4
        assert set(pool._conns.values()) == set(opened)
        # Every stored key matches its connection's config.conn_id
        for key, conn in pool._conns.items():
            assert conn.get_config().conn_id == key


@pytest.mark.asyncio
async def test_pool_recovers_after_every_socket_is_lost(monkeypatch):
    accepting = True
    attempts = 0

    async def connect(ringbuffer, config):
        nonlocal attempts
        attempts += 1
        if not accepting:
            raise OSError("outage")
        return _Connection(config)

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    pool = WsPool(
        WsConnectionConfig.default("ws://localhost"), pool_config=WsPoolConfig(2, 60)
    )
    async with pool:
        accepting = False
        for conn in pool._conns.values():
            conn.close()
        await _until(lambda: attempts >= 4)
        assert pool.get_connection_count() == 0
        assert pool.get_state() == ConnectionState.CONNECTING
        assert len(pool._replacement_tasks) == 2
        accepting = True
        await _until(lambda: pool.get_connection_count() == 2)
        assert pool.get_state() == ConnectionState.CONNECTED
    assert not pool._replacement_tasks
    assert not pool._tasks
    assert pool._eviction_task is None


@pytest.mark.asyncio
async def test_pool_no_recovery_when_disabled(monkeypatch):
    """H1: With auto_reconnect=False, when all sockets die, _timed_operations stops the ringbuffer and exits cleanly."""
    attempts = 0

    async def connect(ringbuffer, config):
        nonlocal attempts
        attempts += 1
        return _Connection(config)

    monkeypatch.setattr(pool_module, "WsConnection", SimpleNamespace(new=connect))
    config = WsConnectionConfig.default("ws://localhost", auto_reconnect=False)
    async with WsPool(config, pool_config=WsPoolConfig(2, 60)) as pool:
        assert attempts == 2
        eviction_task = pool._eviction_task
        assert eviction_task is not None
        for conn in pool._conns.values():
            conn.close()

        await asyncio.wait_for(eviction_task, timeout=1.0)
        assert pool.get_connection_count() == 0
        assert pool.get_state() == ConnectionState.DISCONNECTED
        assert not pool._replacement_tasks
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(pool), timeout=0.5)
        assert attempts == 2
