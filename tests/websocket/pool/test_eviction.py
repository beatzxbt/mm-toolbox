"""Eviction logic tests for WsPool.

Layer-2 tests for WsPool timed-eviction, monotonic clock usage (M4),
degraded-pool sole-survivor retention (H3), fast-connection selection,
replacement scheduling, and real-server timed eviction.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import pytest

import mm_toolbox.websocket.pool as pool_module
from mm_toolbox.websocket.connection import ConnectionState, WsConnectionConfig
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from tests.websocket.conftest import _until
from tests.websocket.connection.test_native import _native


def noop_message_handler(msg: bytes) -> None:
    """No-op message handler for pool tests."""
    return None


@dataclass
class DummyState:
    """Lightweight connection state stub."""

    latency_ms: float
    is_connected: bool = True


class DummyConn:
    """Minimal connection stub for eviction tests."""

    def __init__(self, conn_id: int, latency_ms: float) -> None:
        self._state = DummyState(latency_ms=latency_ms, is_connected=True)
        self._config = SimpleNamespace(conn_id=conn_id)
        self.closed = False

    def is_connected(self) -> bool:
        return self._state.is_connected

    def get_latency_ms(self) -> float:
        return self._state.latency_ms

    def get_state(self) -> DummyState:
        return self._state

    def get_config(self) -> SimpleNamespace:
        return self._config

    def close(self) -> None:
        self.closed = True
        self._state.is_connected = False


async def _run_one_eviction_tick(pool: WsPool, monkeypatch) -> None:
    """Drive exactly one eviction tick of _timed_operations using mocked monotonic time."""
    times = iter([0, 10, 10, 10])

    def _next_time() -> int:
        return next(times, 10)

    async def _stop_on_sleep(_delay: float) -> None:
        pool._should_stop = True

    monkeypatch.setattr(pool_module, "time_monotonic_s", _next_time)
    monkeypatch.setattr(pool_module.asyncio, "sleep", _stop_on_sleep)
    await pool._timed_operations()


@pytest.mark.asyncio
class TestWsPoolEvictionLogic:
    """Layer-2 tests for eviction logic with mocked latency values and real servers."""

    async def test_eviction_replaces_slowest_connection(self, monkeypatch) -> None:
        """M4: Eviction uses time_monotonic_s and closes only the slowest connection."""
        config = WsPoolConfig(num_connections=3, evict_interval_s=1)
        pool = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=config,
        )
        c1, c2, c3 = DummyConn(1, 50.0), DummyConn(2, 100.0), DummyConn(3, 60.0)
        pool._conns = cast(Any, {1: c1, 2: c2, 3: c3})
        pool._pool_state = ConnectionState.CONNECTED

        await _run_one_eviction_tick(pool, monkeypatch)

        assert 2 not in pool._conns
        assert c2.closed is True
        assert 1 in pool._conns and c1.closed is False
        assert 3 in pool._conns and c3.closed is False

    async def test_fast_connection_selection(self) -> None:
        """Given three connections with different latencies, When the fastest is selected, Then it has the lowest latency."""
        config = WsPoolConfig(num_connections=3, evict_interval_s=1)
        pool = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=config,
        )
        c1, c2, c3 = DummyConn(1, 80.0), DummyConn(2, 30.0), DummyConn(3, 60.0)
        pool._conns = cast(Any, {1: c1, 2: c2, 3: c3})
        pool._update_fast_connection()
        assert pool._fast_conn is c2

    async def test_eviction_with_no_connections(self) -> None:
        """Given an empty pool, When fast selection runs, Then no errors occur and fast_conn is None."""
        config = WsPoolConfig(num_connections=2, evict_interval_s=1)
        pool = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=config,
        )
        pool._conns = {}
        pool._update_fast_connection()
        assert pool._fast_conn is None

    async def test_schedule_replacements_no_loop(self) -> None:
        """Given a pool with no event loop set, When replacement scheduling is triggered, Then it remains safe."""
        config = WsPoolConfig(num_connections=2, evict_interval_s=1)
        pool = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=config,
        )
        pool._loop = None
        pool._schedule_replacements(2)
        assert pool._loop is None

    async def test_real_timed_eviction_replaces_slowest(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a real 2-connection pool with evict_interval_s=1, the slower connection is evicted and replaced while the faster survives."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=True)
            # Keep background pings from overwriting mocked latencies before the 1s eviction tick.
            config.latency_ping_interval_ms = 60_000
            pool_config = WsPoolConfig(num_connections=2, evict_interval_s=1)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                conns = list(pool._conns.values())
                assert len(conns) == 2
                fast_conn, slow_conn = conns[0], conns[1]
                fast_id = fast_conn.get_config().conn_id
                slow_id = slow_conn.get_config().conn_id
                _native._mock_latency(fast_conn, 5.0)
                _native._mock_latency(slow_conn, 500.0)

                # Wait for real 1s monotonic eviction to evict slow_conn and replace it
                await _until(lambda: slow_id not in pool._conns, timeout=3.0)
                assert not slow_conn.is_connected()
                assert fast_id in pool._conns
                assert fast_conn.is_connected()
                await _until(lambda: pool.get_connection_count() == 2, timeout=3.0)
                assert set(pool._conns.keys()) != {fast_id, slow_id}

    async def test_eviction_partial_reconnect_failure(
        self,
        basic_server,
        connection_config_factory,
        monkeypatch,
    ) -> None:
        """Given a pool where replacements initially fail, the pool survives degraded with remaining live sockets."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            pool = await WsPool.new(
                config, on_message=noop_message_handler, pool_config=pool_config
            )
            async with pool:
                original_open = pool._open_new_conn
                call_count = 0

                async def _failing_open(*args, **kwargs):
                    nonlocal call_count
                    call_count += 1
                    if call_count <= 2:
                        raise RuntimeError("blocked")
                    return await original_open(*args, **kwargs)

                monkeypatch.setattr(pool, "_open_new_conn", _failing_open)
                conn = next(iter(pool._conns.values()))
                conn_id = conn.get_config().conn_id
                conn.close()
                pool._conns.pop(conn_id, None)
                pool._update_fast_connection()
                pool._schedule_replacements(1)
                await _until(lambda: call_count >= 1, timeout=2.0)
                assert 0 < pool.get_connection_count() < pool_config.num_connections

    async def test_restart_count_logic(self, monkeypatch) -> None:
        """Driving _timed_operations: pool size 3 evicts 1 slowest; pool size 5 evicts 2 slowest."""
        pool_3 = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=WsPoolConfig(num_connections=3, evict_interval_s=1),
        )
        p3_conns = {
            1: DummyConn(1, 50.0),
            2: DummyConn(2, 100.0),
            3: DummyConn(3, 60.0),
        }
        pool_3._conns = cast(Any, dict(p3_conns))
        pool_3._pool_state = ConnectionState.CONNECTED
        await _run_one_eviction_tick(pool_3, monkeypatch)
        assert set(pool_3._conns.keys()) == {1, 3}
        assert p3_conns[2].closed is True
        assert p3_conns[1].closed is False and p3_conns[3].closed is False

        pool_5 = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=WsPoolConfig(num_connections=5, evict_interval_s=1),
        )
        p5_conns = {
            1: DummyConn(1, 50.0),
            2: DummyConn(2, 100.0),
            3: DummyConn(3, 60.0),
            4: DummyConn(4, 80.0),
            5: DummyConn(5, 30.0),
        }
        pool_5._conns = cast(Any, dict(p5_conns))
        pool_5._pool_state = ConnectionState.CONNECTED
        await _run_one_eviction_tick(pool_5, monkeypatch)
        assert set(pool_5._conns.keys()) == {1, 3, 5}
        assert p5_conns[2].closed is True and p5_conns[4].closed is True
        assert all(not p5_conns[k].closed for k in (1, 3, 5))

    @pytest.mark.parametrize(
        ("num_connections", "surviving_latencies", "expected_survivor_ids"),
        [
            # H3: sole survivor must never be evicted even when restart_count >= 1
            (3, [(1, 100.0)], {1}),
            (5, [(1, 100.0)], {1}),
            # H3: degraded 5-conn pool (restart_count=2) with 2 live sockets evicts only 1, retaining 1 survivor
            (5, [(1, 40.0), (2, 120.0)], {1}),
        ],
    )
    async def test_degraded_pool_retains_at_least_one_survivor(
        self,
        monkeypatch,
        num_connections: int,
        surviving_latencies: list[tuple[int, float]],
        expected_survivor_ids: set[int],
    ) -> None:
        """H3: Periodic eviction always retains at least 1 healthy connection during degraded operation."""
        pool = WsPool(
            config=WsConnectionConfig.default("wss://test", auto_reconnect=True),
            on_message=noop_message_handler,
            pool_config=WsPoolConfig(
                num_connections=num_connections, evict_interval_s=1
            ),
        )
        conns = {cid: DummyConn(cid, lat) for cid, lat in surviving_latencies}
        pool._conns = cast(Any, dict(conns))
        pool._pool_state = ConnectionState.CONNECTED

        await _run_one_eviction_tick(pool, monkeypatch)

        assert set(pool._conns.keys()) == expected_survivor_ids
        assert len(pool._conns) >= 1
        for cid, conn in conns.items():
            assert conn.closed is (cid not in expected_survivor_ids)
        assert pool._fast_conn is not None
