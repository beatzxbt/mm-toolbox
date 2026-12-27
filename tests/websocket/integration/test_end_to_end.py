"""End-to-end integration tests for the WebSocket module.

Layer-3 (mini-integration) tests combining WsConnection, WsSingle, and
WsPool with real local servers.

Key coverage:
- Full lifecycle across all layers: connect, send, receive, disconnect.
- Rapid connect/disconnect churn (50 cycles) to detect fd leaks.
- Rejection and retry paths.
- Message flow: 1000-message bursts, large payloads near max_frame_size,
  empty payloads, fragmented messages, and concurrent ping/message traffic.
- Reconnection: multi-cycle auto-reconnect iterator and WsSingle context-manager mode.
- Pool semantics: all-healthy startup, all-or-nothing rejection handling,
  hash deduplication, fastest vs multicast send routing.
- Latency: ping/pong timing updates from the default 1000.0 ms.
- Error resilience: malformed frames, close-while-in-flight, live callback
  exception isolation via ws.start(), and bounded memory growth across 100 cycles.
- Stress: 100-cycle connection churn verifying open FD count stability, and
  sustained throughput over 5-second bursts.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time
import tracemalloc

import pytest

from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket.connection import (
    ConnectionState,
    WsConnection,
)
from mm_toolbox.websocket.pool import WsPool, WsPoolConfig
from mm_toolbox.websocket.single import WsSingle
from tests.websocket.conftest import _until


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _noop_handler(msg: bytes) -> None:
    """No-op message handler for pool tests."""
    return None


def _count_open_fds() -> int:
    """Return the current process's open file descriptor count."""
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    raise RuntimeError("No procfs/devfs fd directory available")


async def _wait_for_single_state(
    ws: WsSingle, expected: ConnectionState, timeout_s: float = 2.0
) -> None:
    """Wait for a WsSingle instance to reach the expected state."""
    await _until(lambda: ws.get_state() == expected, timeout=timeout_s)


# --------------------------------------------------------------------------- #
# Connection Lifecycle
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestConnectionLifecycleE2E:
    """Layer-3 tests covering full connection lifecycle across all layers."""

    async def test_normal_connect_send_receive_disconnect_all_layers(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a local echo server, When WsConnection, WsSingle, and WsPool are exercised in sequence, Then each layer connects, sends, receives, and disconnects cleanly."""
        async with basic_server:
            # --- Layer 1: WsConnection ---
            ringbuffer = BytesRingBuffer(max_capacity=128, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            conn = await WsConnection.new(ringbuffer, config)
            try:
                assert conn.get_state() == ConnectionState.CONNECTED
                conn.send_data(b"hello-conn")
                msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=2.0)
                assert msg == b"hello-conn"
                assert b"hello-conn" in basic_server.get_received_messages()
            finally:
                conn.close()
            assert conn.get_state() == ConnectionState.DISCONNECTED

            # --- Layer 2: WsSingle ---
            single_config = connection_config_factory(basic_server)
            collected_single: list[bytes] = []
            async with WsSingle(single_config) as ws:
                await _wait_for_single_state(ws, ConnectionState.CONNECTED)
                ws.send_data(b"hello-single")

                async def _collect_single() -> None:
                    async for msg in ws:
                        if msg == b"hello-single":
                            collected_single.append(msg)
                            break

                task = asyncio.create_task(_collect_single())
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

            assert collected_single == [b"hello-single"]
            assert b"hello-single" in basic_server.get_received_messages()

            # --- Layer 3: WsPool ---
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            pool_conn_config = connection_config_factory(basic_server)
            pool = await WsPool.new(
                pool_conn_config, on_message=_noop_handler, pool_config=pool_config
            )
            collected_pool: list[bytes] = []
            async with pool:
                assert pool.get_connection_count() == 3
                pool.send_data(b"hello-pool", only_fastest=True)

                async def _collect_pool() -> None:
                    async for msg in pool:
                        if msg == b"hello-pool":
                            collected_pool.append(msg)
                            break

                task = asyncio.create_task(_collect_pool())
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

            assert collected_pool == [b"hello-pool"]
            assert b"hello-pool" in basic_server.get_received_messages()

    async def test_rapid_connect_disconnect_cycles(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a local echo server, When 50 rapid connect/send/close cycles are performed, Then each connection ends in DISCONNECTED."""
        async with basic_server:
            for _ in range(50):
                conn = await connection_factory(basic_server)
                try:
                    conn.send_data(b"ping")
                    await asyncio.wait_for(
                        conn.get_ringbuffer().aconsume(), timeout=2.0
                    )
                finally:
                    conn.close()
                assert conn.get_state() == ConnectionState.DISCONNECTED

    async def test_connection_rejection_and_retry(
        self,
        server_reject_connections,
        connection_config_factory,
    ) -> None:
        """Immediate rejection fails direct open and never yields a dead retry."""
        async with server_reject_connections:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(server_reject_connections)
            with pytest.raises(RuntimeError, match="disconnected"):
                await WsConnection.new(ringbuffer, config)
            conn_iter = WsConnection.new_with_reconnect(ringbuffer, config)
            try:
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(anext(conn_iter), timeout=1.3)
            finally:
                await conn_iter.aclose()


# --------------------------------------------------------------------------- #
# Message Flow
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestMessageFlowE2E:
    """Layer-3 tests for various message flow scenarios."""

    async def test_burst_messages_1000(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a live connection, When 1000 messages are sent rapidly, Then all 1000 echoes are collected without drops."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                collected: list[bytes] = []

                async def _collector() -> None:
                    while len(collected) < 1000:
                        msg = await asyncio.wait_for(
                            conn.get_ringbuffer().aconsume(), timeout=5.0
                        )
                        collected.append(msg)

                task = asyncio.create_task(_collector())
                try:
                    for i in range(1000):
                        conn.send_data(f"msg-{i}".encode("utf-8"))
                        if i % 100 == 0:
                            await asyncio.sleep(0.01)

                    await asyncio.wait_for(task, timeout=15.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                assert len(collected) == 1000
            finally:
                conn.close()

    async def test_large_payloads_near_max_frame_size(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given max_frame_size=1024, When payloads of 1023 and 1024 bytes are sent, Then both round-trip correctly."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            config.max_frame_size = 1024
            conn = await WsConnection.new(ringbuffer, config)
            try:
                payload_1023 = b"x" * 1023
                payload_1024 = b"y" * 1024

                conn.send_data(payload_1023)
                msg1 = await asyncio.wait_for(ringbuffer.aconsume(), timeout=2.0)
                assert msg1 == payload_1023

                conn.send_data(payload_1024)
                msg2 = await asyncio.wait_for(ringbuffer.aconsume(), timeout=2.0)
                assert msg2 == payload_1024
            finally:
                conn.close()

    async def test_empty_payload(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given an empty payload, When sent and echoed, Then the received message is also empty."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                conn.send_data(b"")
                msg = await asyncio.wait_for(
                    conn.get_ringbuffer().aconsume(), timeout=2.0
                )
                assert msg == b""
            finally:
                conn.close()

    async def test_fragmented_messages(
        self,
        server_with_fragmentation,
        connection_config_factory,
    ) -> None:
        """Given a fragmenting server, When messages of varying sizes are sent, Then they reassemble correctly on receipt."""
        async with server_with_fragmentation:
            ringbuffer = BytesRingBuffer(max_capacity=32, only_insert_unique=False)
            config = connection_config_factory(server_with_fragmentation)
            conn = await WsConnection.new(ringbuffer, config)
            try:
                payloads = [b"AB", b"HelloWorld", b"x" * 1000]
                for payload in payloads:
                    conn.send_data(payload)
                    msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=2.0)
                    assert msg == payload
            finally:
                conn.close()

    async def test_messages_during_reconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given auto_reconnect=True, closing conn1 yields a distinct live conn2 that sends and receives messages."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(basic_server, auto_reconnect=True)
            conn_iter = WsConnection.new_with_reconnect(ringbuffer, config)
            seen_conns: list[WsConnection] = []
            try:
                async with asyncio.timeout(5.0):
                    async for conn in conn_iter:
                        seen_conns.append(conn)
                        assert conn.get_state() == ConnectionState.CONNECTED
                        payload = b"before" if len(seen_conns) == 1 else b"after"
                        conn.send_data(payload)
                        echoed = await asyncio.wait_for(
                            ringbuffer.aconsume(), timeout=2.0
                        )
                        assert echoed == payload
                        conn.close()
                        if len(seen_conns) == 2:
                            break
            finally:
                await conn_iter.aclose()

            assert len(seen_conns) == 2
            assert seen_conns[0] is not seen_conns[1]
            assert b"before" in basic_server.get_received_messages()
            assert b"after" in basic_server.get_received_messages()

    async def test_rapid_ping_during_message_burst(
        self,
        basic_server,
        connection_config_factory,
        latency_waiter,
    ) -> None:
        """Given 500 messages sent while latency pings run every 50 ms, Then all messages are collected and connection stays CONNECTED."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=128, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            config.latency_ping_interval_ms = 50
            conn = await WsConnection.new(ringbuffer, config)
            try:
                await latency_waiter(conn, timeout_s=2.0)

                collected: list[bytes] = []

                async def _collector() -> None:
                    while len(collected) < 500:
                        msg = await asyncio.wait_for(ringbuffer.aconsume(), timeout=5.0)
                        collected.append(msg)

                task = asyncio.create_task(_collector())
                try:
                    for i in range(500):
                        conn.send_data(f"burst-{i}".encode("utf-8"))
                        if i % 50 == 0:
                            await asyncio.sleep(0.01)

                    await asyncio.wait_for(task, timeout=10.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

                assert len(collected) == 500
                assert conn.get_state() == ConnectionState.CONNECTED
            finally:
                conn.close()


# --------------------------------------------------------------------------- #
# Reconnection
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestReconnectionE2E:
    """Layer-3 tests for reconnection behavior."""

    async def test_clean_server_close_auto_reconnect(
        self,
        server_send_close_frame,
        connection_config_factory,
    ) -> None:
        """Given a server-initiated close with auto_reconnect=True, the iterator yields a fresh live connection across reconnect."""
        async with server_send_close_frame:
            ringbuffer = BytesRingBuffer(max_capacity=16, only_insert_unique=False)
            config = connection_config_factory(
                server_send_close_frame, auto_reconnect=True
            )
            conn_iter = WsConnection.new_with_reconnect(ringbuffer, config)
            seen_conns: list[WsConnection] = []
            try:
                async with asyncio.timeout(5.0):
                    async for conn in conn_iter:
                        seen_conns.append(conn)
                        assert conn.get_state() == ConnectionState.CONNECTED
                        payload = (
                            b"before-server-close"
                            if len(seen_conns) == 1
                            else b"after-server-close"
                        )
                        conn.send_data(payload)
                        echoed = await asyncio.wait_for(
                            ringbuffer.aconsume(), timeout=2.0
                        )
                        assert echoed == payload
                        if len(seen_conns) == 2:
                            break
                        # Let the server's close frame disconnect conn1 naturally
                        await _until(
                            lambda: conn.get_state() == ConnectionState.DISCONNECTED,
                            timeout=2.0,
                        )
            finally:
                await conn_iter.aclose()

            assert len(seen_conns) == 2
            assert seen_conns[0] is not seen_conns[1]
            assert (
                b"before-server-close"
                in server_send_close_frame.get_received_messages()
            )
            assert (
                b"after-server-close" in server_send_close_frame.get_received_messages()
            )

    async def test_context_manager_with_auto_reconnect(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given WsSingle with auto_reconnect=True, When used in an async with block, Then it connects, sends, and closes cleanly."""
        async with basic_server:
            config = connection_config_factory(basic_server, auto_reconnect=True)
            async with WsSingle(config) as ws:
                await _wait_for_single_state(ws, ConnectionState.CONNECTED)
                ws.send_data(b"auto-reconnect-msg")
                await _until(
                    lambda: (
                        b"auto-reconnect-msg" in basic_server.get_received_messages()
                    )
                )
            assert b"auto-reconnect-msg" in basic_server.get_received_messages()


# --------------------------------------------------------------------------- #
# Pool
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestPoolE2E:
    """Layer-3 tests for WsPool behavior."""

    async def test_pool_all_healthy(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a pool of 5 connections, When started, Then all are CONNECTED and a fastest-only send reaches the server."""
        async with basic_server:
            pool_config = WsPoolConfig(num_connections=5, evict_interval_s=60)
            config = connection_config_factory(basic_server)
            pool = await WsPool.new(
                config, on_message=_noop_handler, pool_config=pool_config
            )
            async with pool:
                assert pool.get_connection_count() == 5
                pool.send_data(b"all-healthy", only_fastest=True)
                await _until(
                    lambda: b"all-healthy" in basic_server.get_received_messages()
                )
                assert b"all-healthy" in basic_server.get_received_messages()

    async def test_pool_all_fail_raises(
        self,
        server_reject_connections,
        connection_config_factory,
    ) -> None:
        """Given a rejecting server, WsPool startup is all-or-nothing, raises RuntimeError, and leaves zero live connections."""
        async with server_reject_connections:
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            config = connection_config_factory(server_reject_connections)
            pool = await WsPool.new(
                config, on_message=_noop_handler, pool_config=pool_config
            )
            with pytest.raises(RuntimeError, match="every WebSocket connection"):
                async with pool:
                    pytest.fail("startup must fail")
            assert pool.get_connection_count() == 0
            assert pool.get_state() == ConnectionState.DISCONNECTED

    async def test_pool_hash_deduplication(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given a multicast send to 3 connections, When the pool iterates, Then only one copy of the message is yielded."""
        async with basic_server:
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            config = connection_config_factory(basic_server)
            pool = await WsPool.new(
                config, on_message=_noop_handler, pool_config=pool_config
            )
            async with pool:
                # Multicast sends to all 3 connections; server echoes all 3
                pool.send_data(b"dedup-test", only_fastest=False)
                await _until(
                    lambda: (
                        basic_server.get_received_messages().count(b"dedup-test") == 3
                    )
                )
                first = await asyncio.wait_for(anext(pool), timeout=2.0)
                assert first == b"dedup-test"
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(anext(pool), timeout=0.3)

    async def test_pool_fastest_vs_multicast(
        self,
        basic_server,
        connection_config_factory,
    ) -> None:
        """Given both routing modes, When send_data is called, Then fastest sends once and multicast sends to every socket."""
        async with basic_server:
            pool_config = WsPoolConfig(num_connections=3, evict_interval_s=60)
            config = connection_config_factory(basic_server)
            pool = await WsPool.new(
                config, on_message=_noop_handler, pool_config=pool_config
            )
            async with pool:
                pool.send_data(b"fastest", only_fastest=True)
                pool.send_data(b"multicast", only_fastest=False)
                await _until(
                    lambda: (
                        basic_server.get_received_messages().count(b"fastest") == 1
                        and basic_server.get_received_messages().count(b"multicast")
                        == 3
                    )
                )
                received = basic_server.get_received_messages()
                assert received.count(b"fastest") == 1
                assert received.count(b"multicast") == 3


# --------------------------------------------------------------------------- #
# Latency
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestLatencyE2E:
    """Layer-3 tests for latency tracking."""

    async def test_normal_ping_pong_latency(
        self,
        basic_server,
        connection_config_factory,
        latency_waiter,
    ) -> None:
        """Given a live connection with 100 ms ping interval, When latency updates, Then it drops below the default 1000.0 ms sentinel."""
        async with basic_server:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(basic_server)
            config.latency_ping_interval_ms = 100
            conn = await WsConnection.new(ringbuffer, config)
            try:
                await latency_waiter(conn, timeout_s=3.0)
                assert conn.get_latency_ms() < 1000.0
            finally:
                conn.close()


# --------------------------------------------------------------------------- #
# Error Resilience
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
class TestErrorResilienceE2E:
    """Layer-3 tests for graceful handling of errors."""

    async def test_malformed_frames(
        self,
        server_send_invalid_frames,
        connection_config_factory,
    ) -> None:
        """Given a server that sends malformed frames, When they arrive, Then the connection gracefully disconnects without crashing."""
        async with server_send_invalid_frames:
            ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
            config = connection_config_factory(server_send_invalid_frames)
            conn = await WsConnection.new(ringbuffer, config)
            try:
                conn.send_data(b"trigger-invalid")
                await _until(lambda: conn.get_state() == ConnectionState.DISCONNECTED)
                assert conn.get_state() == ConnectionState.DISCONNECTED
            finally:
                conn.close()

    async def test_client_close_while_messages_in_flight(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given 1000 in-flight messages, When close() is called immediately, Then no crash occurs and the final state is DISCONNECTED."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                for i in range(1000):
                    conn.send_data(f"flight-{i}".encode("utf-8"))
            finally:
                conn.close()
            await asyncio.sleep(0.05)
            assert conn.get_state() == ConnectionState.DISCONNECTED

    async def test_exception_in_callback(
        self,
        basic_server,
        connection_config_factory,
        caplog,
    ) -> None:
        """Given ws.start() with an on_message callback that raises, the error is logged, the connection stays CONNECTED, and subsequent messages still arrive."""
        async with basic_server:
            config = connection_config_factory(basic_server)
            calls: list[bytes] = []

            def _bad_handler(msg: bytes) -> None:
                calls.append(msg)
                if msg == b"trigger-callback-error":
                    raise ValueError("callback error")

            ws = WsSingle(config, on_message=_bad_handler)
            task = asyncio.create_task(ws.start())
            try:
                with caplog.at_level(
                    logging.ERROR, logger="mm_toolbox.websocket.single"
                ):
                    await _wait_for_single_state(ws, ConnectionState.CONNECTED)
                    ws.send_data(b"trigger-callback-error")
                    ws.send_data(b"after-callback-error")
                    await _until(lambda: len(calls) >= 2)
                assert calls == [b"trigger-callback-error", b"after-callback-error"]
                assert ws.get_state() == ConnectionState.CONNECTED
                assert any(
                    "Error in on_message callback" in rec.message
                    for rec in caplog.records
                )
            finally:
                ws.close()
                await asyncio.wait_for(task, timeout=2.0)

    @pytest.mark.slow
    async def test_memory_leak_check(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given 100 open/close cycles, When memory snapshots are compared, Then growth is bounded below 5 MB."""
        async with basic_server:
            tracemalloc.start()
            try:
                gc.collect()
                before = tracemalloc.take_snapshot()

                for _ in range(100):
                    conn = await connection_factory(basic_server)
                    try:
                        conn.send_data(b"leak-check")
                        await asyncio.wait_for(
                            conn.get_ringbuffer().aconsume(), timeout=2.0
                        )
                    finally:
                        conn.close()
                    await asyncio.sleep(0)

                gc.collect()
                after = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()

            diff = after.compare_to(before, "lineno")
            total_growth = sum(stat.size_diff for stat in diff if stat.size_diff > 0)
            assert total_growth < 5 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Stress
# --------------------------------------------------------------------------- #


@pytest.mark.stress
@pytest.mark.asyncio
class TestStressE2E:
    """Stress/load tests for the WebSocket module."""

    async def test_connection_churn(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given 100 rapid open/close cycles, open process FD count remains bounded (no socket/transport leaks)."""
        async with basic_server:
            # Warm up once to stabilize event loop/server structures before baseline FD reading
            warmup = await connection_factory(basic_server)
            warmup.close()
            await _until(lambda: not basic_server._clients)
            gc.collect()
            initial_fds = _count_open_fds()

            for i in range(100):
                conn = await connection_factory(basic_server)
                try:
                    conn.send_data(f"churn-{i}".encode("utf-8"))
                    await asyncio.wait_for(
                        conn.get_ringbuffer().aconsume(), timeout=2.0
                    )
                finally:
                    conn.close()
                assert conn.get_state() == ConnectionState.DISCONNECTED

            await _until(lambda: not basic_server._clients, timeout=2.0)
            gc.collect()
            final_fds = _count_open_fds()
            assert final_fds - initial_fds <= 4

    async def test_sustained_throughput(
        self,
        basic_server,
        connection_factory,
    ) -> None:
        """Given a 5-second burst of messages, When the collector drains, Then throughput exceeds 10 messages per second."""
        async with basic_server:
            conn = await connection_factory(basic_server)
            try:
                ringbuffer = conn.get_ringbuffer()
                collected: list[bytes] = []

                async def _collector() -> None:
                    while True:
                        try:
                            msg = await asyncio.wait_for(
                                ringbuffer.aconsume(), timeout=1.0
                            )
                            collected.append(msg)
                        except asyncio.TimeoutError:
                            break

                task = asyncio.create_task(_collector())
                try:
                    start = time.monotonic()
                    count = 0
                    while time.monotonic() - start < 5.0:
                        conn.send_data(f"throughput-{count}".encode("utf-8"))
                        count += 1
                        if count % 50 == 0:
                            await asyncio.sleep(0.001)

                    await _until(lambda: len(collected) >= count, timeout=3.0)
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)

                rate = len(collected) / 5.0
                assert rate > 10.0
            finally:
                conn.close()
