"""Configuration validation and forwarding tests for WsConnection.

Layer-1 tests verifying WsConnectionConfig validation bounds, monotonic
collision-free conn_id generation, and config forwarding into ws_connect.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from mm_toolbox.ringbuffer.bytes import BytesRingBuffer
from mm_toolbox.websocket import WsSingle
from mm_toolbox.websocket.connection import (
    DEFAULT_LATENCY_PING_INTERVAL_MS,
    DEFAULT_MAX_FRAME_SIZE,
    DEFAULT_RECEIVE_BUFFER_CAPACITY,
    DEFAULT_RECEIVE_BUFFER_MAX_BYTES,
    WsConnection,
    WsConnectionConfig,
)


def test_default_constants_exported_and_match_defaults():
    config = WsConnectionConfig.default("ws://localhost")
    assert config.max_frame_size == DEFAULT_MAX_FRAME_SIZE == 1_048_576
    assert config.latency_ping_interval_ms == DEFAULT_LATENCY_PING_INTERVAL_MS == 1000
    assert config.receive_buffer_capacity == DEFAULT_RECEIVE_BUFFER_CAPACITY == 4096
    assert (
        config.receive_buffer_max_bytes
        == DEFAULT_RECEIVE_BUFFER_MAX_BYTES
        == 16 * 1024 * 1024
    )


def test_default_receive_limits_are_bounded_and_configurable():
    config = WsConnectionConfig.default("ws://localhost")
    assert config.receive_buffer_capacity == 4096
    assert config.receive_buffer_max_bytes == 16 * 1024 * 1024
    custom = WsConnectionConfig.default(
        "ws://localhost",
        receive_buffer_capacity=512,
        receive_buffer_max_bytes=2 * 1024 * 1024,
    )
    assert custom.receive_buffer_capacity == 512
    assert custom.receive_buffer_max_bytes == 2 * 1024 * 1024


def test_default_conn_ids_are_strictly_unique_and_monotonic():
    """H2: Default conn_id generation uses a monotonic counter with zero collisions."""
    ids = [WsConnectionConfig.default("ws://localhost").conn_id for _ in range(1000)]
    assert len(set(ids)) == 1000
    assert all(cid > 0 for cid in ids)
    assert ids == sorted(ids)


@pytest.mark.parametrize(
    "options",
    [
        {"receive_buffer_capacity": 0},
        {"receive_buffer_capacity": -1},
        {"receive_buffer_capacity": 1.5},
        {"receive_buffer_capacity": True},
        {"receive_buffer_capacity": False},
        {"receive_buffer_capacity": 2**31},
        {"receive_buffer_max_bytes": 0},
        {"receive_buffer_max_bytes": 1024},
        {"receive_buffer_max_bytes": sys.maxsize + 1},
        {"max_frame_size": 1, "receive_buffer_max_bytes": True},
        {"max_frame_size": 1, "receive_buffer_max_bytes": False},
    ],
)
def test_invalid_receive_limits_are_rejected(options: dict[str, Any]):
    with pytest.raises(ValueError, match="receive_buffer"):
        WsConnectionConfig.default("ws://localhost", **options)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("max_frame_size", 0),
        ("max_frame_size", -1),
        ("max_frame_size", True),
        ("max_frame_size", False),
        ("max_frame_size", 1.5),
        ("max_frame_size", 2**31),
        ("latency_ping_interval_ms", 0),
        ("latency_ping_interval_ms", -10),
        ("latency_ping_interval_ms", True),
        ("latency_ping_interval_ms", False),
        ("latency_ping_interval_ms", 1.5),
        ("latency_ping_interval_ms", 2**31),
    ],
)
def test_invalid_frame_size_and_ping_interval_rejected(field_name: str, bad_value: Any):
    """L1: max_frame_size and latency_ping_interval_ms require positive 32-bit ints (not bools/floats)."""
    kwargs: dict[str, Any] = {field_name: bad_value}
    if field_name == "max_frame_size" and type(bad_value) is int and bad_value > 0:
        kwargs["receive_buffer_max_bytes"] = bad_value
    with pytest.raises(ValueError, match=field_name):
        WsConnectionConfig.default("ws://localhost", **kwargs)


def test_max_32bit_frame_size_and_ping_interval_accepted():
    """L1: 0x7FFFFFFF upper bound is accepted for max_frame_size and latency_ping_interval_ms."""
    cfg = WsConnectionConfig.default(
        "ws://localhost",
        max_frame_size=0x7FFFFFFF,
        latency_ping_interval_ms=0x7FFFFFFF,
        receive_buffer_max_bytes=0x7FFFFFFF,
    )
    assert cfg.max_frame_size == 0x7FFFFFFF
    assert cfg.latency_ping_interval_ms == 0x7FFFFFFF


def test_huge_valid_byte_budget_does_not_overflow_watermarks():
    config = WsConnectionConfig.default(
        "ws://localhost", receive_buffer_max_bytes=sys.maxsize
    )
    client = WsSingle(config)
    try:
        client._ringbuffer.insert(b"small")
        assert not client._ringbuffer.is_reading_paused()
        assert client._ringbuffer.consume() == b"small"
    finally:
        client.close()


class TestWsConnectionConfigForwarding:
    """Layer-1 tests for config field forwarding from WsConnection to ws_connect."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", ["ws://test.com/ws", "wss://test.com/ws"])
    async def test_new_forwards_max_frame_size(self, monkeypatch, url: str) -> None:
        """Given a custom max_frame_size in config, When WsConnection.new is called, Then that value is passed to ws_connect."""
        captured: dict[str, object] = {}

        async def fake_ws_connect(
            *,
            ws_listener_factory,
            url: str,
            max_frame_size: int,
            use_aiofastnet: bool,
        ):
            captured["ws_listener_factory"] = ws_listener_factory
            captured["url"] = url
            captured["max_frame_size"] = max_frame_size
            captured["use_aiofastnet"] = use_aiofastnet

            class Listener:
                def is_connected(self):
                    return True

            listener = Listener()
            captured["listener"] = listener
            return object(), listener

        monkeypatch.setattr(
            "mm_toolbox.websocket.connection.ws_connect", fake_ws_connect
        )

        ringbuffer = BytesRingBuffer(max_capacity=8, only_insert_unique=False)
        config = WsConnectionConfig.default(
            url,
            max_frame_size=2048,
        )
        listener = await WsConnection.new(ringbuffer, config)

        assert listener is captured["listener"]
        assert callable(captured["ws_listener_factory"])
        assert captured["url"] == url
        assert captured["max_frame_size"] == 2048
        assert captured["use_aiofastnet"] is False
