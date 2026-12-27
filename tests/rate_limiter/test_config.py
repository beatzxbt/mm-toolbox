"""Configuration boundaries, mutation guards, and documented default policies."""

from __future__ import annotations

from enum import IntEnum
from typing import Any, cast

import pytest

from mm_toolbox.rate_limiter import (
    ConsumeResult,
    RateLimitBurstConfig,
    RateLimiter,
    RateLimiterConfig,
    RateLimitState,
    RateLimitStateConfig,
    SubBucketStrategy,
)

I64_MAX = (1 << 63) - 1
MAX_WINDOW_S = I64_MAX // 1000


def test_default_policies() -> None:
    config = RateLimiterConfig.default(capacity=5, window_s=2)
    assert config.state_config == RateLimitStateConfig(True, 0.75, 0.95)
    assert config.burst_config == RateLimitBurstConfig(False, 0, 0)
    assert config.sub_bucket_strategy is SubBucketStrategy.PER_SECOND


def test_result_types_and_typed_construction() -> None:
    """RateLimitState is an IntEnum and ConsumeResult supports typed construction."""
    assert issubclass(RateLimitState, IntEnum)
    assert int(RateLimitState.NORMAL) == 0
    assert int(RateLimitState.WARNING) == 1
    assert int(RateLimitState.BLOCKED) == 2
    assert int(RateLimitState.OVERRIDE) == 3

    kw_result = ConsumeResult(
        allowed=True,
        state=RateLimitState.NORMAL,
        remaining=4,
        usage=0.2,
    )
    pos_result = ConsumeResult(False, RateLimitState.BLOCKED, 0, 1.0)
    assert kw_result.allowed is True
    assert kw_result.state is RateLimitState.NORMAL
    assert kw_result.remaining == 4
    assert kw_result.usage == 0.2
    assert pos_result.allowed is False
    assert pos_result.state is RateLimitState.BLOCKED


@pytest.mark.parametrize(
    "warning,block",
    [
        (0.0, 0.5),
        (1.0, 0.5),
        (-0.1, 0.5),
        (0.5, 0.0),
        (0.5, 1.0),
        (0.5, 1.1),
        (0.75, 0.75),
        (0.8, 0.7),
        (float("nan"), 0.9),
        (0.5, float("nan")),
        (float("inf"), 0.9),
        (0.5, -float("inf")),
    ],
)
def test_invalid_thresholds(warning: float, block: float) -> None:
    with pytest.raises(ValueError):
        RateLimitStateConfig(True, warning, block)


@pytest.mark.parametrize("max_tokens,max_attempts", [(0, 1), (1, 0), (-1, 2), (2, -1)])
def test_enabled_burst_requires_positive_limits(
    max_tokens: int, max_attempts: int
) -> None:
    with pytest.raises(ValueError):
        RateLimitBurstConfig(True, max_tokens, max_attempts)


@pytest.mark.parametrize(
    "capacity,window_s",
    [
        (0, 1),
        (-1, 1),
        (1, 0),
        (1, -2),
        (I64_MAX + 1, 1),
        (1, MAX_WINDOW_S + 1),
    ],
)
def test_invalid_capacity_or_window(capacity: int, window_s: int) -> None:
    with pytest.raises(ValueError):
        RateLimiterConfig.default(capacity, window_s)


def test_bool_and_wrong_nested_types_rejected() -> None:
    """Booleans, string strategy typos, and invalid nested config types raise TypeError."""
    with pytest.raises(TypeError):
        RateLimiterConfig.default(cast(Any, True), 1)
    with pytest.raises(TypeError):
        RateLimiterConfig.default(1, cast(Any, True))
    with pytest.raises(TypeError):
        RateLimitBurstConfig(True, cast(Any, True), 1)
    with pytest.raises(TypeError):
        RateLimitBurstConfig(True, 1, cast(Any, True))
    with pytest.raises(TypeError):
        RateLimitStateConfig(True, cast(Any, True), 0.9)
    with pytest.raises(TypeError):
        RateLimitStateConfig(True, 0.5, cast(Any, True))
    with pytest.raises(TypeError):
        RateLimiterConfig(
            capacity=10,
            window_s=1,
            state_config=RateLimitStateConfig.default(),
            burst_config=RateLimitBurstConfig.default(),
            sub_bucket_strategy=cast(SubBucketStrategy, "per-second"),
        )
    with pytest.raises(TypeError):
        RateLimiterConfig(
            capacity=10,
            window_s=1,
            state_config=RateLimitStateConfig.default(),
            burst_config=RateLimitBurstConfig.default(),
            sub_bucket_strategy=cast(SubBucketStrategy, "per_second"),
        )
    with pytest.raises(TypeError):
        RateLimiterConfig(
            capacity=10,
            window_s=1,
            state_config=cast(RateLimitStateConfig, {}),
            burst_config=RateLimitBurstConfig.default(),
            sub_bucket_strategy=SubBucketStrategy.DISABLED,
        )
    with pytest.raises(TypeError):
        RateLimiterConfig(
            capacity=10,
            window_s=1,
            state_config=RateLimitStateConfig.default(),
            burst_config=cast(RateLimitBurstConfig, {}),
            sub_bucket_strategy=SubBucketStrategy.DISABLED,
        )


def test_mutated_config_revalidated_by_rate_limiter_constructor() -> None:
    """Mutating config fields after creation cannot bypass native validation."""
    cfg_zero_win = RateLimiterConfig.default(10, 2)
    cfg_zero_win.window_s = 0
    with pytest.raises(ValueError, match="window_s"):
        RateLimiter(cfg_zero_win)

    cfg_neg_win = RateLimiterConfig.default(10, 2)
    cfg_neg_win.window_s = -3
    with pytest.raises(ValueError, match="window_s"):
        RateLimiter(cfg_neg_win)

    cfg_overflow_win = RateLimiterConfig.default(10, 2)
    cfg_overflow_win.window_s = MAX_WINDOW_S + 1
    with pytest.raises(ValueError, match="window_s"):
        RateLimiter(cfg_overflow_win)

    for bad_cap in (0, -1):
        cfg_cap = RateLimiterConfig.default(10, 2)
        cfg_cap.capacity = bad_cap
        with pytest.raises(ValueError, match="capacity"):
            RateLimiter(cfg_cap)

    cfg_inverted_state = RateLimiterConfig.default(10, 2)
    cfg_inverted_state.state_config.warning_threshold = 0.99
    with pytest.raises(ValueError, match="warning_threshold"):
        RateLimiter(cfg_inverted_state)

    cfg_bad_burst = RateLimiterConfig.default(10, 2)
    cfg_bad_burst.burst_config.is_enabled = True
    with pytest.raises(ValueError, match="max_tokens"):
        RateLimiter(cfg_bad_burst)

    cfg_bad_burst_type = RateLimiterConfig.default(10, 2)
    cfg_bad_burst_type.burst_config = cast(RateLimitBurstConfig, {})
    with pytest.raises(TypeError, match="burst_config"):
        RateLimiter(cfg_bad_burst_type)

    cfg_bad_state_type = RateLimiterConfig.default(10, 2)
    cfg_bad_state_type.state_config = cast(RateLimitStateConfig, None)
    with pytest.raises(TypeError, match="state_config"):
        RateLimiter(cfg_bad_state_type)

    cfg_bad_strategy = RateLimiterConfig.default(10, 2)
    cfg_bad_strategy.sub_bucket_strategy = cast(SubBucketStrategy, "per-second")
    with pytest.raises(TypeError, match="sub_bucket_strategy"):
        RateLimiter(cfg_bad_strategy)


@pytest.mark.parametrize("invalid", [None, {}, object()])
def test_native_constructor_rejects_wrong_config_type(invalid: object) -> None:
    # This test deliberately bypasses static typing at the public native boundary.
    with pytest.raises(TypeError, match="config must be RateLimiterConfig"):
        RateLimiter(cast(RateLimiterConfig, invalid))
