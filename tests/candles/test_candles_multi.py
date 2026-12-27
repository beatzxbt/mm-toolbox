"""Competing duration, tick and size triggers, including split-trade delivery."""

import math

import pytest

import mm_toolbox.candles.multi as multi_module
from mm_toolbox.candles import MultiCandles
from mm_toolbox.candles.base import Trade
from tests.candles.bank import (
    MULTI_SCENARIOS,
    MultiLimits,
    Scenario,
    assert_candle,
    assert_scenario,
    trade,
)


@pytest.mark.parametrize("case", MULTI_SCENARIOS, ids=lambda case: case.name)
@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.parametrize("replay", [False, True], ids=["stream", "replay"])
def test_multi_scenarios(
    case: Scenario[MultiLimits], store_trades: bool, replay: bool
) -> None:
    limit = case.limit
    candles = MultiCandles(
        limit.seconds, limit.ticks, limit.size, max(1, len(case.closed)), store_trades
    )
    if replay:
        if case.trades:
            candles.initialize(list(case.trades))
        else:
            with pytest.raises(ValueError, match="empty"):
                candles.initialize([])
    else:
        for record in case.trades:
            candles.process_trade(record)
    assert_scenario(candles, case, store_trades)


@pytest.mark.parametrize("limit", [0.0, -1.0, math.nan, math.inf, -math.inf])
def test_invalid_duration_and_size_limits(limit: float) -> None:
    with pytest.raises(ValueError, match="max_duration_secs"):
        MultiCandles(limit, 2, 1.0)
    with pytest.raises(ValueError, match="max_size"):
        MultiCandles(1.0, 2, limit)


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_tick_limit(limit: int) -> None:
    with pytest.raises(ValueError, match="max_ticks"):
        MultiCandles(1.0, limit, 1.0)


def test_duration_conversion_overflow_raises() -> None:
    with pytest.raises(ValueError, match="max_duration_secs"):
        MultiCandles(1e308, 2, 1.0)


def test_threshold_too_small_to_split_raises() -> None:
    candles = MultiCandles(10.0, 100, 1e-300)
    with pytest.raises(ValueError, match="too small relative"):
        candles.process_trade(trade(1000))


@pytest.mark.parametrize("store_trades", [False, True])
def test_split_trade_allocation_respects_storage(
    monkeypatch: pytest.MonkeyPatch, store_trades: bool
) -> None:
    created: list[Trade] = []

    def counting_trade(time_ms: int, is_buy: bool, price: float, size: float) -> Trade:
        record = Trade(time_ms, is_buy, price, size)
        created.append(record)
        return record

    monkeypatch.setattr(multi_module, "Trade", counting_trade)
    candles = MultiCandles(10.0, 100, 1.0, store_trades=store_trades)
    candles.process_trade(trade(1000, size=2.5))
    assert len(created) == (3 if store_trades else 0)
    for closed in candles:
        assert_candle(closed, (trade(1000),), store_trades)
    assert_candle(candles.latest_candle, (trade(1000, size=0.5),), store_trades)


def test_unsplit_trade_is_stored_by_identity() -> None:
    candles = MultiCandles(10.0, 100, 10.0)
    record = trade(1000)
    candles.process_trade(record)
    assert candles.latest_candle.trades[0] is record


@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.asyncio
async def test_one_oversized_trade_queues_each_closed_chunk(store_trades: bool) -> None:
    candles = MultiCandles(10.0, 10, 1.0, store_trades=store_trades)
    candles.process_trade(trade(1000, size=3.5))
    for i in range(3):
        closed = await anext(candles)
        assert closed is candles[i]
        assert_candle(closed, (trade(1000),), store_trades)
    assert_candle(candles.latest_candle, (trade(1000, size=0.5),), store_trades)


def test_nearly_full_decimal_partial_candle_followed_by_large_trade() -> None:
    candles = MultiCandles(1e9, 10000, 3.0, num_candles=256)
    for i in range(300):
        candles.process_trade(trade(i, size=0.01, price=10.0))
    candles.process_trade(trade(300, size=300.0, price=11.0, is_buy=False))

    assert len(candles) == 101
    assert candles.latest_candle.num_trades == 0
    assert candles[0].num_trades == 300
    assert candles[0].buy_size == pytest.approx(3.0, rel=1e-13)
    for idx in range(1, 101):
        assert candles[idx].sell_size == 3.0


def test_nextafter_partial_candle_followed_by_multibucket_trade() -> None:
    candles = MultiCandles(1e9, 10000, 1.0, num_candles=32)
    nearly_full = math.nextafter(math.nextafter(1.0, 0.0), 0.0)
    candles.process_trade(trade(0, size=nearly_full, price=50.0))
    assert len(candles) == 0

    candles.process_trade(trade(1, size=10.0, price=55.0, is_buy=False))
    assert len(candles) == 11
    assert candles[0].buy_size == nearly_full
    assert all(candles[i].sell_size == 1.0 for i in range(1, 11))
    assert candles.latest_candle.num_trades == 0


def test_multi_decimal_split_conservation() -> None:
    candles = MultiCandles(1e9, 100000, 0.1, num_candles=16384, store_trades=False)
    candles.process_trade(trade(0, size=1000.0, price=5.0))
    total_size = math.fsum(c.buy_size for c in candles) + candles.latest_candle.buy_size
    assert total_size == 1000.0
    assert len(candles) + (1 if candles.latest_candle.num_trades else 0) == 10000


def test_multi_threshold_error_is_atomic_on_process_and_initialize() -> None:
    candles = MultiCandles(1000.0, 100, 1e-300, num_candles=8)
    candles.process_trade(trade(1000, size=5e-301, price=10.0))
    before = candles.latest_candle.copy()

    with pytest.raises(ValueError, match="too small relative"):
        candles.process_trade(trade(2000, size=1.0, price=20.0))

    assert len(candles) == 0
    assert candles.latest_candle == before
    candles.process_trade(trade(1500, size=5e-301, price=12.0))
    assert len(candles) == 1

    history_before = [c.copy() for c in candles]
    latest_before = candles.latest_candle.copy()
    with pytest.raises(ValueError, match="too small relative"):
        candles.initialize([trade(1, size=1e-300), trade(2, size=1.0)])
    assert [c for c in candles] == history_before
    assert candles.latest_candle == latest_before


def test_multi_duration_precision_above_2_pow_53() -> None:
    candles = MultiCandles(0.001, 100, 100.0)
    base_ts = 1 << 53
    candles.process_trade(trade(base_ts, price=10.0))
    # 1 ms later above 2**53 would be 0.0 in float64; exact integer subtraction must close.
    candles.process_trade(trade(base_ts + 1, price=11.0))
    assert len(candles) == 1
    assert candles[0].open_time_ms == base_ts
    assert candles.latest_candle.open_time_ms == base_ts + 1
