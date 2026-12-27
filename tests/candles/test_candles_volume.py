"""Size thresholds, trade splitting and allocation-free aggregation."""

import math

import pytest

import mm_toolbox.candles.volume as volume_module
from mm_toolbox.candles import VolumeCandles
from mm_toolbox.candles.base import Trade
from tests.candles.bank import (
    VOLUME_SCENARIOS,
    Scenario,
    assert_candle,
    assert_scenario,
    trade,
)


@pytest.mark.parametrize("case", VOLUME_SCENARIOS, ids=lambda case: case.name)
@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.parametrize("replay", [False, True], ids=["stream", "replay"])
def test_volume_scenarios(
    case: Scenario[float], store_trades: bool, replay: bool
) -> None:
    candles = VolumeCandles(case.limit, max(1, len(case.closed)), store_trades)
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
def test_invalid_volume_limit(limit: float) -> None:
    with pytest.raises(ValueError, match="volume_per_bucket"):
        VolumeCandles(limit)


def test_threshold_too_small_to_split_raises() -> None:
    candles = VolumeCandles(1e-300)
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

    monkeypatch.setattr(volume_module, "Trade", counting_trade)
    candles = VolumeCandles(1.0, store_trades=store_trades)
    candles.process_trade(trade(1000, size=2.5))
    assert len(created) == (3 if store_trades else 0)
    for closed in candles:
        assert_candle(closed, (trade(1000),), store_trades)
    assert_candle(candles.latest_candle, (trade(1000, size=0.5),), store_trades)


def test_unsplit_trade_is_stored_by_identity() -> None:
    candles = VolumeCandles(10.0)
    record = trade(1000)
    candles.process_trade(record)
    assert candles.latest_candle.trades[0] is record


def test_nearly_full_decimal_partial_candle_followed_by_large_trade() -> None:
    candles = VolumeCandles(3.0, num_candles=256)
    for i in range(300):
        candles.process_trade(trade(i, size=0.01, price=10.0))
    # 300 * 0.01 leaves ~1.95e-14 residual, below ULP(300.0); must close partial candle cleanly.
    candles.process_trade(trade(300, size=300.0, price=11.0, is_buy=False))

    assert len(candles) == 101
    assert candles.latest_candle.num_trades == 0
    assert candles[0].num_trades == 300
    assert candles[0].buy_size == pytest.approx(3.0, rel=1e-13)
    for idx in range(1, 101):
        assert candles[idx].sell_size == 3.0
        assert candles[idx].num_trades == 1


def test_nextafter_partial_candle_followed_by_multibucket_trade() -> None:
    candles = VolumeCandles(1.0, num_candles=32)
    nearly_full = math.nextafter(math.nextafter(1.0, 0.0), 0.0)
    candles.process_trade(trade(0, size=nearly_full, price=50.0))
    assert len(candles) == 0

    candles.process_trade(trade(1, size=10.0, price=55.0, is_buy=False))
    assert len(candles) == 11
    assert candles[0].buy_size == nearly_full
    assert all(candles[i].sell_size == 1.0 for i in range(1, 11))
    assert candles.latest_candle.num_trades == 0


@pytest.mark.parametrize("trade_size", [10.0, 100.0, 1000.0])
def test_decimal_split_conservation_without_subtraction_drift(
    trade_size: float,
) -> None:
    candles = VolumeCandles(0.1, num_candles=16384, store_trades=False)
    candles.process_trade(trade(0, size=trade_size, price=5.0))
    total_size = math.fsum(c.buy_size for c in candles) + candles.latest_candle.buy_size
    assert total_size == trade_size
    expected_full = int(round(trade_size / 0.1))
    assert (
        len(candles) + (1 if candles.latest_candle.num_trades else 0) == expected_full
    )


def test_volume_threshold_error_is_atomic_on_process_and_initialize() -> None:
    candles = VolumeCandles(1e-300, num_candles=8)
    candles.process_trade(trade(1000, size=5e-301, price=10.0))
    before = candles.latest_candle.copy()

    with pytest.raises(ValueError, match="too small relative"):
        candles.process_trade(trade(2000, size=1.0, price=20.0))

    assert len(candles) == 0
    assert candles.latest_candle == before
    # Stream time was NOT advanced to 2000, so trade at 1500 is accepted!
    candles.process_trade(trade(1500, size=5e-301, price=12.0))
    assert len(candles) == 1

    history_before = [c.copy() for c in candles]
    latest_before = candles.latest_candle.copy()
    with pytest.raises(ValueError, match="too small relative"):
        candles.initialize([trade(1, size=1e-300), trade(2, size=1.0)])
    assert [c for c in candles] == history_before
    assert candles.latest_candle == latest_before
