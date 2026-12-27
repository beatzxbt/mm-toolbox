"""Event-time buckets, boundary ownership, gaps and replay anchoring."""

import math

import pytest

from mm_toolbox.candles import TimeCandles
from tests.candles.bank import TIME_SCENARIOS, Scenario, assert_scenario, trade


@pytest.mark.parametrize("case", TIME_SCENARIOS, ids=lambda case: case.name)
@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.parametrize("replay", [False, True], ids=["stream", "replay"])
def test_time_scenarios(
    case: Scenario[float], store_trades: bool, replay: bool
) -> None:
    candles = TimeCandles(case.limit, max(1, len(case.closed)), store_trades)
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


@pytest.mark.parametrize("limit", [0.0, -1.0, math.nan, math.inf, -math.inf, 1e308])
def test_invalid_time_limit(limit: float) -> None:
    with pytest.raises(ValueError):
        TimeCandles(limit)


def test_interval_below_timestamp_precision_raises() -> None:
    candles = TimeCandles(1e-20)
    with pytest.raises(ValueError, match="timestamp precision"):
        candles.process_trade(trade(1000))


@pytest.mark.parametrize("duration_s", [0.0001, 0.0003, 1.0 / 6.0])
def test_non_binary_durations_at_unix_ms_timestamps_do_not_raise(
    duration_s: float,
) -> None:
    candles = TimeCandles(duration_s, num_candles=1024)
    base_ms = 1_712_150_000_000
    for step in range(500):
        candles.process_trade(trade(base_ms + step * 3, price=100.0 + step * 0.01))
    # Large sparse gap also advances cleanly without spurious ValueError.
    candles.process_trade(trade(base_ms + 10_000_000, price=120.0))
    assert len(candles) > 0
    for candle in candles:
        assert type(candle.open_time_ms) is int
        assert type(candle.close_time_ms) is int
    assert type(candles.latest_candle.open_time_ms) is int
    assert candles.latest_candle.open_time_ms == base_ms + 10_000_000


def test_time_boundary_overflow_raises_atomically_without_inf_lockup() -> None:
    candles = TimeCandles(1e305)
    candles.process_trade(trade(0, price=100.0, size=1.0))
    before = candles.latest_candle.copy()

    # next_close overflows to +inf; must raise and preserve state instead of locking up.
    with pytest.raises(ValueError, match="timestamp precision"):
        candles.process_trade(trade(int(1.79e308), price=200.0, size=1.0))

    assert len(candles) == 0
    assert candles.latest_candle == before

    # Stream time was NOT advanced to 1.79e308, so normal trades still succeed.
    candles.process_trade(trade(1000, price=105.0, size=2.0))
    assert candles.latest_candle.num_trades == 2
    assert candles.latest_candle.close_time_ms == 1000


def test_time_diff_overflow_and_initialize_atomicity() -> None:
    candles = TimeCandles(1e304)
    candles.process_trade(trade(-int(1e308), price=10.0))
    before = candles.latest_candle.copy()

    with pytest.raises(ValueError, match="timestamp precision"):
        candles.process_trade(trade(int(1e308), price=20.0))
    assert len(candles) == 0
    assert candles.latest_candle == before

    # Atomic initialize failure preserves prior state.
    with pytest.raises(ValueError, match="timestamp precision"):
        candles.initialize(
            [trade(-int(1e308), price=1.0), trade(int(1e308), price=2.0)]
        )
    assert len(candles) == 0
    assert candles.latest_candle == before

    # Still usable after rejected calls.
    candles.process_trade(trade(-int(0.8e308), price=15.0))
    assert len(candles) == 1


def test_time_precision_error_is_atomic_on_first_and_subsequent_trade() -> None:
    candles = TimeCandles(1e-10)
    # First trade at t=0 succeeds (0.0 + 1e-7 > 0.0).
    candles.process_trade(trade(0, price=10.0))
    before = candles.latest_candle.copy()

    # At t=10**12, ULP(1e12) >> 1e-7, so interval is below precision; must not close or advance time.
    with pytest.raises(ValueError, match="timestamp precision"):
        candles.process_trade(trade(10**12, price=20.0))
    assert len(candles) == 0
    assert candles.latest_candle == before

    # Subsequent valid trade at t=1 still works and closes the t=0 candle.
    candles.process_trade(trade(1, price=12.0))
    assert len(candles) == 1
    assert candles[0].open_time_ms == 0
    assert candles.latest_candle.open_time_ms == 1
