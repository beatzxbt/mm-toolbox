"""Strict price-movement triggers with explicit closed and live memberships."""

import math

import pytest

from mm_toolbox.candles import PriceCandles
from tests.candles.bank import PRICE_SCENARIOS, Scenario, assert_scenario, trade


@pytest.mark.parametrize("case", PRICE_SCENARIOS, ids=lambda case: case.name)
@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.parametrize("replay", [False, True], ids=["stream", "replay"])
def test_price_scenarios(
    case: Scenario[float], store_trades: bool, replay: bool
) -> None:
    candles = PriceCandles(case.limit, max(1, len(case.closed)), store_trades)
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
def test_invalid_price_limit(limit: float) -> None:
    with pytest.raises(ValueError, match="price_bucket"):
        PriceCandles(limit)


def test_extreme_price_bounds_do_not_overflow_to_infinity() -> None:
    # open_price + price_bucket would overflow to +inf; spread check stays exact.
    candles = PriceCandles(1.5e308)
    candles.process_trade(trade(0, size=1.0, price=1e308))
    candles.process_trade(trade(1, size=1.0, price=1.7e308))
    assert len(candles) == 0  # |1.7e308 - 1e308| = 0.7e308 <= 1.5e308
    candles.process_trade(trade(2, size=1.0, price=-0.4e308))
    assert len(candles) == 0  # |-0.4e308 - 1e308| = 1.4e308 <= 1.5e308
    # Opposite-sign diff overflows to -inf; half-scaled fallback detects 1.9e308 > 1.5e308.
    candles.process_trade(trade(3, size=1.0, price=-0.9e308))
    assert len(candles) == 1
    assert candles[0].open_price == 1e308
    assert candles[0].close_price == -0.9e308

    # Exact boundary near 1e308 does not close; exceeding closes.
    high = PriceCandles(0.2e308)
    high.process_trade(trade(0, size=1.0, price=1.5e308))
    high.process_trade(trade(1, size=1.0, price=1.7e308))
    assert len(high) == 0
    high.process_trade(trade(2, size=1.0, price=1.75e308))
    assert len(high) == 1

    # Subnormal thresholds stay exact without half-scale underflow.
    tiny = PriceCandles(1e-322)
    tiny.process_trade(trade(0, size=1.0, price=0.0))
    tiny.process_trade(trade(1, size=1.0, price=1e-322))
    assert len(tiny) == 0
    tiny.process_trade(trade(2, size=1.0, price=2e-322))
    assert len(tiny) == 1
