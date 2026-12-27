"""Shared fixtures and helpers for orderbook tests."""

from __future__ import annotations

import pytest

from mm_toolbox.orderbook.advanced import (
    PyAdvancedOrderbook,
    OrderbookLevel,
    OrderbookLevels,
    PyOrderbookSortedness,
)

PyOrderbookLevel = OrderbookLevel
PyOrderbookLevels = OrderbookLevels

TICK_SIZE = 0.01
LOT_SIZE = 0.001


def _make_levels(
    prices: list[float],
    sizes: list[float],
    norders: list[int] | None = None,
    *,
    with_precision: bool,
) -> tuple[PyOrderbookLevels, bool]:
    """Create OrderbookLevels from price/size lists."""
    norders = [1] * len(prices) if norders is None else norders
    if with_precision:
        return (
            PyOrderbookLevels.from_list(prices, sizes, norders),
            True,
        )
    return PyOrderbookLevels.from_list(prices, sizes, norders), False


def _mk_book(num_levels: int = 64) -> PyAdvancedOrderbook:
    """Create a test orderbook with default settings."""
    return PyAdvancedOrderbook(
        tick_size=TICK_SIZE,
        lot_size=LOT_SIZE,
        num_levels=num_levels,
        delta_sortedness=PyOrderbookSortedness.UNKNOWN,
        snapshot_sortedness=PyOrderbookSortedness.UNKNOWN,
    )


@pytest.fixture
def max_capacity_orderbook() -> PyAdvancedOrderbook:
    """Orderbook at maximum practical capacity (1000 levels)."""
    return _mk_book(num_levels=1000)


@pytest.fixture
def pathological_data() -> dict[str, tuple[float, float] | float]:
    """Generator for pathological market data scenarios."""
    return {
        "huge_spread": (1.0, 10000.0),  # bid=1.0, ask=10000.0
        "zero_spread": (100.0, 100.0),  # bid=ask=100.0
        "negative_spread": (100.01, 100.0),  # crossed orderbook
        "extreme_price_high": 1e12,
        "extreme_price_low": TICK_SIZE,
        "extreme_size": 1e15,
    }
