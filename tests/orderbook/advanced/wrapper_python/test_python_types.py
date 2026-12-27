"""Tests for raw OrderbookLevel and OrderbookLevels wrappers.

Layer 1 primitive tests: validate PyOrderbookLevel creation, validation,
OrderbookLevels factory methods, and sortedness enum validation.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from mm_toolbox.orderbook.advanced import (
    OrderbookLevels,
    PyAdvancedOrderbook,
    PyOrderbookSortedness,
)
from mm_toolbox.orderbook.advanced.enum.enums import (
    CyOrderbookSortedness,
    py_to_cy_orderbook_sortedness,
)
from tests.orderbook.advanced.conftest import (
    LOT_SIZE,
    TICK_SIZE,
    PyOrderbookLevel,
    _mk_book,
)


class TestPyOrderbookLevel:
    """Layer 1: Validate PyOrderbookLevel creation."""

    def test_basic_creation_and_validation(self):
        """Given valid price/size/norders, When creating level, Then fields are set correctly."""
        level = PyOrderbookLevel(price=100.0, size=1.5, norders=2, verify_values=True)
        assert level.price == pytest.approx(100.0)
        assert level.size == pytest.approx(1.5)
        assert level.norders == 2

    def test_invalid_values_raise(self):
        """Given invalid values, When creating level, Then appropriate errors raised."""
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=-1.0, size=1.0, norders=1)
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=1.0, size=-1.0, norders=1)
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=float("nan"), size=1.0, norders=1)
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=float("inf"), size=1.0, norders=1)
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=1.0, size=float("nan"), norders=1)
        with pytest.raises(ValueError):
            PyOrderbookLevel(price=1.0, size=float("inf"), norders=1)
        # norders is u64, so negative values cause OverflowError at the Cython type conversion level
        with pytest.raises((ValueError, OverflowError)):
            PyOrderbookLevel(price=1.0, size=1.0, norders=-1)


class TestPyOrderbookLevels:
    """Layer 1: Validate PyOrderbookLevels factories and defaults."""

    def test_from_list_defaults_norders(self):
        """Given prices and sizes without norders, When consumed, Then norders defaults to 1."""
        asks = OrderbookLevels.from_list([100.01], [1.5])
        bids = OrderbookLevels.from_list([100.00], [1.0])
        book = _mk_book(num_levels=64)
        book.consume_snapshot(asks, bids)

        asks_arr = book.get_asks_numpy()
        bids_arr = book.get_bids_numpy()
        assert asks_arr["norders"][0] == 1
        assert bids_arr["norders"][0] == 1

    def test_from_list_rejects_none(self):
        """C1: Passing None for required list parameters raises TypeError."""
        none_list = cast(Any, None)
        with pytest.raises(TypeError):
            OrderbookLevels.from_list(none_list, [1.0])
        with pytest.raises(TypeError):
            OrderbookLevels.from_list([100.0], none_list)

    def test_from_numpy_valid_and_defaults(self):
        """from_numpy constructs levels with explicit and defaulted norders."""
        asks = OrderbookLevels.from_numpy(
            np.array([100.01, 100.02], dtype=np.float64),
            np.array([1.5, 2.5], dtype=np.float64),
            np.array([4, 5], dtype=np.uint64),
        )
        bids = OrderbookLevels.from_numpy(
            np.array([100.00, 99.99], dtype=np.float64),
            np.array([1.0, 2.0], dtype=np.float64),
        )
        book = _mk_book(num_levels=64)
        book.consume_snapshot(asks, bids)

        assert book.get_asks_numpy().tolist() == [(100.01, 1.5, 4), (100.02, 2.5, 5)]
        assert book.get_bids_numpy().tolist() == [(100.0, 1.0, 1), (99.99, 2.0, 1)]

    def test_from_numpy_rejects_none_and_invalid_inputs(self):
        """C1: from_numpy rejects None with TypeError and malformed arrays with ValueError."""
        valid = np.array([100.0], dtype=np.float64)
        none_array = cast(Any, None)
        with pytest.raises(TypeError):
            OrderbookLevels.from_numpy(none_array, valid)
        with pytest.raises(TypeError):
            OrderbookLevels.from_numpy(valid, none_array)

        empty = np.array([], dtype=np.float64)
        with pytest.raises(ValueError, match="expected >0"):
            OrderbookLevels.from_numpy(empty, empty)
        with pytest.raises(ValueError, match="Mismatched lengths"):
            OrderbookLevels.from_numpy(
                np.array([100.0, 101.0], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="Mismatched lengths"):
            OrderbookLevels.from_numpy(
                np.array([100.0, 101.0], dtype=np.float64),
                np.array([1.0, 2.0], dtype=np.float64),
                np.array([1], dtype=np.uint64),
            )
        with pytest.raises(ValueError, match="Invalid price"):
            OrderbookLevels.from_numpy(
                np.array([float("nan")], dtype=np.float64),
                np.array([1.0], dtype=np.float64),
            )
        with pytest.raises(ValueError, match="Invalid size"):
            OrderbookLevels.from_numpy(
                np.array([100.0], dtype=np.float64),
                np.array([-1.0], dtype=np.float64),
            )


class TestOrderbookSortednessValidation:
    """L1: Validate sortedness enum conversion and constructor enforcement."""

    @pytest.mark.parametrize(
        ("py_val", "cy_val"),
        [
            (PyOrderbookSortedness.UNKNOWN, CyOrderbookSortedness.UNKNOWN),
            (PyOrderbookSortedness.ASCENDING, CyOrderbookSortedness.ASCENDING),
            (PyOrderbookSortedness.DESCENDING, CyOrderbookSortedness.DESCENDING),
            (
                PyOrderbookSortedness.BIDS_ASCENDING_ASKS_DESCENDING,
                CyOrderbookSortedness.BIDS_ASCENDING_ASKS_DESCENDING,
            ),
            (
                PyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING,
                CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING,
            ),
        ],
    )
    def test_valid_sortedness_values_convert(self, py_val, cy_val):
        assert py_to_cy_orderbook_sortedness(py_val) == cy_val

    @pytest.mark.parametrize(
        "bad_value", [True, False, -1, 5, 99, 1.5, "ASCENDING", 2**100]
    )
    def test_invalid_sortedness_rejected(self, bad_value: Any):
        with pytest.raises(ValueError, match="Invalid sortedness"):
            py_to_cy_orderbook_sortedness(bad_value)

        with pytest.raises(ValueError, match="Invalid sortedness"):
            PyAdvancedOrderbook(
                tick_size=TICK_SIZE,
                lot_size=LOT_SIZE,
                num_levels=16,
                delta_sortedness=bad_value,
            )

        with pytest.raises(ValueError, match="Invalid sortedness"):
            PyAdvancedOrderbook(
                tick_size=TICK_SIZE,
                lot_size=LOT_SIZE,
                num_levels=16,
                snapshot_sortedness=bad_value,
            )
