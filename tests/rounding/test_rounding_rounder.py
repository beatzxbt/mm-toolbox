"""Tests for Rounder implementation.

Layer 2 tests: validate RounderConfig validation, basic rounding operations,
custom configurations, different tick/lot sizes, array operations, and edge
cases including extreme values, boundary conditions, and numerical stability.
"""

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math
from typing import Any, cast

import numpy as np
import pytest

from mm_toolbox.rounding import Rounder
from mm_toolbox.rounding.rounder import RounderConfig


class TestRounderConfig:
    """Layer 1: Test RounderConfig validation comprehensively."""

    def test_valid_config_creation(self):
        """Given valid params, When creating RounderConfig, Then succeeds."""
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=True,
            round_asks_up=True,
            round_size_up=True,
        )
        assert cfg.tick_size == 0.01
        assert cfg.lot_size == 0.001
        assert cfg.round_bids_down is True
        assert cfg.round_asks_up is True
        assert cfg.round_size_up is True

    def test_tick_size_validation(self):
        """Given various tick sizes, When creating RounderConfig, Then validates correctly."""
        # Valid tick sizes
        valid_tick_sizes = [0.01, 0.001, 0.0001, 1.0, 10.0]
        for tick_size in valid_tick_sizes:
            cfg = RounderConfig(
                tick_size=tick_size,
                lot_size=0.001,
                round_bids_down=True,
                round_asks_up=True,
                round_size_up=True,
            )
            assert cfg.tick_size == tick_size

        # Invalid tick sizes
        invalid_tick_sizes = [0.0, -0.01, -1.0]
        for tick_size in invalid_tick_sizes:
            with pytest.raises(
                ValueError, match="Invalid tick_size; must be greater than 0"
            ):
                RounderConfig(
                    tick_size=tick_size,
                    lot_size=0.001,
                    round_bids_down=True,
                    round_asks_up=True,
                    round_size_up=True,
                )

    def test_lot_size_validation(self):
        """Given various lot sizes, When creating RounderConfig, Then validates correctly."""
        # Valid lot sizes
        valid_lot_sizes = [0.01, 0.001, 0.0001, 1.0, 10.0]
        for lot_size in valid_lot_sizes:
            cfg = RounderConfig(
                tick_size=0.01,
                lot_size=lot_size,
                round_bids_down=True,
                round_asks_up=True,
                round_size_up=True,
            )
            assert cfg.lot_size == lot_size

        # Invalid lot sizes
        invalid_lot_sizes = [0.0, -0.001, -1.0]
        for lot_size in invalid_lot_sizes:
            with pytest.raises(
                ValueError, match="Invalid lot_size; must be greater than 0"
            ):
                RounderConfig(
                    tick_size=0.01,
                    lot_size=lot_size,
                    round_bids_down=True,
                    round_asks_up=True,
                    round_size_up=True,
                )

    def test_default_config_creation(self):
        """Given default factory, When creating RounderConfig, Then correct defaults."""
        cfg = RounderConfig.default(tick_size=0.01, lot_size=0.001)
        assert cfg.tick_size == 0.01
        assert cfg.lot_size == 0.001
        assert cfg.round_bids_down is True
        assert cfg.round_asks_up is True
        assert cfg.round_size_up is True

    def test_custom_rounding_configurations(self):
        """Given custom rounding directions, When creating RounderConfig, Then set correctly."""
        # Custom configuration: round bids up, asks down, sizes down
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=False,
            round_asks_up=False,
            round_size_up=False,
        )
        assert cfg.round_bids_down is False
        assert cfg.round_asks_up is False
        assert cfg.round_size_up is False


class TestRounderBasicOperations:
    """Layer 2: Test basic Rounder operations."""

    def test_rounder_creation(self):
        """Given valid config, When creating Rounder, Then succeeds."""
        cfg = RounderConfig.default(0.01, 0.001)
        rounder = Rounder(cfg)

        assert rounder is not None
        assert isinstance(rounder.bid(1.234), float)
        assert isinstance(rounder.ask(1.234), float)
        assert isinstance(rounder.size(1.234), float)

    def test_single_bid_rounding_default(self):
        """Given default config (round down), When bid called, Then rounds down."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test exact tick multiples
        assert rounder.bid(1.00) == 1.00
        assert rounder.bid(1.01) == 1.01
        assert rounder.bid(1.02) == 1.02

        # Test values between ticks (should round down)
        assert rounder.bid(1.005) == 1.00
        assert rounder.bid(1.014) == 1.01
        assert rounder.bid(1.025) == 1.02

        # Test edge cases
        assert rounder.bid(1.009) == 1.00
        assert rounder.bid(1.019) == 1.01

    def test_single_ask_rounding_default(self):
        """Given default config (round up), When ask called, Then rounds up."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test exact tick multiples
        assert rounder.ask(1.00) == 1.00
        assert rounder.ask(1.01) == 1.01
        assert rounder.ask(1.02) == 1.02

        # Test values between ticks (should round up)
        assert rounder.ask(1.005) == 1.01
        assert rounder.ask(1.014) == 1.02
        assert rounder.ask(1.025) == 1.03

    def test_single_size_rounding_default(self):
        """Given default config (round up), When size called, Then rounds up."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test exact lot multiples
        assert rounder.size(1.000) == 1.000
        assert rounder.size(1.001) == 1.001
        assert rounder.size(1.002) == 1.002

        # Test values between lots (should round up)
        assert rounder.size(1.0005) == 1.001
        assert rounder.size(1.0014) == 1.002
        assert rounder.size(1.0025) == 1.003

    def test_array_bids_basic(self):
        """Given price array, When bids called, Then array rounded down."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        prices = np.array([1.234, 1.231, 1.237, 1.240, 1.245])
        expected = np.array([1.23, 1.23, 1.23, 1.24, 1.24])

        result = rounder.bids(prices)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        assert result.dtype == np.float64

    def test_array_asks_basic(self):
        """Given price array, When asks called, Then array rounded up."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        prices = np.array([1.234, 1.231, 1.237, 1.240, 1.245])
        expected = np.array([1.24, 1.24, 1.24, 1.24, 1.25])

        result = rounder.asks(prices)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        assert result.dtype == np.float64

    def test_array_sizes_basic(self):
        """Given size array, When sizes called, Then array rounded up."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        sizes = np.array([1.234, 1.231, 1.237, 1.240, 1.245])
        expected = np.array([1.234, 1.231, 1.237, 1.240, 1.245])

        result = rounder.sizes(sizes)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        assert result.dtype == np.float64


class TestRounderCustomConfigurations:
    """Layer 2: Test Rounder with custom configurations."""

    def test_custom_bid_rounding(self):
        """Given custom config (round bids up), When bid called, Then rounds up."""
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=False,
            round_asks_up=True,
            round_size_up=True,
        )
        rounder = Rounder(cfg)

        # Test values between ticks (should round up)
        assert rounder.bid(1.005) == 1.01
        assert rounder.bid(1.014) == 1.02
        assert rounder.bid(1.025) == 1.03

    def test_custom_ask_rounding(self):
        """Given custom config (round asks down), When ask called, Then rounds down."""
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=True,
            round_asks_up=False,
            round_size_up=True,
        )
        rounder = Rounder(cfg)

        # Test values between ticks (should round down)
        assert rounder.ask(1.005) == 1.00
        assert rounder.ask(1.014) == 1.01
        assert rounder.ask(1.025) == 1.02

    def test_custom_size_rounding(self):
        """Given custom config (round sizes down), When size called, Then rounds down."""
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=True,
            round_asks_up=True,
            round_size_up=False,
        )
        rounder = Rounder(cfg)

        # Test values between lots (should round down)
        assert rounder.size(1.0005) == 1.000
        assert rounder.size(1.0014) == 1.001
        assert rounder.size(1.0025) == 1.002

    def test_array_operations_custom_config(self):
        """Given custom config, When array operations called, Then respects directions."""
        cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=False,
            round_asks_up=False,
            round_size_up=False,
        )
        rounder = Rounder(cfg)

        prices = np.array([1.234, 1.231, 1.237, 1.240, 1.245])

        # Bids should round up
        expected_bids = np.array([1.24, 1.24, 1.24, 1.24, 1.25])
        result_bids = rounder.bids(prices)
        np.testing.assert_allclose(result_bids, expected_bids, rtol=0, atol=1e-12)

        # Asks should round down
        expected_asks = np.array([1.23, 1.23, 1.23, 1.24, 1.24])
        result_asks = rounder.asks(prices)
        np.testing.assert_allclose(result_asks, expected_asks, rtol=0, atol=1e-12)

    def test_rounding_direction_consistency(self):
        """Given different configs, When rounding, Then directions consistent."""
        default_rounder = Rounder(RounderConfig.default(0.01, 0.001))
        custom_cfg = RounderConfig(
            tick_size=0.01,
            lot_size=0.001,
            round_bids_down=False,
            round_asks_up=False,
            round_size_up=False,
        )
        custom_rounder = Rounder(custom_cfg)

        test_price = 1.005

        # Default: bids down, asks up
        assert default_rounder.bid(test_price) < test_price
        assert default_rounder.ask(test_price) > test_price

        # Custom: bids up, asks down
        assert custom_rounder.bid(test_price) > test_price
        assert custom_rounder.ask(test_price) < test_price


class TestRounderDifferentTickSizes:
    """Layer 2: Test Rounder with different tick and lot sizes."""

    def test_small_tick_precision(self):
        """Given very small tick size, When rounding, Then precise."""
        rounder = Rounder(RounderConfig.default(0.0001, 0.00001))

        # Test 0.0001 tick size
        assert rounder.bid(1.12345) == 1.1234
        assert rounder.ask(1.12345) == 1.1235
        assert rounder.bid(1.12346) == 1.1234
        assert rounder.ask(1.12346) == 1.1235

    def test_large_tick_rounding(self):
        """Given large tick size, When rounding, Then handles correctly."""
        rounder = Rounder(RounderConfig.default(1.0, 0.1))

        # Test 1.0 tick size
        assert rounder.bid(1.4) == 1.0
        assert rounder.ask(1.4) == 2.0
        assert rounder.bid(1.6) == 1.0
        assert rounder.ask(1.6) == 2.0

    @pytest.mark.parametrize(
        "increment", [0.2, 0.3, 0.5, 1.5, 2.0, 25.0, float("nan"), float("inf")]
    )
    def test_non_power10_increment_rejected(self, increment):
        """Only canonical positive finite decimal powers are supported."""
        with pytest.raises(ValueError):
            RounderConfig.default(increment, 0.1)
        with pytest.raises(ValueError):
            RounderConfig.default(0.1, increment)

    def test_lot_size_variations(self):
        """Given different lot sizes, When rounding size, Then handles correctly."""
        rounder = Rounder(RounderConfig.default(0.01, 0.01))

        # Test 0.01 lot size
        assert rounder.size(1.234) == 1.24
        assert rounder.size(1.235) == 1.24
        assert rounder.size(1.236) == 1.24


class TestRounderArrayOperations:
    """Layer 2: Test array operations comprehensively."""

    def test_empty_arrays(self):
        """Given empty arrays, When rounding called, Then returns empty arrays."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        empty_prices = np.array([])
        empty_sizes = np.array([])

        result_bids = rounder.bids(empty_prices)
        result_asks = rounder.asks(empty_prices)
        result_sizes = rounder.sizes(empty_sizes)

        assert len(result_bids) == 0
        assert len(result_asks) == 0
        assert len(result_sizes) == 0
        assert result_bids.dtype == np.float64
        assert result_asks.dtype == np.float64
        assert result_sizes.dtype == np.float64

    def test_single_element_arrays(self):
        """Given single-element arrays, When rounding called, Then correct results."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        single_price = np.array([1.234])
        single_size = np.array([1.234])

        result_bid = rounder.bids(single_price)
        result_ask = rounder.asks(single_price)
        result_size = rounder.sizes(single_size)

        assert len(result_bid) == 1
        assert len(result_ask) == 1
        assert len(result_size) == 1
        assert result_bid[0] == 1.23
        assert result_ask[0] == 1.24
        assert result_size[0] == 1.234

    def test_large_arrays(self):
        """Given large arrays, When rounding called, Then values match scalar rounding."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        rng = np.random.default_rng(42)
        large_array = rng.uniform(1.0, 2.0, 1000)

        result_bids = rounder.bids(large_array)
        result_asks = rounder.asks(large_array)
        result_sizes = rounder.sizes(large_array)

        assert len(result_bids) == len(large_array)
        assert len(result_asks) == len(large_array)
        assert len(result_sizes) == len(large_array)
        assert result_bids.dtype == np.float64
        assert result_asks.dtype == np.float64
        assert result_sizes.dtype == np.float64
        assert np.all(result_bids <= large_array)
        assert np.all(result_asks >= large_array)
        assert np.all(result_sizes >= large_array)
        np.testing.assert_array_equal(
            result_bids, np.array([rounder.bid(v) for v in large_array])
        )
        np.testing.assert_array_equal(
            result_asks, np.array([rounder.ask(v) for v in large_array])
        )
        np.testing.assert_array_equal(
            result_sizes, np.array([rounder.size(v) for v in large_array])
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.int64, ">f8"])
    def test_different_dtypes(self, dtype):
        """Non-native float64 dtypes are rejected explicitly instead of misread."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        bad_arr = np.array([1.234, 1.231], dtype=dtype)
        with pytest.raises(ValueError):
            rounder.bids(cast(Any, bad_arr))
        with pytest.raises(ValueError):
            rounder.asks(cast(Any, bad_arr))
        with pytest.raises(ValueError):
            rounder.sizes(cast(Any, bad_arr))

    def test_readonly_strided_and_reversed_arrays(self):
        """Read-only, strided, and reversed float64 arrays round accurately."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        base = np.array([1.234, 2.345, 3.456, 4.567, 5.678], dtype=np.float64)
        base.flags.writeable = False

        for view in (base, base[::2], base[::-1]):
            np.testing.assert_array_equal(
                rounder.bids(view), np.array([rounder.bid(v) for v in view])
            )
            np.testing.assert_array_equal(
                rounder.asks(view), np.array([rounder.ask(v) for v in view])
            )
            np.testing.assert_array_equal(
                rounder.sizes(view), np.array([rounder.size(v) for v in view])
            )

    def test_none_and_invalid_dimensions_rejected(self):
        """None inputs raise TypeError and non-1D arrays raise ValueError."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        for method in (rounder.bids, rounder.asks, rounder.sizes):
            with pytest.raises(TypeError):
                method(cast(Any, None))
            with pytest.raises(ValueError):
                method(np.array(1.234, dtype=np.float64))
            with pytest.raises(ValueError):
                method(np.array([[1.234, 1.235]], dtype=np.float64))

    @pytest.mark.parametrize("invalid_cfg", [None, {}, object()])
    def test_rounder_constructor_rejects_wrong_config_type(self, invalid_cfg):
        """Rounder constructor validates RounderConfig type and raises TypeError."""
        with pytest.raises(TypeError, match="config must be RounderConfig"):
            Rounder(cast(RounderConfig, invalid_cfg))

    def test_rounder_positional_config_and_attribute(self):
        """RounderConfig supports positional arguments and Rounder exposes config."""
        cfg = RounderConfig(0.01, 0.001, True, True, True)
        rounder = Rounder(cfg)
        assert rounder.config == cfg
        assert rounder.tick_size == 0.01
        assert rounder.lot_size == 0.001

    def test_scalar_array_consistency(self):
        """Given same data via scalar and array APIs, When rounded, Then consistent results."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        prices = np.array([1.234, 1.231, 1.237])

        # Test bid consistency
        scalar_bids = [rounder.bid(p) for p in prices]
        array_bids = rounder.bids(prices)
        np.testing.assert_allclose(scalar_bids, array_bids, rtol=0, atol=1e-12)

        # Test ask consistency
        scalar_asks = [rounder.ask(p) for p in prices]
        array_asks = rounder.asks(prices)
        np.testing.assert_allclose(scalar_asks, array_asks, rtol=0, atol=1e-12)

        # Test size consistency
        sizes = np.array([1.234, 1.231, 1.237])
        scalar_sizes = [rounder.size(s) for s in sizes]
        array_sizes = rounder.sizes(sizes)
        np.testing.assert_allclose(scalar_sizes, array_sizes, rtol=0, atol=1e-12)


class TestRounderEdgeCases:
    """Layer 2: Test edge cases and error handling."""

    def test_zero_and_negative_values(self):
        """Given zero and negative values, When rounded, Then handles correctly."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Zero values
        assert rounder.bid(0.0) == 0.0
        assert rounder.ask(0.0) == 0.0
        assert rounder.size(0.0) == 0.0

        # Negative values
        assert rounder.bid(-1.234) == -1.24
        assert rounder.ask(-1.234) == -1.23
        assert rounder.size(-1.234) == -1.234

    def test_extreme_values(self):
        """Given extreme values, When rounded, Then handles correctly."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Very large values
        large_price = 1e15
        with pytest.raises(ValueError, match="tick range"):
            rounder.bid(large_price)
        with pytest.raises(ValueError, match="tick range"):
            rounder.ask(large_price)

        # Very small values
        small_price = 1e-15
        assert rounder.bid(small_price) == 0.0
        assert rounder.ask(small_price) == 0.01

    def test_boundary_values(self):
        """Given values at tick boundaries, When rounded, Then exact multiples."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test values exactly at tick boundaries
        assert rounder.bid(1.00) == 1.00
        assert rounder.ask(1.00) == 1.00

        # Test values just below and above tick boundaries
        assert rounder.bid(0.999) == 0.99
        assert rounder.ask(0.999) == 1.00
        assert rounder.bid(1.001) == 1.00
        assert rounder.ask(1.001) == 1.01

    def test_lot_size_boundaries(self):
        """Given values at lot boundaries, When rounded, Then exact multiples."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test values exactly at lot boundaries
        assert rounder.size(1.000) == 1.000
        assert rounder.size(1.001) == 1.001

        # Test values just below and above lot boundaries
        assert rounder.size(0.999) == 0.999
        assert rounder.size(1.0005) == 1.001
        assert rounder.size(1.0015) == 1.002

    def test_numerical_stability(self):
        """Given repeated rounding, When applied, Then no error accumulation."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test that repeated operations don't accumulate errors
        price = 1.234
        result1 = rounder.bid(price)
        result2 = rounder.bid(result1)
        result3 = rounder.bid(result2)

        # Results should be stable after first rounding
        assert result1 == result2
        assert result2 == result3

        # Test with 1e-6 tick size: 1.00001 is an exact grid point (1_000_010 ticks)
        medium_rounder = Rounder(RounderConfig.default(1e-6, 1e-6))
        medium_price = 1.00001
        assert medium_rounder.bid(medium_price) == 1.00001
        assert medium_rounder.ask(medium_price) == 1.00001
        assert medium_rounder.bid(math.nextafter(medium_price, -math.inf)) == 1.000009
        assert medium_rounder.ask(math.nextafter(medium_price, math.inf)) == 1.000011

    def test_negative_zero_canonicalization(self):
        """Zero results always have positive sign (+0.0), never -0.0."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        for res in (
            rounder.bid(-0.0),
            rounder.ask(-0.0),
            rounder.size(-0.0),
            rounder.ask(-0.005),
            rounder.size(-0.0005),
            rounder.bids(np.array([-0.0]))[0],
            rounder.asks(np.array([-0.0, -0.005]))[1],
            rounder.sizes(np.array([-0.0, -0.0005]))[1],
        ):
            assert res == 0.0
            assert math.copysign(1.0, res) == 1.0

    def test_exact_2_to_52_tick_boundary(self):
        """Values up to 2**52 - 1 ticks succeed; 2**52 ticks raise ValueError."""
        rounder = Rounder(RounderConfig.default(1.0, 1.0))
        max_ticks = float((1 << 52) - 1)
        overflow_ticks = float(1 << 52)

        assert rounder.bid(max_ticks) == max_ticks
        assert rounder.ask(max_ticks) == max_ticks
        assert rounder.bid(-max_ticks) == -max_ticks
        assert rounder.ask(-max_ticks) == -max_ticks

        for bad in (overflow_ticks, -overflow_ticks):
            with pytest.raises(ValueError, match="2\\*\\*52"):
                rounder.bid(bad)
            with pytest.raises(ValueError, match="2\\*\\*52"):
                rounder.ask(bad)

    @pytest.mark.parametrize(
        "subnormal_step",
        [1e-309, 1e-320, 5e-324, math.nextafter(1e-308, 0.0)],
    )
    def test_unsupported_subnormal_tick_sizes_rejected(self, subnormal_step: float):
        """Subnormal steps below 1e-308 are rejected explicitly."""
        with pytest.raises(ValueError, match="power of ten"):
            RounderConfig.default(subnormal_step, 0.01)
        with pytest.raises(ValueError, match="power of ten"):
            RounderConfig.default(0.01, subnormal_step)

    def test_memory_efficiency(self):
        """Given array operations, When executed, Then doesn't modify input."""
        rounder = Rounder(RounderConfig.default(0.01, 0.001))
        prices = np.array([1.234, 1.231, 1.237])

        # Test that input array is not modified
        prices_original = prices.copy()
        result = rounder.bids(prices)
        np.testing.assert_array_equal(prices, prices_original)

        # Test that result is a new array
        assert result is not prices
        assert result.base is not prices.base if prices.base is not None else True

    def test_precision_edge_cases(self):
        """Given prices near tick boundaries, When rounded, Then valid multiples."""
        # Test with simpler tick size to avoid floating point precision issues
        rounder = Rounder(RounderConfig.default(0.01, 0.001))

        # Test values that should round cleanly
        test_values = [1.005, 1.015, 1.025, 1.035]
        for value in test_values:
            bid_result = rounder.bid(value)
            ask_result = rounder.ask(value)

            # Results should be valid multiples of tick size (with some
            # tolerance for floating point)
            tick_multiple_bid = round(bid_result / 0.01)
            tick_multiple_ask = round(ask_result / 0.01)

            assert abs(bid_result - tick_multiple_bid * 0.01) < 1e-12
            assert abs(ask_result - tick_multiple_ask * 0.01) < 1e-12

    @pytest.mark.parametrize("exponent", [-8, -5, -2, -1, 0, 1, 6])
    def test_decimal_reference_and_adjacent_values(self, exponent):
        """Canonical grid points stay fixed and neighboring floats keep direction."""
        step = float(f"1e{exponent}")
        rounder = Rounder(RounderConfig.default(step, step))
        values = []
        for tick in [-1001, -29, -7, -1, 0, 1, 7, 29, 1001]:
            point = float(Decimal(tick).scaleb(exponent))
            values.extend(
                [
                    point,
                    math.nextafter(point, -math.inf),
                    math.nextafter(point, math.inf),
                ]
            )
        array = np.array(values, dtype=np.float64)
        expected_down, expected_up = [], []
        with localcontext() as context:
            context.prec = 400
            quantum = Decimal(1).scaleb(exponent)
            for value in values:
                decimal = Decimal(str(value))
                expected_down.append(
                    float(
                        (decimal / quantum).to_integral_value(rounding=ROUND_FLOOR)
                        * quantum
                    )
                )
                expected_up.append(
                    float(
                        (decimal / quantum).to_integral_value(rounding=ROUND_CEILING)
                        * quantum
                    )
                )
        assert [rounder.bid(value) for value in values] == expected_down
        assert [rounder.ask(value) for value in values] == expected_up
        assert rounder.bids(array).tolist() == expected_down
        assert rounder.asks(array).tolist() == expected_up
        assert rounder.sizes(array).tolist() == expected_up

    def test_supported_extreme_grid_points(self):
        """All 617 supported exponents [-308, 308] preserve exact Decimal grid points."""
        # Spot-check regression points where |exp| >= 23 previously double-rounded.
        assert Rounder(RounderConfig.default(1e-23, 1e-23)).bid(1e-23) == 1e-23
        assert Rounder(RounderConfig.default(1e-25, 1e-25)).ask(1e-25) == 1e-25
        assert Rounder(RounderConfig.default(1e-308, 1e-308)).ask(3e-308) == 3e-308
        assert Rounder(RounderConfig.default(1e23, 1e23)).ask(3e23) == 3e23

        with localcontext() as context:
            context.prec = 400
            for exponent in range(-308, 309):
                step = float(f"1e{exponent}")
                rounder = Rounder(RounderConfig.default(step, step))
                quantum = Decimal(1).scaleb(exponent)
                for tick in (-7, -3, -1, 0, 1, 3, 7):
                    point = float(Decimal(tick).scaleb(exponent))
                    if not math.isfinite(point):
                        continue
                    for val in (
                        point,
                        math.nextafter(point, -math.inf),
                        math.nextafter(point, math.inf),
                    ):
                        if not math.isfinite(val):
                            continue
                        dec = Decimal(str(val))
                        exp_down = float(
                            (dec / quantum).to_integral_value(rounding=ROUND_FLOOR)
                            * quantum
                        )
                        exp_up = float(
                            (dec / quantum).to_integral_value(rounding=ROUND_CEILING)
                            * quantum
                        )
                        if math.isfinite(exp_down):
                            assert rounder.bid(val) == exp_down
                        else:
                            with pytest.raises(ValueError, match="finite float range"):
                                rounder.bid(val)
                        if math.isfinite(exp_up):
                            assert rounder.ask(val) == exp_up
                        else:
                            with pytest.raises(ValueError, match="finite float range"):
                                rounder.ask(val)

    @pytest.mark.parametrize("exponent", [-308, -100, -15, 15, 100, 308])
    def test_adjacent_representable_extreme_grid_values(self, exponent):
        """Neighbors round in the correct direction, including finite-range limits."""
        step = float(f"1e{exponent}")
        below = math.nextafter(step, -math.inf)
        above = math.nextafter(step, math.inf)
        values = np.array([below, step, above], dtype=np.float64)
        rounder = Rounder(RounderConfig.default(step, step))

        expected_down = [0.0, step, step]
        assert [rounder.bid(value) for value in values] == expected_down
        assert rounder.bids(values).tolist() == expected_down

        assert rounder.ask(below) == step
        assert rounder.ask(step) == step
        assert rounder.size(below) == step
        assert rounder.size(step) == step
        assert rounder.asks(values[:2]).tolist() == [step, step]
        assert rounder.sizes(values[:2]).tolist() == [step, step]

        if exponent == 308:
            # The next grid point is 2e308, outside the finite float range.
            with pytest.raises(ValueError, match="finite float range"):
                rounder.ask(above)
            with pytest.raises(ValueError, match="finite float range"):
                rounder.size(above)
            with pytest.raises(ValueError, match="finite float range"):
                rounder.asks(values[2:])
            with pytest.raises(ValueError, match="finite float range"):
                rounder.sizes(values[2:])
        else:
            next_step = float(f"2e{exponent}")
            expected_up = [step, step, next_step]
            assert rounder.ask(above) == next_step
            assert rounder.size(above) == next_step
            assert rounder.asks(values).tolist() == expected_up
            assert rounder.sizes(values).tolist() == expected_up

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 1e100])
    def test_unrepresentable_inputs_fail_explicitly(self, value):
        """Nonfinite or excessive tick counts cannot silently misround."""
        rounder = Rounder(RounderConfig.default(0.01, 0.01))
        with pytest.raises(ValueError):
            rounder.bid(value)
        with pytest.raises(ValueError):
            rounder.asks(np.array([value], dtype=np.float64))
