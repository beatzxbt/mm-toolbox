"""Layer 1 — Primitives tests for moving-average base class behaviour.

Covers window-size validation (edge values: 0, 1, negative, minimum valid),
fast-mode restrictions (history access forbidden), pre-warm error handling
for SMA/WMA, and historical value storage/retrieval.
"""

import numpy as np
import pytest

from mm_toolbox.moving_average import (
    ExponentialMovingAverage,
    SimpleMovingAverage,
    TimeExponentialMovingAverage,
    WeightedMovingAverage,
)
from mm_toolbox.moving_average.base import MovingAverage
from .tema_clock import set_time_ns, update_at

ALL_MA_CLASSES: tuple[type[MovingAverage], ...] = (
    SimpleMovingAverage,
    WeightedMovingAverage,
    ExponentialMovingAverage,
    TimeExponentialMovingAverage,
)
ALL_MA_NAMES = ("SMA", "WMA", "EMA", "TEMA")


class TestMovingAverageWindowValidation:
    """Layer 1 — Window size validation across moving average types."""

    def test_window_zero_raises(self):
        """Given window=0, construction raises ``ValueError``."""
        with pytest.raises(ValueError, match="window must be positive"):
            SimpleMovingAverage(window=0)

    def test_window_one_raises(self):
        """Given window=1, construction raises ``ValueError``."""
        with pytest.raises(ValueError, match="window must be positive"):
            SimpleMovingAverage(window=1)

    def test_window_negative_raises(self):
        """Given a negative window, construction raises ``ValueError``."""
        with pytest.raises(ValueError, match="window must be positive"):
            WeightedMovingAverage(window=-1)

    def test_window_two_ok(self):
        """Given window=2, construction succeeds (minimum valid window)."""
        ma = SimpleMovingAverage(window=2)
        assert ma is not None


class TestMovingAverageFastMode:
    """Layer 1 — Fast mode behaviour where historical storage is skipped."""

    def test_fast_mode_get_values_raises(self):
        """Given ``is_fast=True``, ``get_values()`` raises ``ValueError``."""
        ma = SimpleMovingAverage(window=3, is_fast=True)
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="fast mode"):
            ma.get_values()

    def test_fast_mode_len_raises(self):
        """Given ``is_fast=True``, ``__len__`` raises ``ValueError``."""
        ma = WeightedMovingAverage(window=3, is_fast=True)
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError, match="fast mode"):
            len(ma)


class TestMovingAverageOperationsBeforeWarm:
    """Layer 1 — Pre-initialisation error handling for SMA/WMA."""

    def test_sma_next_before_warm_raises(self):
        """Given an uninitialised SMA, ``next()`` raises ``ValueError``."""
        ma = SimpleMovingAverage(window=3)
        with pytest.raises(ValueError, match="initialized"):
            ma.next(1.0)

    def test_sma_update_before_warm_raises(self):
        """Given an uninitialised SMA, ``update()`` raises ``ValueError``."""
        ma = SimpleMovingAverage(window=3)
        with pytest.raises(ValueError, match="initialized"):
            ma.update(1.0)

    def test_wma_next_before_warm_raises(self):
        """Given an uninitialised WMA, ``next()`` raises ``ValueError``."""
        ma = WeightedMovingAverage(window=3)
        with pytest.raises(ValueError, match="initialized"):
            ma.next(1.0)

    def test_wma_update_before_warm_raises(self):
        """Given an uninitialised WMA, ``update()`` raises ``ValueError``."""
        ma = WeightedMovingAverage(window=3)
        with pytest.raises(ValueError, match="initialized"):
            ma.update(1.0)


class TestMovingAverageHistoricalValues:
    """Layer 1 — Historical value storage and retrieval tests."""

    def test_get_values_returns_numpy_array(self):
        """Given an initialised MA, ``get_values()`` returns a ``float64`` ndarray."""
        ma = SimpleMovingAverage(window=3)
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        values = ma.get_values()
        assert isinstance(values, np.ndarray)
        assert values.dtype == np.float64

    def test_get_values_correct_after_updates(self):
        """Given two updates after initialisation, ``get_values()`` contains the rolling window."""
        ma = SimpleMovingAverage(window=3)
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        ma.update(4.0)
        ma.update(5.0)
        values = ma.get_values()
        expected = np.array([2.0, 3.0, 4.0], dtype=np.float64)
        np.testing.assert_allclose(values, expected, rtol=1e-12)

    def test_len_tracks_stored_values(self):
        """Given successive updates, ``__len__`` tracks the number of stored values."""
        ma = WeightedMovingAverage(window=3)
        assert len(ma) == 0
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        assert len(ma) == 1
        ma.update(4.0)
        assert len(ma) == 2
        ma.update(5.0)
        assert len(ma) == 3
        ma.update(6.0)
        assert len(ma) == 4

    def test_get_value_returns_current(self):
        """Given updates, ``get_value()`` matches the most recent computed value."""
        ma = SimpleMovingAverage(window=3)
        result = ma.initialize(np.array([1.0, 2.0, 3.0]))
        assert ma.get_value() == pytest.approx(result, abs=1e-12)
        ma.update(4.0)
        assert ma.get_value() == pytest.approx(3.0, abs=1e-12)

    @pytest.mark.parametrize("ma_cls", ALL_MA_CLASSES, ids=ALL_MA_NAMES)
    def test_output_ringbuffer_wrap_and_mutation_isolation(
        self, ma_cls: type[MovingAverage]
    ):
        """Output history wraps at next power of two and ``get_values()`` returns an isolated copy."""
        # window=3 rounds ringbuffer capacity up to 4.
        ma = ma_cls(window=3)
        init = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        first = ma.initialize(init)
        if isinstance(ma, TimeExponentialMovingAverage):
            set_time_ns(ma, 1_000_000_000)

        produced = [first]
        for step in range(1, 10):
            sample = float(step + 3)
            if isinstance(ma, TimeExponentialMovingAverage):
                out = update_at(ma, sample, (step + 1) * 1_000_000_000)
            else:
                out = ma.update(sample)
            produced.append(out)

        assert len(ma) == 4
        snapshot = ma.get_values()
        np.testing.assert_array_equal(snapshot, produced[-4:])

        # Mutating the returned array must not corrupt internal ringbuffer storage.
        snapshot[:] = -999.0
        np.testing.assert_array_equal(ma.get_values(), produced[-4:])


class TestMovingAverageBaseContract:
    """Layer 1 — Abstract base class contract and ``new_val`` keyword signature."""

    def test_base_class_methods_raise_not_implemented(self):
        """Calling abstract methods on ``MovingAverage`` directly raises ``NotImplementedError``."""
        base = MovingAverage(window=3)
        with pytest.raises(NotImplementedError):
            base.initialize(np.array([1.0, 2.0, 3.0]))
        with pytest.raises(NotImplementedError):
            base.next(1.0)
        with pytest.raises(NotImplementedError):
            base.next(new_val=1.0)
        with pytest.raises(NotImplementedError):
            base.update(1.0)
        with pytest.raises(NotImplementedError):
            base.update(new_val=1.0)

    @pytest.mark.parametrize("ma_cls", ALL_MA_CLASSES, ids=ALL_MA_NAMES)
    def test_concrete_subclasses_accept_new_val_keyword(
        self, ma_cls: type[MovingAverage]
    ):
        """All concrete moving averages accept ``new_val=`` as a keyword argument."""
        ma = ma_cls(window=3)
        ma.initialize(np.array([1.0, 2.0, 3.0], dtype=np.float64))
        projected = ma.next(new_val=4.0)
        updated = ma.update(new_val=4.0)
        assert np.isfinite(projected)
        assert np.isfinite(updated)
        if not isinstance(ma, TimeExponentialMovingAverage):
            assert projected == pytest.approx(updated, abs=1e-12)
