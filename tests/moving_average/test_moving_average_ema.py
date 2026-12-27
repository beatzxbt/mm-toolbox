"""Layer 2 — Component tests for Exponential Moving Average (EMA).

Validates initialisation (warm-up), cold-start behaviour (first input seeds the EMA),
custom alpha overrides, the standard recurrence formula, numerical accuracy
against a naive reference, and historical value tracking.
"""

import numpy as np
import pytest

from mm_toolbox.moving_average import ExponentialMovingAverage


def _closed_form_ema(samples: list[float] | np.ndarray, alpha: float) -> float:
    """Independent closed-form EMA: (1-a)^t * x_0 + sum_{k=1..t} a*(1-a)^(t-k) * x_k."""
    n = len(samples)
    decay = 1.0 - alpha
    total = (decay ** (n - 1)) * float(samples[0])
    for k in range(1, n):
        total += alpha * (decay ** (n - 1 - k)) * float(samples[k])
    return total


class TestEmaInitialize:
    """Layer 1 — EMA initialisation and warm-up behaviour."""

    def test_initialize_warms_correctly(self):
        """Given a full window of values, ``initialize()`` and ``next()`` match closed-form EMA."""
        window = 5
        alpha = 2.0 / (window + 1)
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ma = ExponentialMovingAverage(window=window)
        result = ma.initialize(values)
        expected_init = _closed_form_ema(values, alpha)
        expected_next = _closed_form_ema([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], alpha)
        assert result == pytest.approx(expected_init, abs=1e-12)
        assert ma.get_value() == pytest.approx(expected_init, abs=1e-12)
        assert ma.next(6.0) == pytest.approx(expected_next, abs=1e-12)
        assert ma.get_value() == pytest.approx(expected_init, abs=1e-12)

    def test_initialize_computes_correctly(self):
        """Given a 3-value sequence, the EMA equals the recurrence over all inputs."""
        window = 3
        alpha = 2.0 / (window + 1)
        values = np.array([10.0, 20.0, 30.0])
        ma = ExponentialMovingAverage(window=window)
        result = ma.initialize(values)
        expected = values[0]
        for v in values[1:]:
            expected = alpha * v + (1 - alpha) * expected
        assert result == pytest.approx(expected, abs=1e-12)

    def test_initialize_single_value(self):
        """Given a single-value array, the EMA is initialised to that value."""
        ma = ExponentialMovingAverage(window=3)
        result = ma.initialize(np.array([42.0]))
        assert result == pytest.approx(42.0, abs=1e-12)
        assert ma.get_value() == pytest.approx(42.0, abs=1e-12)


class TestEmaColdStart:
    """Layer 2 — EMA cold-start behaviour without ``initialize()``."""

    def test_can_operate_without_initialize(self):
        """Given no warm-up, ``next()`` predicts the first value without warming state."""
        ma = ExponentialMovingAverage(window=5)  # alpha = 2/6 = 1/3
        assert ma.next(10.0) == pytest.approx(10.0, abs=1e-12)
        result = ma.update(10.0)
        assert result == pytest.approx(10.0, abs=1e-12)
        expected_second = _closed_form_ema([10.0, 20.0], 2.0 / 6.0)
        assert ma.next(20.0) == pytest.approx(expected_second, abs=1e-12)
        assert ma.update(20.0) == pytest.approx(expected_second, abs=1e-12)

    def test_first_update_sets_value(self):
        """Given the first ``update()``, the EMA becomes exactly the input value."""
        ma = ExponentialMovingAverage(window=5)
        result = ma.update(5.0)
        assert result == pytest.approx(5.0, abs=1e-12)
        assert ma.get_value() == pytest.approx(5.0, abs=1e-12)

    def test_next_before_warm_returns_input(self):
        """Given a cold EMA, ``next()`` returns its input without changing state."""
        ma = ExponentialMovingAverage(window=5)
        result = ma.next(10.0)
        assert result == pytest.approx(10.0, abs=1e-12)
        assert ma.get_value() == 0.0

    def test_cold_start_sequence(self):
        """Given a cold start, the first update sets the value and subsequent updates use the EMA formula."""
        ma = ExponentialMovingAverage(window=3)
        alpha = 2.0 / (3 + 1)
        r1 = ma.update(10.0)
        assert r1 == pytest.approx(10.0, abs=1e-12)
        r2 = ma.update(20.0)
        expected = alpha * 20.0 + (1 - alpha) * 10.0
        assert r2 == pytest.approx(expected, abs=1e-12)
        r3 = ma.update(30.0)
        expected = alpha * 30.0 + (1 - alpha) * expected
        assert r3 == pytest.approx(expected, abs=1e-12)


class TestEmaCustomAlpha:
    """Layer 2 — EMA with a user-supplied alpha parameter."""

    def test_custom_alpha_overrides_default(self):
        """Given ``alpha=0.5``, the EMA is exactly the midpoint between old and new values."""
        window = 5
        custom_alpha = 0.5
        ma = ExponentialMovingAverage(window=window, alpha=custom_alpha)
        ma.initialize(np.array([100.0]))
        result = ma.update(200.0)
        expected = custom_alpha * 200.0 + (1.0 - custom_alpha) * 100.0
        assert result == pytest.approx(expected, abs=1e-12)

    def test_custom_alpha_affects_computation(self):
        """Given two EMAs with different alphas, their outputs diverge."""
        window = 5
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ma_default = ExponentialMovingAverage(window=window)
        ma_custom = ExponentialMovingAverage(window=window, alpha=0.8)
        result_default = ma_default.initialize(values.copy())
        result_custom = ma_custom.initialize(values.copy())
        assert result_default != pytest.approx(result_custom, abs=1e-6)

    def test_custom_alpha_formula(self):
        """Given ``alpha=0.7``, the update follows the weighted blend exactly."""
        alpha = 0.7
        ma = ExponentialMovingAverage(window=10, alpha=alpha)
        ma.initialize(np.array([100.0]))
        result = ma.update(200.0)
        expected = alpha * 200.0 + (1 - alpha) * 100.0
        assert result == pytest.approx(expected, abs=1e-12)


class TestEmaNext:
    """Layer 2 — ``next()`` projection without state mutation."""

    def test_next_returns_correct_value(self):
        """Given a warm EMA, ``next()`` matches the independent closed-form EMA and subsequent ``update()``."""
        window = 5
        alpha = 2.0 / (window + 1)
        ma = ExponentialMovingAverage(window=window)
        ma.initialize(np.array([10.0, 20.0, 30.0]))
        expected = _closed_form_ema([10.0, 20.0, 30.0, 40.0], alpha)
        result = ma.next(40.0)
        assert result == pytest.approx(expected, abs=1e-12)
        assert ma.update(40.0) == pytest.approx(result, abs=1e-12)

    def test_next_does_not_mutate_state(self):
        """Given ``next()``, internal value and history length remain unchanged."""
        ma = ExponentialMovingAverage(window=5)
        ma.initialize(np.array([1.0, 2.0, 3.0]))
        pre_value = ma.get_value()
        pre_len = len(ma)
        ma.next(10.0)
        assert ma.get_value() == pytest.approx(pre_value, abs=1e-12)
        assert len(ma) == pre_len


class TestEmaFormula:
    """Layer 2 — EMA recurrence formula correctness."""

    def test_ema_recurrence_formula(self):
        """Given sequential updates, each result matches the independent closed-form formula."""
        window = 5
        alpha = 2.0 / (window + 1)
        ma = ExponentialMovingAverage(window=window)
        history = [100.0]
        ma.initialize(np.array(history))
        for new_val in [110.0, 105.0, 115.0, 120.0]:
            history.append(new_val)
            expected = _closed_form_ema(history, alpha)
            assert ma.next(new_val) == pytest.approx(expected, abs=1e-12)
            result = ma.update(new_val)
            assert result == pytest.approx(expected, abs=1e-12)

    def test_ema_against_naive_computation(self):
        """Given 50 random values, the EMA aligns with an independent closed-form computation."""
        window = 10
        rng = np.random.default_rng(42)
        values = rng.standard_normal(50)
        ma = ExponentialMovingAverage(window=window)
        alpha = 2.0 / (window + 1)
        ma.update(float(values[0]))
        assert ma.get_value() == pytest.approx(float(values[0]), abs=1e-12)
        for idx in range(1, len(values)):
            expected = _closed_form_ema(values[: idx + 1], alpha)
            result = ma.update(float(values[idx]))
            assert result == pytest.approx(expected, abs=1e-11)

    def test_ema_with_high_alpha(self):
        """Given ``alpha=0.9``, the EMA converges to recent values within two steps."""
        ma = ExponentialMovingAverage(window=10, alpha=0.9)
        ma.initialize(np.array([0.0]))
        ma.update(100.0)
        assert ma.get_value() == pytest.approx(90.0, abs=1e-12)
        ma.update(100.0)
        assert ma.get_value() == pytest.approx(99.0, abs=1e-12)

    def test_ema_with_low_alpha(self):
        """Given ``alpha=0.1``, the EMA changes slowly and tracks the long-term mean."""
        ma = ExponentialMovingAverage(window=10, alpha=0.1)
        ma.initialize(np.array([0.0]))
        ma.update(100.0)
        assert ma.get_value() == pytest.approx(10.0, abs=1e-12)
        ma.update(100.0)
        assert ma.get_value() == pytest.approx(19.0, abs=1e-12)


class TestEmaHistoricalValues:
    """Layer 1 — EMA historical value storage."""

    def test_get_values_after_updates(self):
        """Given updates after initialisation, ``get_values()`` contains all computed EMAs."""
        alpha = 2.0 / (5 + 1)
        ma = ExponentialMovingAverage(window=5)
        samples = [1.0, 2.0, 3.0, 4.0, 5.0]
        ma.initialize(np.array(samples[:3]))
        ma.update(samples[3])
        ma.update(samples[4])
        values = ma.get_values()
        expected = np.array(
            [_closed_form_ema(samples[: k + 1], alpha) for k in range(len(samples))],
            dtype=np.float64,
        )
        np.testing.assert_allclose(values, expected, rtol=1e-12, atol=1e-12)

    def test_len_tracks_stored_values(self):
        """History includes the cold seed and every subsequent update."""
        ma = ExponentialMovingAverage(window=3)
        assert len(ma) == 0
        for index, value in enumerate((1.0, 2.0, 3.0, 4.0), start=1):
            result = ma.update(value)
            assert len(ma) == index
            assert ma.get_values()[-1] == result
