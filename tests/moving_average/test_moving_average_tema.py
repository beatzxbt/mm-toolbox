"""Layer 1–3 — Tests for TimeExponentialMovingAverage (TEMA).

TEMA uses elapsed monotonic time to compute the exponential decay weight
(alpha) of each new sample. Tests here cover constructor validation,
initialisation semantics, the read-only nature of ``next()``, state mutation
by ``update()``, and the fast-mode memory trade-off.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from mm_toolbox.moving_average import TimeExponentialMovingAverage
from mm_toolbox.time import time_monotonic_ns
from .tema_clock import last_time_ns, next_at, set_time_ns, update_at


class TestTemaConstructorValidation:
    """Layer 1 — Primitive validation of the constructor."""

    def test_half_life_positive_ok(self):
        """Given a positive half-life, construction succeeds."""
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        assert isinstance(tema, TimeExponentialMovingAverage)

    def test_half_life_zero_raises(self):
        """Given ``half_life_s=0``, construction raises ``ValueError``."""
        with pytest.raises(ValueError, match="Half life must be positive"):
            TimeExponentialMovingAverage(window=2, half_life_s=0.0)

    def test_half_life_negative_raises(self):
        """Given ``half_life_s<0``, construction raises ``ValueError``."""
        with pytest.raises(ValueError, match="Half life must be positive"):
            TimeExponentialMovingAverage(window=2, half_life_s=-0.5)

    @pytest.mark.parametrize("half_life_s", [float("nan"), float("inf"), -float("inf")])
    def test_half_life_must_be_finite(self, half_life_s: float):
        """Non-finite decay configuration is rejected before the first update."""
        with pytest.raises(ValueError, match="finite"):
            TimeExponentialMovingAverage(window=2, half_life_s=half_life_s)

    @pytest.mark.parametrize("half_life_s", [1e-309, 5e-324])
    def test_tiny_half_life_rejected_before_ringbuffer_allocation(
        self, half_life_s: float
    ):
        """Subnormal/underflowing half-lives raise before allocating output history."""
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[1]
            with pytest.raises(ValueError, match="too small"):
                TimeExponentialMovingAverage(window=2**24, half_life_s=half_life_s)
            # Peak memory growth must stay tiny (no 128 MiB ringbuffer allocated).
            assert tracemalloc.get_traced_memory()[1] - before < 1024 * 1024
        finally:
            if not was_tracing:
                tracemalloc.stop()


class TestTemaInitialize:
    """Layer 1 — Validation and warm-up behaviour of ``initialize()``."""

    def test_initialize_uses_one_clock_origin(self):
        """Untimed historical samples cannot acquire decay from CPU timing."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1e-9)
        assert tema.initialize(np.array([10.0, 20.0, 30.0])) == 10.0
        np.testing.assert_array_equal(tema.get_values(), [10.0, 10.0, 10.0])

    def test_initialize_empty_raises(self):
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        with pytest.raises(ValueError, match="empty"):
            tema.initialize(np.array([], dtype=np.float64))

    def test_initialize_single_value_seeds_history(self):
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        assert tema.initialize(np.array([42.0])) == 42.0
        np.testing.assert_array_equal(tema.get_values(), [42.0])

    def test_initialize_warms_correctly(self):
        """Given a valid array, the MA is warm and the ringbuffer is populated."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0)
        values = np.array([10.0, 10.0], dtype=np.float64)

        result = tema.initialize(values)

        assert tema.get_value() == result
        assert len(tema) == 2

    def test_initialize_clears_previous_state(self):
        """Given a second ``initialize()`` call, prior state is fully discarded."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0)
        tema.initialize(np.array([1.0, 2.0], dtype=np.float64))
        old_value = tema.get_value()

        tema.initialize(np.array([100.0, 100.0], dtype=np.float64))

        assert tema.get_value() != old_value
        assert tema.get_value() == pytest.approx(100.0, abs=1e-9)

    def test_initialize_resets_elapsed_time_origin(self):
        """Reinitialization starts a new elapsed-time baseline."""
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        set_time_ns(tema, 1)

        result = tema.initialize(np.array([100.0, 0.0], dtype=np.float64))

        assert last_time_ns(tema) > 1
        assert result == 100.0

    def test_initialize_caps_history_pushes_to_ringbuffer_capacity(self):
        """Warmup arrays much larger than capacity only retain capacity elements."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0)
        values = np.arange(10_000, dtype=np.float64)
        assert tema.initialize(values) == 0.0
        assert len(tema) == 4
        np.testing.assert_array_equal(tema.get_values(), [0.0, 0.0, 0.0, 0.0])


class TestTemaNext:
    """Layer 2 — ``next()`` must be a pure projection without side effects."""

    def test_next_before_warm_returns_input(self):
        """Given a cold MA, ``next()`` returns the input and leaves visible state unchanged."""
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        result = tema.next(42.0)

        assert result == pytest.approx(42.0)
        assert tema.get_value() == pytest.approx(0.0)

    def test_next_does_not_mutate_state(self):
        """Given a warm MA, ``next()`` leaves all internal state intact.

        This is a critical regression test: if ``next()`` advanced the internal
        timestamp, subsequent ``update()`` calls would use a smaller dt and
        produce incorrect alpha values.
        """
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        tema.initialize(np.array([10.0, 10.0], dtype=np.float64))

        value_before = tema.get_value()
        len_before = len(tema)
        values_before = tema.get_values().copy()
        timestamp_before = time_monotonic_ns()
        set_time_ns(tema, timestamp_before)

        _ = tema.next(20.0)

        assert tema.get_value() == pytest.approx(value_before, abs=1e-12)
        assert len(tema) == len_before
        np.testing.assert_array_equal(tema.get_values(), values_before)
        assert last_time_ns(tema) == timestamp_before

    def test_next_formula_is_consistent(self):
        """A preview uses the exact subsecond interval supplied by the caller."""
        half_life = 1.0
        tema = TimeExponentialMovingAverage(window=2, half_life_s=half_life)
        tema.initialize(np.array([0.0, 0.0], dtype=np.float64))
        set_time_ns(tema, 1_000_000_000)

        projected = next_at(tema, 10.0, 1_500_000_000)
        alpha = -np.expm1(-np.log(2.0) * 0.5 / half_life)

        assert projected == pytest.approx(alpha * 10.0, abs=1e-12)
        assert last_time_ns(tema) == 1_000_000_000


class TestTemaUpdate:
    """Layer 2 — ``update()`` must advance time and mutate state correctly."""

    def test_update_advances_time_s_and_value(self):
        """The native update helper applies an exact half-second interval."""
        half_life = 1.0
        tema = TimeExponentialMovingAverage(window=2, half_life_s=half_life)
        tema.initialize(np.array([0.0, 0.0], dtype=np.float64))
        set_time_ns(tema, 1_000_000_000)

        result = update_at(tema, 10.0, 1_500_000_000)
        alpha = -np.expm1(-np.log(2.0) * 0.5 / half_life)

        assert result == pytest.approx(alpha * 10.0, abs=1e-12)
        assert tema.get_value() == pytest.approx(result)
        assert last_time_ns(tema) == 1_500_000_000

    def test_update_pushes_to_ringbuffer(self):
        """Given controlled ``update_at()``, the exact computed value appears in history."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0)
        tema.initialize(np.array([1.0, 1.0], dtype=np.float64))
        set_time_ns(tema, 1_000_000_000)
        prev_len = len(tema)

        result = update_at(tema, 2.0, 2_000_000_000)

        assert result == pytest.approx(1.5, abs=1e-12)
        assert len(tema) == prev_len + 1
        assert tema.get_values()[-1] == result

    def test_half_life_exact_power_of_two_identities(self):
        """Independent half-life identities: after k half-lives, residual weight is 2^-k."""
        half_life_s = 0.5
        half_life_ns = int(half_life_s * 1_000_000_000)

        # Single jump of k half-lives from 0.0 toward 1.0 yields 1 - 2^-k.
        for k in (1, 2, 3, 4, 8):
            tema = TimeExponentialMovingAverage(window=2, half_life_s=half_life_s)
            tema.initialize(np.array([0.0], dtype=np.float64))
            set_time_ns(tema, 1_000_000_000)
            expected = 1.0 - (2.0**-k)
            assert next_at(
                tema, 1.0, 1_000_000_000 + k * half_life_ns
            ) == pytest.approx(expected, abs=1e-12)
            assert update_at(
                tema, 1.0, 1_000_000_000 + k * half_life_ns
            ) == pytest.approx(expected, abs=1e-12)

        # Repeated 1-half-life steps from 1.0 toward 0.0 yield 2^-k sequentially.
        decay = TimeExponentialMovingAverage(window=8, half_life_s=half_life_s)
        decay.initialize(np.array([1.0], dtype=np.float64))
        ts = 1_000_000_000
        set_time_ns(decay, ts)
        for k in range(1, 7):
            ts += half_life_ns
            assert update_at(decay, 0.0, ts) == pytest.approx(2.0**-k, abs=1e-12)

    def test_zero_and_backward_dt_preserve_value_and_never_rewind_clock(self):
        """``dt == 0`` and ``dt < 0`` apply zero weight and never rewind ``_time_ns``."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0)
        tema.initialize(np.array([10.0], dtype=np.float64))
        set_time_ns(tema, 5_000_000_000)

        # dt == 0
        assert next_at(tema, 999.0, 5_000_000_000) == 10.0
        assert update_at(tema, 999.0, 5_000_000_000) == 10.0
        assert last_time_ns(tema) == 5_000_000_000

        # dt < 0 (backward timestamp)
        assert next_at(tema, 999.0, 1_000_000_000) == 10.0
        assert update_at(tema, 999.0, 1_000_000_000) == 10.0
        # Clock MUST NOT rewind to 1_000_000_000.
        assert last_time_ns(tema) == 5_000_000_000

        # Subsequent forward update 1 half-life past 5s (at 6s) decays by exactly 0.5, not 5 half-lives!
        assert update_at(tema, 20.0, 6_000_000_000) == pytest.approx(15.0, abs=1e-12)
        assert last_time_ns(tema) == 6_000_000_000

    def test_int64_timestamp_difference_overflow_is_safe(self):
        """Elapsed time exceeding ``INT64_MAX`` uses unsigned subtraction without signed overflow UB."""
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        tema.initialize(np.array([0.0], dtype=np.float64))
        start_ns = -(1 << 62)
        end_ns = (1 << 62) + 1000
        set_time_ns(tema, start_ns)

        # True elapsed time is (2**63 + 1000) ns >> half-life, so alpha saturates to 1.0.
        assert next_at(tema, 42.0, end_ns) == pytest.approx(42.0, abs=1e-12)
        assert update_at(tema, 42.0, end_ns) == pytest.approx(42.0, abs=1e-12)
        assert last_time_ns(tema) == end_ns

    def test_update_before_warm_sets_value(self):
        """Given a cold MA, the first ``update()`` warms it with the input value."""
        tema = TimeExponentialMovingAverage(window=2, half_life_s=1.0)
        result = tema.update(99.0)

        assert result == pytest.approx(99.0)
        assert tema.get_value() == pytest.approx(99.0)
        np.testing.assert_array_equal(tema.get_values(), [99.0])

    def test_update_alpha_accuracy(self):
        """The update recurrence agrees with an exact monotonic interval."""
        half_life = 1.0
        tema = TimeExponentialMovingAverage(window=2, half_life_s=half_life)
        tema.initialize(np.array([10.0, 10.0], dtype=np.float64))
        set_time_ns(tema, 2_000_000_000)

        result = update_at(tema, 20.0, 2_500_000_000)
        alpha = -np.expm1(-np.log(2.0) * 0.5 / half_life)

        assert result == pytest.approx(10.0 + alpha * 10.0, abs=1e-12)
        assert last_time_ns(tema) == 2_500_000_000


class TestTemaFastVsNormalMode:
    """Layer 3 — Fast mode must suppress history storage."""

    def test_normal_mode_keeps_history(self):
        """Given normal mode, ``get_values()`` and ``len()`` succeed."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0, is_fast=False)
        tema.initialize(np.array([1.0, 2.0, 3.0], dtype=np.float64))

        history = tema.get_values()
        assert len(history) == 3
        assert len(tema) == 3

    def test_fast_mode_raises_on_history_access(self):
        """Given fast mode, history queries raise ``ValueError``."""
        tema = TimeExponentialMovingAverage(window=4, half_life_s=1.0, is_fast=True)
        tema.initialize(np.array([1.0, 2.0, 3.0], dtype=np.float64))

        with pytest.raises(ValueError, match="fast mode"):
            tema.get_values()

        with pytest.raises(ValueError, match="fast mode"):
            len(tema)

    def test_fast_mode_still_computes_value(self):
        """Given identical inputs, fast and normal modes produce the same current value."""
        tema_fast = TimeExponentialMovingAverage(
            window=2, half_life_s=1.0, is_fast=True
        )
        tema_norm = TimeExponentialMovingAverage(
            window=2, half_life_s=1.0, is_fast=False
        )

        init_vals = np.array([0.0, 0.0], dtype=np.float64)
        tema_fast.initialize(init_vals.copy())
        tema_norm.initialize(init_vals.copy())

        set_time_ns(tema_fast, 1_000_000_000)
        set_time_ns(tema_norm, 1_000_000_000)
        fast_result = update_at(tema_fast, 10.0, 2_000_000_000)
        norm_result = update_at(tema_norm, 10.0, 2_000_000_000)

        assert fast_result == norm_result
        assert tema_fast.get_value() == tema_norm.get_value()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
