"""Layer 1 — Primitives tests for bounds-based filter utilities.

Covers ``DataBoundsFilter`` construction validation, bound inclusivity,
out-of-range reset behaviour, and the explicit ``reset`` flag.
"""

from __future__ import annotations

import pytest

from mm_toolbox.misc.filter import DataBoundsFilter


class TestDataBoundsFilterInitialization:
    """Layer 1 — ``DataBoundsFilter`` initialisation and first-update behaviour."""

    def test_first_check_initializes_bounds(self) -> None:
        """Given the first value, bounds are initialised around it; the next value inside the band is rejected."""
        filt = DataBoundsFilter(10.0)

        assert filt.check_and_update(100.0) is True
        assert filt.check_and_update(105.0) is False
        assert filt.check_and_update(111.0) is True

    @pytest.mark.parametrize("zero", [0.0, -0.0])
    def test_first_check_with_zero_initializes_filter(self, zero: float) -> None:
        """Uninitialized filter returns True on 0.0 / -0.0, then rejects repeated zero."""
        filt = DataBoundsFilter(10.0)

        assert filt.check_and_update(zero) is True
        assert filt.check_and_update(0.0) is False
        assert filt.check_and_update(-0.0) is False
        assert filt.check_and_update(1e-12) is True

    def test_explicit_reset_zero_initializes_bounds(self) -> None:
        """Explicit reset(0.0) initializes bounds around zero so subsequent 0.0 returns False."""
        filt = DataBoundsFilter(10.0)
        filt.reset(0.0)

        assert filt.check_and_update(0.0) is False
        assert filt.check_and_update(1e-9) is True


class TestDataBoundsFilterBounds:
    """Layer 1 — Bound inclusivity and out-of-range update behaviour."""

    def test_bounds_are_inclusive(self) -> None:
        """Given values exactly at the ±threshold boundary, they are accepted without reset."""
        filt = DataBoundsFilter(10.0)
        filt.reset(100.0)

        assert filt.check_and_update(90.0) is False
        assert filt.check_and_update(110.0) is False

    def test_outside_bounds_triggers_update_and_recenters(self) -> None:
        """Given values outside ±threshold, the filter recenters around the new value."""
        filt = DataBoundsFilter(10.0)

        filt.reset(100.0)
        assert filt.check_and_update(89.99) is True
        # Bounds are now [89.99 * 0.9, 89.99 * 1.1] = [80.991, 98.989].
        assert filt.check_and_update(81.0) is False
        assert filt.check_and_update(98.9) is False
        assert filt.check_and_update(99.0) is True

        filt.reset(100.0)
        assert filt.check_and_update(110.01) is True
        # Bounds are now [110.01 * 0.9, 110.01 * 1.1] = [99.009, 121.011].
        assert filt.check_and_update(121.0) is False
        assert filt.check_and_update(100.0) is False
        assert filt.check_and_update(99.0) is True

    def test_negative_reference_uses_symmetric_bounds(self) -> None:
        """Negative references use their magnitude for the percentage radius."""
        filt = DataBoundsFilter(1.0)
        filt.reset(-100.0)

        assert filt.check_and_update(-100.0) is False
        assert filt.check_and_update(-100.5) is False
        assert filt.check_and_update(-99.5) is False
        assert filt.check_and_update(-98.99) is True
        assert filt.check_and_update(-98.99) is False

    def test_extreme_finite_values(self) -> None:
        """Extreme finite floats (±1.5e308 and min positive subnormal) behave safely."""
        filt = DataBoundsFilter(50.0)
        assert filt.check_and_update(1.5e308) is True
        assert filt.check_and_update(1.7e308) is False
        assert filt.check_and_update(5.0e307) is True

        filt_neg = DataBoundsFilter(50.0)
        assert filt_neg.check_and_update(-1.5e308) is True
        assert filt_neg.check_and_update(-1.7e308) is False
        assert filt_neg.check_and_update(-5.0e307) is True

        filt_sub = DataBoundsFilter(10.0)
        assert filt_sub.check_and_update(5e-324) is True
        assert filt_sub.check_and_update(5e-324) is False
        assert filt_sub.check_and_update(1e-323) is True

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
    def test_nonfinite_values_are_rejected(self, value: float) -> None:
        """Non-finite observations cannot poison bounds silently."""
        filt = DataBoundsFilter(1.0)

        with pytest.raises(ValueError, match="value must be finite"):
            filt.reset(value)
        with pytest.raises(ValueError, match="value must be finite"):
            filt.check_and_update(value)


class TestDataBoundsFilterResetFlag:
    """Layer 1 — Explicit reset-flag behaviour."""

    def test_reset_flag_forces_update_with_distinct_center(self) -> None:
        """Given ``reset=True``, the filter re-bounds around the new distinct value."""
        filt = DataBoundsFilter(5.0)
        filt.reset(100.0)

        assert filt.check_and_update(100.0, reset=True) is True
        assert filt.check_and_update(100.0) is False

        # Re-center to a distinct value inside or outside the old band.
        assert filt.check_and_update(50.0, reset=True) is True
        assert filt.check_and_update(52.0) is False
        assert filt.check_and_update(47.5) is False
        assert filt.check_and_update(100.0) is True


class TestDataBoundsFilterThresholdValidation:
    """Layer 1 — Constructor threshold-validation tests."""

    @pytest.mark.parametrize(
        "threshold_pct",
        [
            0.0,
            100.0,
            -1.0,
            150.0,
            1e-322,
            5e-324,
            float("nan"),
            float("inf"),
            -float("inf"),
        ],
    )
    def test_threshold_must_be_within_bounds(self, threshold_pct: float) -> None:
        """Thresholds outside (0, 100) or underflowing to zero raise ``ValueError``."""
        with pytest.raises(ValueError):
            DataBoundsFilter(threshold_pct)
