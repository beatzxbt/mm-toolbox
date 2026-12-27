"""Tests for time utilities.

Layer 1 tests: validate wall-clock and monotonic time unit functions
(seconds, milliseconds, microseconds, nanoseconds) for monotonicity, type
correctness, and scale relationships. Also tests ISO 8601 formatting and
parsing across precisions, boundary values, leap years, errors, and TZ
determinism.
"""

from __future__ import annotations

import re
import time as _time

import pytest

from mm_toolbox.time import (
    iso8601_to_unix,
    time_iso8601,
    time_monotonic_ms,
    time_monotonic_ns,
    time_monotonic_s,
    time_monotonic_us,
    time_ms,
    time_ns,
    time_s,
    time_us,
)


class TestTime:
    """Layer 1: Test wall-clock and monotonic time unit functionality."""

    def test_time_function_types(self) -> None:
        """Given time functions, When called, Then return expected types."""
        assert type(time_s()) is int
        assert type(time_ms()) is int
        assert type(time_us()) is int
        assert type(time_ns()) is int
        assert type(time_monotonic_s()) is int
        assert type(time_monotonic_ms()) is int
        assert type(time_monotonic_us()) is int
        assert type(time_monotonic_ns()) is int
        assert type(time_iso8601()) is str

    def test_monotonic_time_monotonicity(self) -> None:
        """Monotonic clock functions never decrease and advance with elapsed time."""
        s0 = time_monotonic_s()
        ms0 = time_monotonic_ms()
        us0 = time_monotonic_us()
        ns0 = time_monotonic_ns()
        py_mono0 = _time.monotonic_ns()

        _time.sleep(0.015)

        s1 = time_monotonic_s()
        ms1 = time_monotonic_ms()
        us1 = time_monotonic_us()
        ns1 = time_monotonic_ns()
        py_mono1 = _time.monotonic_ns()

        assert s1 >= s0
        assert ms1 > ms0
        assert us1 > us0
        assert ns1 > ns0
        # Elapsed monotonic ns should broadly track Python's monotonic_ns.
        py_elapsed_ms = (py_mono1 - py_mono0) / 1e6
        c_elapsed_ms = (ns1 - ns0) / 1e6
        assert abs(c_elapsed_ms - py_elapsed_ms) < 50.0

    def test_monotonic_time_scale_relationships(self) -> None:
        """Bracketed monotonic captures satisfy exact unit scale bounds without rollover flake."""
        s_before = time_monotonic_s()
        ms = time_monotonic_ms()
        s_after = time_monotonic_s()
        assert s_before * 1000 <= ms < (s_after + 1) * 1000

        ms_before = time_monotonic_ms()
        us = time_monotonic_us()
        ms_after = time_monotonic_ms()
        assert ms_before * 1000 <= us < (ms_after + 1) * 1000

        us_before = time_monotonic_us()
        ns = time_monotonic_ns()
        us_after = time_monotonic_us()
        assert us_before * 1000 <= ns < (us_after + 1) * 1000

    def test_time_units_relative_values(self) -> None:
        """Given concurrent wall-clock capture, Then units increase by factor ~1000."""
        start_s = time_s()
        start_ms = time_ms()
        start_us = time_us()
        start_ns = time_ns()

        assert start_s > 1_700_000_000
        assert start_ms > start_s
        assert start_us > start_ms
        assert start_ns > start_us

    def test_time_units_scale_relationships(self) -> None:
        """Bracketed wall-clock captures satisfy scale bounds even across second boundaries."""
        s_before = time_s()
        ms = time_ms()
        s_after = time_s()
        assert s_before * 1000 <= ms < (s_after + 1) * 1000

        ms_before = time_ms()
        us = time_us()
        ms_after = time_ms()
        assert ms_before * 1000 <= us < (ms_after + 1) * 1000

        us_before = time_us()
        ns = time_ns()
        us_after = time_us()
        assert us_before * 1000 <= ns < (us_after + 1) * 1000


class TestTimeISO8601:
    """Layer 1: Test ISO 8601 time formatting and parsing."""

    def test_iso8601_format_validation(self) -> None:
        """Given current time, When formatted, Then matches expected ISO 8601 pattern."""
        text = time_iso8601()
        assert re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$", text)

    def test_iso8601_current_time_roundtrip(self) -> None:
        """Given current time, When formatted and parsed, Then bracketed by wall clock."""
        ms_before = time_ms()
        text = time_iso8601()
        ms_after = time_ms()
        parsed = iso8601_to_unix(text)
        assert (ms_before / 1000.0) - 0.002 <= parsed <= (ms_after / 1000.0) + 0.002

    def test_iso8601_with_custom_timestamp(self) -> None:
        """Given known timestamp, When formatted, Then exact ISO 8601 string and round-trip."""
        test_timestamp = 1672531200.0  # 2023-01-01 00:00:00 UTC
        text = time_iso8601(test_timestamp)
        assert text == "2023-01-01T00:00:00.000Z"
        assert iso8601_to_unix(text) == test_timestamp

    def test_iso8601_with_millisecond_timestamp(self) -> None:
        """Given millisecond unix timestamp, When formatted, Then includes exact milliseconds."""
        test_timestamp_ms = 1672531200123.0  # 2023-01-01 00:00:00.123 UTC
        text = time_iso8601(test_timestamp_ms)
        assert text == "2023-01-01T00:00:00.123Z"
        assert iso8601_to_unix(text) == pytest.approx(1672531200.123, rel=0.0, abs=1e-9)

    def test_iso8601_with_microsecond_timestamp(self) -> None:
        """Given microsecond unix timestamp, When formatted, Then includes exact microseconds."""
        test_timestamp_us = 1672531200123456.0  # 2023-01-01 00:00:00.123456 UTC
        text = time_iso8601(test_timestamp_us)
        assert text == "2023-01-01T00:00:00.123456Z"
        assert iso8601_to_unix(text) == pytest.approx(
            1672531200.123456, rel=0.0, abs=1e-9
        )

    def test_iso8601_with_nanosecond_timestamp(self) -> None:
        """Given nanosecond unix timestamp, When formatted, Then exact float64 nanoseconds."""
        # 1672531200123456789 rounds to 1672531200123456768 in IEEE-754 float64.
        test_timestamp_ns = 1672531200123456789.0
        text = time_iso8601(test_timestamp_ns)
        assert text == "2023-01-01T00:00:00.123456768Z"

    def test_iso8601_high_magnitude_boundary_no_second_jump(self) -> None:
        """Large integer-valued float timestamps split consistently without +1s jump."""
        # Previously 9223371038999999488.0 / 1e9 rounded up to 9223371039 while
        # the integer modulo produced .999999488, jumping forward by +1.0 second.
        assert time_iso8601(9223371038999999488.0) == "2262-04-11T23:30:38.999999488Z"
        # Largest float64 strictly below 2**63: 9223372036854774784.0
        assert time_iso8601(9223372036854774784.0) == "2262-04-11T23:47:16.854774784Z"
        # Magnitude threshold boundaries (ms / us / ns).
        assert time_iso8601(1e12) == "2001-09-09T01:46:40.000Z"
        assert time_iso8601(1e15) == "2001-09-09T01:46:40.000000Z"
        assert time_iso8601(1e18) == "2001-09-09T01:46:40.000000000Z"

    def test_iso8601_negative_fraction_uses_floor_and_positive_milliseconds(
        self,
    ) -> None:
        """Pre-epoch fractions are represented in the preceding whole second."""
        assert time_iso8601(-0.5) == "1969-12-31T23:59:59.500Z"
        assert time_iso8601(-1.25) == "1969-12-31T23:59:58.750Z"
        assert time_iso8601(-0.0005) == "1969-12-31T23:59:59.999Z"

    @pytest.mark.parametrize("tiny_negative", [-1e-17, -5e-324, -1e-20])
    def test_iso8601_tiny_negative_carries_into_epoch_without_1000ms(
        self, tiny_negative: float
    ) -> None:
        """Tiny negative values whose subsecond rounds to 1000ms carry cleanly into 0.000Z."""
        text = time_iso8601(tiny_negative)
        assert ".1000Z" not in text
        assert text == "1970-01-01T00:00:00.000Z"
        assert iso8601_to_unix(text) == 0.0

    @pytest.mark.parametrize(
        "timestamp,expected",
        [
            (951782400.0, "2000-02-29T00:00:00.000Z"),
            (1709251199.5, "2024-02-29T23:59:59.500Z"),
            (4107542399.0, "2100-02-28T23:59:59.000Z"),
            (4107542400.0, "2100-03-01T00:00:00.000Z"),
        ],
    )
    def test_iso8601_leap_year_boundaries(
        self, timestamp: float, expected: str
    ) -> None:
        """Leap-year (2000, 2024) and non-leap century (2100) dates round-trip exactly."""
        assert time_iso8601(timestamp) == expected
        assert iso8601_to_unix(expected) == timestamp

    @pytest.mark.parametrize(
        "bad_timestamp",
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            float(1 << 63),
            -float(1 << 63),
            float(1 << 64),
            -float(1 << 64),
        ],
    )
    def test_iso8601_invalid_timestamps_raise(self, bad_timestamp: float) -> None:
        """Non-finite and out-of-range timestamps raise RuntimeError."""
        with pytest.raises(RuntimeError):
            time_iso8601(bad_timestamp)

    @pytest.mark.parametrize(
        "bad_iso",
        [
            "",
            "not-a-timestamp",
            "2023-13-01T00:00:00Z",
            "2023-02-29T00:00:00Z",
            "2100-02-29T00:00:00Z",
        ],
    )
    def test_iso8601_to_unix_invalid_strings_raise(self, bad_iso: str) -> None:
        """Malformed or impossible ISO 8601 strings raise ValueError."""
        with pytest.raises(ValueError):
            iso8601_to_unix(bad_iso)

    def test_iso8601_to_unix_naive_is_utc_deterministic_across_tz(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Naive ISO 8601 strings always parse as UTC regardless of host TZ."""
        expected = 1672531200.0
        assert iso8601_to_unix("2023-01-01T00:00:00Z") == expected

        monkeypatch.setenv("TZ", "America/New_York")
        _time.tzset()
        try:
            assert iso8601_to_unix("2023-01-01T00:00:00") == expected
            assert iso8601_to_unix("2023-01-01T00:00:00.500") == expected + 0.5
        finally:
            monkeypatch.undo()
            _time.tzset()

    def test_iso8601_parse_validation(self) -> None:
        """Given known ISO 8601 strings, When parsed, Then exact UTC Unix timestamps."""
        assert iso8601_to_unix("2023-06-15T12:30:45.123Z") == pytest.approx(
            1686832245.123, rel=0.0, abs=1e-9
        )
        assert iso8601_to_unix("1970-01-01T00:00:00.000Z") == 0.0
        assert iso8601_to_unix("2023-01-01T02:00:00+02:00") == 1672531200.0
