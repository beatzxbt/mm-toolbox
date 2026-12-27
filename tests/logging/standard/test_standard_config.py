"""Layer 1 — Primitives tests for standard logger configuration.

Covers ``LoggerConfig`` default values, validation of flush thresholds and
intervals, format-string requirements, and acceptance of every ``LogLevel``
enum member.
"""

import math

import pytest

from mm_toolbox.logging.standard import LoggerConfig


class TestLoggerConfigDefaults:
    """Layer 1 — Default-value primitive tests."""

    def test_default_values(self) -> None:
        """Given no constructor arguments, defaults match the documented specification."""
        cfg = LoggerConfig()
        assert cfg.base_level.name == "INFO"
        assert cfg.do_stdout is True
        assert cfg.flush_on_size is True
        assert cfg.flush_size_threshold == 1000
        assert cfg.flush_on_interval is False
        assert cfg.flush_interval_s == 1.0


class TestLoggerConfigValidation:
    """Layer 1 — Input-validation primitive tests."""

    def test_invalid_flush_size_threshold(self) -> None:
        """Given ``flush_on_size=True`` and threshold=0, construction raises ValueError."""
        with pytest.raises(ValueError):
            LoggerConfig(flush_on_size=True, flush_size_threshold=0)

    def test_negative_flush_size_threshold(self) -> None:
        """Given a negative flush threshold, construction raises ValueError."""
        with pytest.raises(ValueError):
            LoggerConfig(flush_on_size=True, flush_size_threshold=-1)

    @pytest.mark.parametrize("interval", [0.0, -1.0, math.nan, math.inf, -math.inf])
    def test_invalid_flush_interval(self, interval: float) -> None:
        """Enabled intervals must be finite and positive."""
        with pytest.raises(ValueError):
            LoggerConfig(flush_on_interval=True, flush_interval_s=interval)

    def test_flush_interval_ignored_when_disabled(self) -> None:
        """Given ``flush_on_interval=False``, an invalid interval is accepted without error."""
        cfg = LoggerConfig(flush_on_interval=False, flush_interval_s=0.0)
        assert cfg.flush_interval_s == 0.0

    def test_invalid_format_string(self) -> None:
        """Given a format string missing ``%(message)s``, construction raises ValueError."""
        with pytest.raises(ValueError):
            LoggerConfig(str_format="%(asctime)s - %(levelname)s")

    @pytest.mark.parametrize(
        "malformed_format",
        [
            "%(message)s %(unknown)s",
            "%(message)s %d",
            "%(message)s %(levelname)d",
            "%(message)s %",
            "%(message)s %(asctime)",
        ],
    )
    def test_malformed_format_string_raises(self, malformed_format: str) -> None:
        """Given malformed format placeholders or syntax, construction raises ValueError."""
        with pytest.raises(ValueError):
            LoggerConfig(str_format=malformed_format)

    @pytest.mark.parametrize("bad_type_format", [None, 123])
    def test_non_string_format_raises(self, bad_type_format: object) -> None:
        """Given a non-string format, construction raises TypeError."""
        with pytest.raises(TypeError):
            LoggerConfig(str_format=bad_type_format)  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        "invalid_level",
        [True, False, 0.0, 1.0, 2.0, 2.5, "INFO", -1, 5, 255],
    )
    def test_invalid_base_level_rejected(self, invalid_level: object) -> None:
        """Booleans, floats, strings, and out-of-range ints are rejected for base_level."""
        with pytest.raises(ValueError):
            LoggerConfig(base_level=invalid_level)  # ty: ignore[invalid-argument-type]

        cfg = LoggerConfig()
        with pytest.raises(ValueError):
            cfg.base_level = invalid_level  # ty: ignore[invalid-assignment]
        with pytest.raises(ValueError):
            cfg.set_base_level(invalid_level)  # ty: ignore[invalid-argument-type]

    def test_custom_format_with_all_placeholders(self) -> None:
        """Given a format string with all required placeholders, construction succeeds."""
        fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        cfg = LoggerConfig(str_format=fmt)
        assert cfg.str_format == fmt
