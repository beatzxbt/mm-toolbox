"""Orderbook benchmark CLI, operation-limit, and snapshot-discovery checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.orderbook import (
    benchmark_advanced_orderbook,
    benchmark_standard_orderbook,
)


def _sample_snapshot(num_levels: int = 500) -> dict:
    return {
        "type": "snapshot",
        "data": {
            "bids": [[f"{100.00 - 0.01 * i:.2f}", "1.000"] for i in range(num_levels)],
            "asks": [[f"{100.01 + 0.01 * i:.2f}", "1.500"] for i in range(num_levels)],
        },
    }


def _sample_bbo(bid: str = "100.00", ask: str = "100.01") -> dict:
    return {
        "type": "bbo",
        "data": {"b": bid, "B": "1.000", "a": ask, "A": "1.500"},
    }


def _sample_delta(price: str = "100.00", qty: str = "3.000") -> dict:
    return {
        "type": "delta",
        "data": {"b": [[price, qty]], "a": []},
    }


@pytest.mark.parametrize(
    ("script", "extra_args"),
    [
        ("benchmark_standard_orderbook.py", []),
        ("benchmark_advanced_orderbook.py", []),
        ("benchmark_advanced_orderbook.py", ["--multi-size"]),
    ],
)
def test_missing_orderbook_capture_exits_nonzero(tmp_path, script, extra_args):
    project = Path(__file__).resolve().parents[2]
    input_path = tmp_path / "missing.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(project / "benchmarks" / "orderbook" / script),
            "--input",
            str(input_path),
            "--operations",
            "2",
            "--warmup",
            "0",
            *extra_args,
        ],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )

    assert result.returncode != 0
    assert f"Input file not found: {input_path}" in result.stderr
    assert "collect_data.py --output <path>" in result.stderr
    assert "--input" in result.stderr


@pytest.mark.parametrize(
    "module",
    [benchmark_standard_orderbook, benchmark_advanced_orderbook],
)
def test_operations_100000_is_not_treated_as_unlimited(monkeypatch, module):
    captured = {}

    def capture_config(args):
        config = orig_build(args)
        captured["num_operations"] = config.num_operations
        raise SystemExit(0)

    orig_build = module._build_config_from_args
    monkeypatch.setattr(module, "_build_config_from_args", capture_config)

    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit):
        module.main()
    assert captured["num_operations"] == 0

    monkeypatch.setattr(sys, "argv", ["prog", "--operations", "100000"])
    with pytest.raises(SystemExit):
        module.main()
    assert captured["num_operations"] == 100_000


@pytest.mark.parametrize(
    ("runner_cls", "config_cls"),
    [
        (
            benchmark_standard_orderbook.StandardOrderbookBenchmark,
            benchmark_standard_orderbook.StandardOrderbookBenchmarkConfig,
        ),
        (
            benchmark_advanced_orderbook.AdvancedOrderbookBenchmark,
            benchmark_advanced_orderbook.AdvancedOrderbookBenchmarkConfig,
        ),
    ],
)
def test_dynamic_snapshot_location_skips_pre_snapshot_events(runner_cls, config_cls):
    messages = [
        _sample_delta("99.98", "1.000"),
        _sample_bbo("99.99", "100.02"),
        _sample_snapshot(),
        _sample_delta("100.00", "2.000"),  # warmup
        _sample_bbo("100.00", "100.01"),  # measured #1
        _sample_delta("99.99", "4.000"),  # measured #2
    ]
    runner = runner_cls(config_cls(warmup_operations=1, num_operations=0))
    runner.set_messages(messages)
    stats = runner.run()

    assert stats.total_operations == 2
    bbo = stats.get_operation("bbo")
    delta = stats.get_operation("delta")
    assert bbo is not None and len(bbo.latencies_ns) == 1
    assert delta is not None and len(delta.latencies_ns) == 1
    assert stats.get_operation("snapshot") is None


@pytest.mark.parametrize(
    ("runner_cls", "config_cls"),
    [
        (
            benchmark_standard_orderbook.StandardOrderbookBenchmark,
            benchmark_standard_orderbook.StandardOrderbookBenchmarkConfig,
        ),
        (
            benchmark_advanced_orderbook.AdvancedOrderbookBenchmark,
            benchmark_advanced_orderbook.AdvancedOrderbookBenchmarkConfig,
        ),
    ],
)
def test_missing_snapshot_raises_runtime_error(runner_cls, config_cls):
    runner = runner_cls(config_cls(warmup_operations=0, num_operations=0))
    runner.set_messages([_sample_delta(), _sample_bbo()])
    with pytest.raises(RuntimeError, match="No initial snapshot"):
        runner.run()
