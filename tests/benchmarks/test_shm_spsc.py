"""Regression checks for SHM SPSC benchmark format-2 record alignment."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.ringbuffer import benchmark_shm_spsc


@pytest.mark.parametrize(
    ("payload_size", "expected_record_size"),
    [
        (0, 8),
        (1, 16),
        (7, 16),
        (8, 16),
        (9, 24),
        (15, 24),
        (16, 24),
        (33, 48),
    ],
)
def test_required_spsc_capacity_accounts_for_8_byte_alignment(
    payload_size: int, expected_record_size: int
) -> None:
    num_messages = 15
    assert (
        benchmark_shm_spsc._required_spsc_capacity(0, payload_size, num_messages)
        == num_messages * expected_record_size
    )
    assert benchmark_shm_spsc._required_spsc_capacity(
        256, payload_size, num_messages
    ) == max(256, num_messages * expected_record_size)


def test_non_8_byte_aligned_payload_consume_and_throughput_do_not_deadlock(
    tmp_path: Path,
) -> None:
    # With capacity_bytes=256, payload_size=9, num_messages=15:
    # Unaligned sizing computed max(256, 15 * 17) = 256, while 15 format-2
    # records require 15 * 24 = 360 bytes (causing overwrites and deadlock).
    consume_path = str(tmp_path / "spsc_consume.shm")
    latencies = benchmark_shm_spsc.latency_benchmark_consume(
        capacity_bytes=256,
        payload_size=9,
        num_iterations=15,
        path=consume_path,
    )
    assert len(latencies) == 15

    throughput_path = str(tmp_path / "spsc_throughput.shm")
    prod_ns, cons_ns, prod_count, cons_count = benchmark_shm_spsc.throughput_benchmark(
        capacity_bytes=256,
        payload_size=9,
        num_messages=15,
        path=throughput_path,
    )
    assert prod_ns > 0
    assert cons_ns > 0
    assert prod_count == 15
    assert cons_count == 15
