"""Shared candle contracts: state, validation, replay, storage and delivery."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from typing import cast

import msgspec
import pytest

from mm_toolbox.candles import (
    MultiCandles,
    PriceCandles,
    TickCandles,
    TimeCandles,
    VolumeCandles,
)
from mm_toolbox.candles.base import BaseCandles, Candle, Trade
from tests.candles.bank import assert_candle, trade

CandleFactory = Callable[[int, bool], BaseCandles]
FACTORIES: tuple[CandleFactory, ...] = (
    lambda n, s: TickCandles(100, n, s),
    lambda n, s: TimeCandles(3600.0, n, s),
    lambda n, s: PriceCandles(1000.0, n, s),
    lambda n, s: VolumeCandles(1000.0, n, s),
    lambda n, s: MultiCandles(3600.0, 100, 1000.0, n, s),
)
CLOSING_FACTORIES: tuple[CandleFactory, ...] = (
    lambda n, s: TickCandles(2, n, s),
    lambda n, s: TimeCandles(1.0, n, s),
    lambda n, s: PriceCandles(1.0, n, s),
    lambda n, s: VolumeCandles(2.0, n, s),
    lambda n, s: MultiCandles(1.0, 2, 2.0, n, s),
)
VARIANT_NAMES = ("tick", "time", "price", "volume", "multi")


@pytest.fixture(params=FACTORIES, ids=VARIANT_NAMES)
def factory(request: pytest.FixtureRequest) -> CandleFactory:
    return cast(CandleFactory, request.param)


@pytest.fixture
def populated_candle() -> Candle:
    return Candle(
        open_time_ms=1000,
        close_time_ms=2000,
        open_price=100.0,
        high_price=102.0,
        low_price=99.0,
        close_price=101.0,
        buy_size=1.0,
        buy_volume=100.0,
        sell_size=2.0,
        sell_volume=202.0,
        vwap=302.0 / 3.0,
        num_trades=2,
        trades=[trade(1000), trade(2000, size=2.0, price=101.0, is_buy=False)],
    )


def test_trade_value_and_immutability() -> None:
    record = trade(1000, size=2.5)
    assert record.value == 250.0
    assert trade(1000, size=0.0).value == 0.0
    with pytest.raises(AttributeError):
        record.price = 99.0  # ty: ignore[invalid-assignment]


def test_empty_candles_have_independent_trade_lists() -> None:
    first, second = Candle.empty(), Candle.empty()
    assert first == second
    assert first.trades is not second.trades
    first.trades.append(trade(0))
    assert second.trades == []


def test_reset_clears_every_field(populated_candle: Candle) -> None:
    populated_candle.reset()
    assert populated_candle == Candle.empty()


@pytest.mark.parametrize("include_trades", [False, True])
def test_copy_preserves_metadata_and_owns_its_trade_list(
    populated_candle: Candle, include_trades: bool
) -> None:
    copied = populated_candle.copy(include_trades=include_trades)
    assert copied is not populated_candle
    assert copied.copy(include_trades=False) == populated_candle.copy(
        include_trades=False
    )
    assert copied.trades is not populated_candle.trades
    if include_trades:
        assert copied.trades == populated_candle.trades
        assert copied.trades[0] is populated_candle.trades[0]
    else:
        assert copied.trades == []
    populated_candle.reset()
    assert copied.num_trades == 2
    assert len(copied.trades) == (2 if include_trades else 0)


@pytest.mark.parametrize("capacity", [0, -1, -100])
def test_invalid_capacity(factory: CandleFactory, capacity: int) -> None:
    with pytest.raises(ValueError):
        factory(capacity, True)


@pytest.mark.parametrize("capacity", [0, -1, -100])
def test_base_candles_invalid_capacity(capacity: int) -> None:
    with pytest.raises(ValueError):
        BaseCandles(num_candles=capacity)


def test_base_candles_process_trade_not_implemented() -> None:
    base = BaseCandles(num_candles=4)
    with pytest.raises(NotImplementedError):
        base.process_trade(trade(1000))
    with pytest.raises(NotImplementedError):
        base.initialize([trade(1000)])


def test_empty_history_indexing_and_slicing_errors(factory: CandleFactory) -> None:
    candles = factory(4, True)
    with pytest.raises(IndexError):
        _ = candles[0]
    with pytest.raises(IndexError):
        _ = candles[-1]
    with pytest.raises(TypeError):
        _ = candles[0:1]  # ty: ignore[invalid-argument-type]


@pytest.mark.asyncio
async def test_non_power_of_two_capacity_history_and_pending_bounds() -> None:
    # num_candles=3 rounds ringbuffer up to 4 while pending delivery maxlen stays 3.
    candles = TickCandles(1, num_candles=3)
    for ts in range(1, 7):
        candles.process_trade(trade(ts))
    assert len(candles) == 4
    assert [c.close_time_ms for c in candles] == [3, 4, 5, 6]
    with pytest.raises(RuntimeError, match="3 pending candles were dropped"):
        await anext(candles)
    assert [(await anext(candles)).close_time_ms for _ in range(3)] == [4, 5, 6]


@pytest.mark.parametrize("store_trades", [False, True])
def test_shared_aggregation_and_trade_storage(
    factory: CandleFactory, store_trades: bool
) -> None:
    candles = factory(8, store_trades)
    records = (
        trade(1000, size=2.0),
        trade(2000, price=110.0),
        trade(3000, price=90.0, is_buy=False),
    )
    for record in records:
        candles.process_trade(record)
    assert len(candles) == 0
    assert_candle(candles.latest_candle, records, store_trades)


@pytest.mark.parametrize("factory", CLOSING_FACTORIES, ids=VARIANT_NAMES)
@pytest.mark.parametrize("store_trades", [False, True])
@pytest.mark.asyncio
async def test_closed_history_and_delivery_respect_trade_storage(
    factory: CandleFactory, store_trades: bool
) -> None:
    candles = factory(8, store_trades)
    candles.process_trade(trade(1000))
    candles.process_trade(trade(2000, price=102.0))
    closed = await anext(candles)
    assert closed is candles[0]
    assert len(closed.trades) == (closed.num_trades if store_trades else 0)
    snapshot = closed.copy()
    candles.process_trade(trade(3000, price=103.0))
    assert closed == snapshot


def test_vwap_starts_fresh_after_completion() -> None:
    candles = TickCandles(2)
    candles.process_trade(trade(1000, size=2.0))
    candles.process_trade(trade(2000, price=200.0))
    assert candles[0].vwap == pytest.approx(400.0 / 3.0)
    last = trade(3000, price=50.0, size=4.0)
    candles.process_trade(last)
    assert_candle(candles.latest_candle, (last,))


@pytest.mark.parametrize("capacity", [1, 2, 4])
def test_history_indexing_and_iteration_after_wrap(capacity: int) -> None:
    candles = TickCandles(1, num_candles=capacity)
    assert list(candles) == []
    for i in range(20):
        candles.process_trade(trade(i, price=100.0 + i))
    expected = list(range(20 - capacity, 20))
    assert [c.close_time_ms for c in candles] == expected
    assert [candles[i].close_time_ms for i in range(capacity)] == expected
    assert [candles[i - capacity].close_time_ms for i in range(capacity)] == expected
    for index in (capacity, -capacity - 1, 10**100, -(10**100)):
        with pytest.raises(IndexError):
            _ = candles[index]


def test_initialize_replaces_history_and_resets_vwap(factory: CandleFactory) -> None:
    candles = factory(8, True)
    candles.process_trade(trade(10000, price=1000.0, size=50.0))
    records = [trade(1000, price=50.0), trade(2000, price=60.0, is_buy=False)]
    candles.initialize(records)
    assert len(candles) == 0
    assert_candle(candles.latest_candle, tuple(records))


def test_time_reinitialize_resets_trigger_anchor() -> None:
    candles = TimeCandles(10.0)
    candles.initialize([trade(100000), trade(110000, price=101.0)])
    assert len(candles) == 1
    candles.initialize([trade(0), trade(10000, price=110.0)])
    assert len(candles) == 1
    assert_candle(candles[0], (trade(0),))
    assert_candle(candles.latest_candle, (trade(10000, price=110.0),))


@pytest.mark.parametrize("factory", CLOSING_FACTORIES, ids=VARIANT_NAMES)
@pytest.mark.parametrize("store_trades", [False, True])
def test_reinitialize_discards_closed_history_and_trigger_state(
    factory: CandleFactory, store_trades: bool
) -> None:
    candles = factory(8, store_trades)
    candles.initialize([trade(100000), trade(101000, price=102.0)])
    assert len(candles) > 0
    records = [trade(0, price=50.0), trade(1000, price=52.0, is_buy=False)]
    candles.initialize(records)
    fresh = factory(8, store_trades)
    fresh.initialize(records)
    assert list(candles) == list(fresh)
    assert candles.latest_candle == fresh.latest_candle


def test_invalid_history_preserves_state(factory: CandleFactory) -> None:
    candles = factory(8, True)
    candles.process_trade(trade(1000))
    before = candles.latest_candle.copy()
    with pytest.raises(ValueError, match="empty"):
        candles.initialize([])
    with pytest.raises(ValueError, match="Trade"):
        candles.initialize([trade(2000), "invalid"])  # ty: ignore[invalid-argument-type]
    assert candles.latest_candle == before
    candles.process_trade(trade(2000))
    assert candles.latest_candle.num_trades == 2


INVALID_TRADES = (
    pytest.param(trade(3000, size=-1.0), id="negative-size"),
    pytest.param(trade(3000, size=math.nan), id="nan-size"),
    pytest.param(trade(3000, size=math.inf), id="infinite-size"),
    pytest.param(trade(3000, size=-math.inf), id="negative-infinite-size"),
    pytest.param(trade(3000, price=math.nan), id="nan-price"),
    pytest.param(trade(3000, price=math.inf), id="infinite-price"),
    pytest.param(trade(3000, price=-math.inf), id="negative-infinite-price"),
    pytest.param(trade(3000, price=1e308, size=1e308), id="notional-overflow"),
    # Struct constructors intentionally permit injecting invalid annotated fields.
    pytest.param(trade(cast(int, math.nan)), id="nan-time"),
    pytest.param(trade(cast(int, math.inf)), id="infinite-time"),
    pytest.param(trade(cast(int, -math.inf)), id="negative-infinite-time"),
    pytest.param(trade(0, size=-1.0), id="invalid-stale-trade"),
)


@pytest.mark.parametrize("invalid", INVALID_TRADES)
def test_invalid_trade_does_not_change_state_or_advance_time(
    factory: CandleFactory, invalid: Trade
) -> None:
    candles = factory(8, True)
    candles.process_trade(trade(1000))
    snapshot = candles.latest_candle.copy()
    with pytest.raises(ValueError):
        candles.process_trade(invalid)
    assert candles.latest_candle == snapshot
    assert len(candles) == 0
    candles.process_trade(trade(2000, price=101.0))
    assert_candle(candles.latest_candle, (trade(1000), trade(2000, price=101.0)))


@pytest.mark.asyncio
async def test_waiting_consumers_receive_one_broadcast() -> None:
    candles = TickCandles(1)
    assert aiter(candles) is candles
    first = asyncio.create_task(anext(candles))
    peer = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    candles.process_trade(trade(1000))
    result = await first
    assert await peer is result
    following = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    assert not following.done()
    candles.process_trade(trade(2000))
    assert (await following).close_time_ms == 2000


@pytest.mark.asyncio
async def test_queued_completions_keep_order() -> None:
    candles = TickCandles(1)
    for timestamp in (1000, 2000, 3000):
        candles.process_trade(trade(timestamp))
    assert [(await anext(candles)).close_time_ms for _ in range(3)] == [
        1000,
        2000,
        3000,
    ]


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_lose_completion() -> None:
    candles = TickCandles(1)
    waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    candles.process_trade(trade(1000))
    assert (await anext(candles)).close_time_ms == 1000


@pytest.mark.asyncio
async def test_pending_overrun_is_reported_once_before_retained_delivery() -> None:
    candles = TickCandles(1, num_candles=2)
    for timestamp in (1000, 2000, 3000, 4000):
        candles.process_trade(trade(timestamp))
    with pytest.raises(RuntimeError, match="2 pending candles were dropped"):
        await anext(candles)
    assert (await anext(candles)).close_time_ms == 3000
    assert (await anext(candles)).close_time_ms == 4000
    assert [c.close_time_ms for c in candles] == [3000, 4000]


@pytest.mark.asyncio
async def test_reinitialize_cancels_waiters_and_clears_pending_delivery() -> None:
    candles = TickCandles(1, num_candles=1)
    waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    candles.initialize([trade(1000)])
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert (await anext(candles)).close_time_ms == 1000
    candles.process_trade(trade(2000))
    candles.process_trade(trade(3000))
    # Clear both the pending overrun notification and previous closed history.
    candles.initialize([trade(0)])
    assert (await anext(candles)).close_time_ms == 0
    assert len(candles) == 1
    assert candles[0].close_time_ms == 0


@pytest.mark.parametrize("factory", CLOSING_FACTORIES, ids=VARIANT_NAMES)
def test_timestamps_above_2_pow_53_precision_and_stale_rejection(
    factory: CandleFactory,
) -> None:
    candles = factory(8, True)
    base_ts = (1 << 53) + 1  # Odd integer above 2**53; loses 1 bit if cast to float64.
    candles.process_trade(trade(base_ts, price=100.0, size=1.0))
    # base_ts - 1 == 2**53 rounds to the same float64 as base_ts; must be rejected as stale!
    candles.process_trade(trade(base_ts - 1, price=999.0, size=50.0))
    assert len(candles) == 0
    assert candles.latest_candle.num_trades == 1
    assert type(candles.latest_candle.open_time_ms) is int
    assert candles.latest_candle.open_time_ms == base_ts

    # Trigger closure with exact odd integer timestamp above 2**53.
    next_ts = base_ts + 2000
    candles.process_trade(trade(next_ts, price=102.0, size=1.0, is_buy=False))
    # Stale timestamp one ms below next_ts must be rejected even though both round near 2**53.
    candles.process_trade(trade(next_ts - 1, price=500.0, size=10.0))

    assert len(candles) == 1
    closed = candles[0]
    assert type(closed.open_time_ms) is int
    assert type(closed.close_time_ms) is int
    assert closed.open_time_ms == base_ts
    assert msgspec.json.decode(msgspec.json.encode(closed), type=Candle) == closed
    if candles.latest_candle.num_trades > 0:
        assert type(candles.latest_candle.open_time_ms) is int
        assert type(candles.latest_candle.close_time_ms) is int
        assert candles.latest_candle.close_time_ms == next_ts
        assert (
            msgspec.json.decode(msgspec.json.encode(candles.latest_candle), type=Candle)
            == candles.latest_candle
        )
    else:
        assert closed.close_time_ms == next_ts


def test_timestamps_above_int64_precision_and_stale_rejection() -> None:
    candles = TickCandles(2)
    base_ts = (1 << 70) + 1
    candles.process_trade(trade(base_ts, price=10.0))
    candles.process_trade(trade(base_ts - 1, price=999.0))  # stale
    candles.process_trade(trade(base_ts + 1, price=12.0, is_buy=False))
    assert len(candles) == 1
    assert candles[0].open_time_ms == base_ts
    assert candles[0].close_time_ms == base_ts + 1
    assert type(candles[0].open_time_ms) is int
    assert type(candles[0].close_time_ms) is int
    assert (
        msgspec.json.decode(msgspec.json.encode(candles[0]), type=Candle) == candles[0]
    )


@pytest.mark.parametrize("factory", CLOSING_FACTORIES, ids=VARIANT_NAMES)
@pytest.mark.parametrize("invalid", INVALID_TRADES)
@pytest.mark.asyncio
async def test_initialize_invalid_trade_is_atomic_for_state_and_waiters(
    factory: CandleFactory, invalid: Trade
) -> None:
    candles = factory(8, True)
    candles.process_trade(trade(1000, price=100.0, size=1.0))
    candles.process_trade(trade(2000, price=102.0, size=1.0))
    candles.process_trade(trade(2500, price=102.5, size=0.5))
    # Drain pending closed candle so a waiter actually suspends.
    while True:
        try:
            task = asyncio.create_task(anext(candles))
            await asyncio.sleep(0)
            if not task.done():
                waiter = task
                break
            await task
        except Exception:
            raise

    history_before = [c.copy() for c in candles]
    latest_before = candles.latest_candle.copy()

    with pytest.raises(ValueError):
        candles.initialize([trade(5000, price=50.0), invalid])

    assert [c for c in candles] == history_before
    assert candles.latest_candle == latest_before
    assert not waiter.done()
    assert not waiter.cancelled()

    # Stale trade relative to pre-error stream time (2500) is still ignored.
    candles.process_trade(trade(2400, price=999.0, size=10.0))
    assert candles.latest_candle == latest_before

    # Closing a new candle still resolves the uncancelled waiter.
    candles.process_trade(trade(4000, price=105.0, size=2.0))
    delivered = await waiter
    assert delivered is candles[-1]


@pytest.mark.asyncio
async def test_cancelled_waiter_after_set_result_preserves_candle() -> None:
    candles = TickCandles(1, num_candles=4)
    waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)

    # Resolves waiter's future synchronously before waiter task resumes.
    candles.process_trade(trade(1000))
    # Cancel the task before it gets a chance to step and consume the result.
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    # Candle 1000 must be re-enqueued rather than silently lost.
    recovered = await anext(candles)
    assert recovered.close_time_ms == 1000


@pytest.mark.asyncio
async def test_cancelled_waiter_after_set_result_with_peer_does_not_duplicate() -> None:
    candles = TickCandles(1, num_candles=4)
    cancelled_waiter = asyncio.create_task(anext(candles))
    surviving_waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)

    candles.process_trade(trade(1000))
    cancelled_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_waiter
    assert (await surviving_waiter).close_time_ms == 1000

    # Because surviving_waiter already received 1000, no duplicate is pending.
    next_waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    assert not next_waiter.done()
    candles.process_trade(trade(2000))
    assert (await next_waiter).close_time_ms == 2000


@pytest.mark.asyncio
async def test_all_waiters_cancelled_after_set_result_requeues_once_in_fifo_order() -> (
    None
):
    candles = TickCandles(1, num_candles=4)
    w1 = asyncio.create_task(anext(candles))
    w2 = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)

    candles.process_trade(trade(1000))
    candles.process_trade(trade(2000))
    w1.cancel()
    w2.cancel()
    for waiter in (w1, w2):
        with pytest.raises(asyncio.CancelledError):
            await waiter

    # Re-enqueued 1000 must arrive once, ahead of 2000.
    assert (await anext(candles)).close_time_ms == 1000
    assert (await anext(candles)).close_time_ms == 2000
    next_waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)
    assert not next_waiter.done()
    next_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await next_waiter


@pytest.mark.asyncio
async def test_cancelled_waiter_after_set_result_respects_pending_overrun() -> None:
    candles = TickCandles(1, num_candles=1)
    waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)

    candles.process_trade(trade(1000))
    candles.process_trade(trade(2000))
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter

    with pytest.raises(RuntimeError, match="1 pending candles were dropped"):
        await anext(candles)
    assert (await anext(candles)).close_time_ms == 2000


@pytest.mark.asyncio
async def test_cancelled_waiter_after_set_result_does_not_leak_across_reinitialize() -> (
    None
):
    candles = TickCandles(1, num_candles=4)
    waiter = asyncio.create_task(anext(candles))
    await asyncio.sleep(0)

    candles.process_trade(trade(1000))
    waiter.cancel()
    candles.initialize([trade(5000)])
    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert (await anext(candles)).close_time_ms == 5000


def test_cumulative_vwap_overflow_safety() -> None:
    candles = TickCandles(2)
    candles.process_trade(trade(1000, price=1.0, size=1e308))
    candles.process_trade(trade(2000, price=1.0, size=1e308))
    assert len(candles) == 1
    assert math.isfinite(candles[0].vwap)
    assert candles[0].vwap == pytest.approx(1.0, rel=1e-12)

    # Weighted average across unequal prices when both volume and size overflow.
    candles.process_trade(trade(3000, price=1.0, size=1e308))
    candles.process_trade(trade(4000, price=0.5, size=1e308, is_buy=False))
    assert len(candles) == 2
    assert math.isfinite(candles[1].vwap)
    assert candles[1].vwap == pytest.approx(0.75, rel=1e-12)

    # Volume overflow with finite total size.
    candles.process_trade(trade(5000, price=1e200, size=1e108))
    candles.process_trade(trade(6000, price=1e200, size=1e108))
    assert len(candles) == 3
    assert math.isfinite(candles[2].vwap)
    assert candles[2].vwap == pytest.approx(1e200, rel=1e-12)

    # Scale resets cleanly on the next normal candle.
    candles.process_trade(trade(7000, price=10.0, size=1.0))
    candles.process_trade(trade(8000, price=20.0, size=3.0))
    assert candles[3].vwap == pytest.approx(17.5, rel=1e-12)

    # Signed notional cancellation after rescaling.
    signed = TickCandles(3)
    signed.process_trade(trade(1, price=1e308, size=1.0))
    signed.process_trade(trade(2, price=1e308, size=1.0))
    signed.process_trade(trade(3, price=-1e308, size=1.0, is_buy=False))
    assert math.isfinite(signed[0].vwap)
    assert signed[0].vwap == pytest.approx(1e308 / 3.0, rel=1e-12)
