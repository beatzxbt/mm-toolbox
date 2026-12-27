"""Examples stop before applying data whose continuity is no longer known."""

import asyncio
import json
from types import SimpleNamespace

import msgspec
import pytest

from examples import (
    binance_stream,
    candle_types_demo,
    moving_averages_demo,
    shm_mpsc_pipeline,
)
from examples._stream_guard import (
    FeedIntegrityError,
    consume_batch,
    forward_message,
    run_feeds,
)
from mm_toolbox.ringbuffer.shm import (
    ShmMpscConsumer,
    ShmMpscProducer,
    ShmSpscConsumer,
    ShmSpscProducer,
)


class FakeFeed:
    def __init__(self):
        self.dropped = 0
        self.connected = 1
        self.queue = asyncio.Queue()
        self.waiting = asyncio.Event()
        self.cancelled = asyncio.Event()

    def get_dropped_messages(self):
        return self.dropped

    def get_connection_count(self):
        return self.connected

    def __aiter__(self):
        return self

    def send_data(self, msg: bytes, only_fastest: bool = True) -> None:
        request = json.loads(msg)
        self.queue.put_nowait(
            json.dumps({"result": None, "id": request["id"]}).encode()
        )

    async def __anext__(self):
        self.waiting.set()
        try:
            return await self.queue.get()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


@pytest.mark.asyncio
async def test_first_startup_overwrite_prevents_any_market_update():
    feed = FakeFeed()
    feed.dropped = 1
    feed.queue.put_nowait(b"latest")
    received: list[bytes] = []
    with pytest.raises(FeedIntegrityError, match="overwrote 1"):
        await run_feeds([(feed, "trades", received.append)])
    assert received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["overwrite", "disconnect", "decode"])
async def test_running_feed_failure_cancels_sibling_readers(failure):
    first, second = FakeFeed(), FakeFeed()
    received: list[bytes] = []

    def process(message: bytes) -> None:
        if failure == "decode":
            raise ValueError("injected decode failure")
        received.append(message)

    task = asyncio.create_task(
        run_feeds([(first, "first", process), (second, "second", received.append)])
    )
    await asyncio.wait_for(
        asyncio.gather(first.waiting.wait(), second.waiting.wait()), 1
    )
    if failure == "overwrite":
        first.dropped = 1
        first.queue.put_nowait(b"incomplete")
    elif failure == "disconnect":
        first.connected = 0
    else:
        first.queue.put_nowait(b"invalid")
    with pytest.raises((FeedIntegrityError, ValueError)):
        await asyncio.wait_for(task, 1)
    assert second.cancelled.is_set()
    assert received == []


@pytest.mark.parametrize(
    "producer_type,consumer_type",
    [(ShmSpscProducer, ShmSpscConsumer), (ShmMpscProducer, ShmMpscConsumer)],
)
def test_shm_overwrite_is_accepted_by_transport_and_rejected_by_example(
    tmp_path, producer_type, consumer_type
):
    options = {"num_rings": 2} if producer_type is ShmMpscProducer else {}
    producer = producer_type(str(tmp_path / "market.shm"), 256, **options)
    consumer = consumer_type(str(tmp_path / "market.shm"))
    try:
        with pytest.raises(FeedIntegrityError, match="SHM transport overwrote"):
            for _ in range(100):
                forward_message(producer, b"x" * 32, "market")
        assert producer.dropped_count > 0
        assert producer.failed_inserts == 0
        with pytest.raises(FeedIntegrityError):
            consume_batch(consumer, "market")
    finally:
        consumer.close()
        producer.close()


def test_overwrite_during_native_read_rejects_batch():
    class Consumer:
        dropped_count = 0

        def consume_all(self):
            self.dropped_count = 1
            return [b"incomplete"]

    with pytest.raises(FeedIntegrityError, match="overwrote 1"):
        consume_batch(Consumer(), "market")


def test_rejected_insert_is_not_treated_as_delivered():
    producer = SimpleNamespace(dropped_count=0, insert=lambda payload: False)
    with pytest.raises(FeedIntegrityError, match="rejected"):
        forward_message(producer, b"update", "market")


@pytest.mark.parametrize(
    "owner,method",
    [
        (binance_stream.BinanceStreamProcessor, "_process_bbo_message"),
        (binance_stream.BinanceStreamProcessor, "_process_trade_message"),
        (binance_stream.BinanceStreamProcessor, "_process_depth_message"),
        (shm_mpsc_pipeline.WorkerProcess, "_process_trade_message"),
        (shm_mpsc_pipeline.WorkerProcess, "_process_bbo_message"),
    ],
)
def test_worker_decode_errors_escape_to_process_owner(owner, method):
    processor = owner.__new__(owner)
    with pytest.raises(msgspec.DecodeError):
        getattr(processor, method)(b"invalid json")


@pytest.mark.asyncio
@pytest.mark.parametrize("demo", ["candles", "moving_averages"])
async def test_standalone_demos_reject_startup_loss_before_update(monkeypatch, demo):
    class Pool(FakeFeed):
        def __init__(self):
            super().__init__()
            self.connected = 2
            self.dropped = 1
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.closed = True

    pool = Pool()

    async def open_pool(**kwargs):
        return pool

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: None)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda *args: None)
    if demo == "candles":
        monkeypatch.setattr(candle_types_demo, "WsPool", SimpleNamespace(new=open_pool))
        with pytest.raises(FeedIntegrityError, match="overwrote 1"):
            await asyncio.wait_for(candle_types_demo._run(), 1)
    else:
        monkeypatch.setattr(
            moving_averages_demo, "WsPool", SimpleNamespace(new=open_pool)
        )
        with pytest.raises(FeedIntegrityError, match="overwrote 1"):
            await asyncio.wait_for(moving_averages_demo.main(), 1)
    assert pool.closed


@pytest.mark.parametrize(
    ("bid", "ask"),
    [("0", "100.0"), ("-1.0", "100.0"), ("NaN", "100.0"), ("100.0", "Infinity")],
)
def test_moving_averages_filters_nonfinite_and_nonpositive_bbo(bid, ask):
    suite = moving_averages_demo.MovingAverageSuite(window=2)
    payload = json.dumps({"b": bid, "a": ask}).encode()
    moving_averages_demo._process_bbo_message(payload, suite)
    assert suite._buffer == []
    assert suite.best_bid == 0.0
    assert suite.best_ask == 0.0


def test_binance_stream_logs_first_completed_candle_without_off_by_one():
    from mm_toolbox.candles import TimeCandles

    logged: list[bytes] = []
    processor = binance_stream.BinanceDataProcessor.__new__(
        binance_stream.BinanceDataProcessor
    )
    processor.time_candles = TimeCandles(secs_per_bucket=1.0, num_candles=10)
    processor.logger = SimpleNamespace(info=logged.append)
    processor._last_candle_timestamp = -1.0
    processor._trade_count = 0

    processor._handle_trade(
        binance_stream.TradeUpdate(
            event_time=1000,
            symbol="BTCUSDT",
            price=100.0,
            quantity=1.5,
            trade_time=1000,
            is_buyer_maker=False,
        )
    )
    assert logged == []

    # Crossing into the next 1s bucket closes candle #1 and should log it immediately.
    processor._handle_trade(
        binance_stream.TradeUpdate(
            event_time=2000,
            symbol="BTCUSDT",
            price=105.0,
            quantity=2.0,
            trade_time=2000,
            is_buyer_maker=True,
        )
    )
    assert len(logged) == 1
    assert b"1s Candle: O=100.00 H=100.00 L=100.00 C=100.00" in logged[0]

    # Crossing into bucket #3 closes candle #2 and should log candle #2 (not #1).
    processor._handle_trade(
        binance_stream.TradeUpdate(
            event_time=3000,
            symbol="BTCUSDT",
            price=110.0,
            quantity=1.0,
            trade_time=3000,
            is_buyer_maker=False,
        )
    )
    assert len(logged) == 2
    assert b"1s Candle: O=105.00 H=105.00 L=105.00 C=105.00" in logged[1]


@pytest.mark.asyncio
async def test_candle_delivery_failure_stops_demo_without_success_summary(monkeypatch):
    class Pool(FakeFeed):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            self.closed = True

    class Aggregator:
        def __init__(self):
            self._consumer_tasks = []
            self.summarized = False

        def start_consumers(self):
            async def fail():
                raise RuntimeError("injected candle delivery failure")

            self._consumer_tasks.append(asyncio.create_task(fail()))

        async def stop_consumers(self):
            await asyncio.gather(*self._consumer_tasks, return_exceptions=True)

        def print_summary(self):
            self.summarized = True

    pool, aggregator = Pool(), Aggregator()
    pool.connected = 2

    async def open_pool(**kwargs):
        return pool

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: None)
    monkeypatch.setattr(loop, "remove_signal_handler", lambda *args: None)
    monkeypatch.setattr(candle_types_demo, "WsPool", SimpleNamespace(new=open_pool))
    monkeypatch.setattr(candle_types_demo, "CandleAggregator", lambda: aggregator)
    with pytest.raises(RuntimeError, match="candle delivery failure"):
        await asyncio.wait_for(candle_types_demo._run(), 1)
    assert pool.closed
    assert not aggregator.summarized


def test_mpsc_snapshot_failure_never_publishes_ready(monkeypatch):
    closed, ready = [], []

    class Master:
        def __init__(self, *args):
            pass

        def _load_snapshots(self):
            raise ValueError("injected REST failure")

        def shutdown(self):
            closed.append(True)

    monkeypatch.setattr(shm_mpsc_pipeline, "MasterProcess", Master)
    monkeypatch.setattr(
        shm_mpsc_pipeline.StartupEvent, "set", lambda self: ready.append(True)
    )
    with pytest.raises(ValueError, match="REST failure"):
        shm_mpsc_pipeline.master_entry([], {}, "logger", "data", "ready")
    assert ready == []
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("startup_loss", [False, True])
async def test_binance_full_startup_checks_loss_before_forwarding_ready_or_market_data(
    monkeypatch, startup_loss
):
    opened, closed, sent = [], [], []

    class Stream(FakeFeed):
        def __init__(self, config):
            super().__init__()
            self.name = config.wss_url
            assert not config.auto_reconnect

        async def __aenter__(self):
            opened.append(self)
            if startup_loss and len(opened) == 1:
                self.dropped = 1
            return self

        async def __aexit__(self, *args):
            closed.append(self)

    async def stop_after_startup(feeds, *, on_ready, **kwargs):
        assert len(opened) == 3
        if startup_loss:
            from examples._stream_guard import assert_feed_connected

            with pytest.raises(FeedIntegrityError):
                assert_feed_connected(opened[0], "depth")
            raise FeedIntegrityError("injected startup loss")
        on_ready()
        assert [msgspec.json.decode(message)["msg_type"] for message in sent] == [
            "streams_ready"
        ]
        raise ValueError("injected stop after full startup")

    processor = binance_stream.BinanceStreamProcessor.__new__(
        binance_stream.BinanceStreamProcessor
    )
    processor.symbol = "BTCUSDT"
    processor._logger = SimpleNamespace(info=lambda message: None)
    processor.data_producer = SimpleNamespace(
        dropped_count=0, insert=lambda payload: sent.append(payload) or True
    )
    processor.encoder = msgspec.json.Encoder()
    monkeypatch.setattr(binance_stream, "WsSingle", Stream)
    monkeypatch.setattr(binance_stream, "run_feeds", stop_after_startup)
    with pytest.raises((FeedIntegrityError, ValueError)):
        await processor._run_streams()
    assert len(opened) == len(closed) == 3
    assert len(sent) == (0 if startup_loss else 1)


@pytest.mark.parametrize("exitcode", [0, 1])
def test_parent_rejects_early_child_exit_and_joins_every_child(
    monkeypatch, tmp_path, exitcode
):
    children = []

    class Process:
        pid = None

        def __init__(self, target, **kwargs):
            self.name = target.__name__
            self.exitcode = None
            self.joined = False
            self.alive = False
            children.append(self)

        def start(self):
            if (
                len(
                    [
                        child
                        for child in children
                        if child.alive or child.exitcode is not None
                    ]
                )
                == 0
            ):
                self.exitcode = exitcode
            else:
                self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            self.joined = True
            self.alive = False
            if self.exitcode is None:
                self.exitcode = 0

        def terminate(self):
            self.alive = False
            self.exitcode = -15

    monkeypatch.setattr(binance_stream.multiprocessing, "Process", Process)
    with pytest.raises(RuntimeError, match="child process"):
        binance_stream._run_processes(None, str(tmp_path))
    assert len(children) == 2
    assert all(child.joined and not child.is_alive() for child in children)
