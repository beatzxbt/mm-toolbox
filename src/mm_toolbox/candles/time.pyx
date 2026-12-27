"""Time-interval candle aggregator.

Creates a new candle at fixed time intervals (e.g. every N seconds).
"""

from libc.math cimport floor, fmax, fmin, isfinite, INFINITY
from libc.stdint cimport int64_t as i64
from mm_toolbox.candles.base cimport BaseCandles

cdef class TimeCandles(BaseCandles):
    """Candle aggregator triggered by fixed time intervals.

    A new candle is created each time the interval ``secs_per_bucket``
    elapses.

    Attributes:
        millis_per_bucket (double): Interval length in milliseconds.
        next_candle_close_time (double): Timestamp when the current candle
            should close.
    """

    def __init__(self, double secs_per_bucket, int num_candles=1000, bint store_trades=True):
        """Initialize the time-based candle aggregator.

        Args:
            secs_per_bucket (double): Candle duration in seconds.
            num_candles (int): Ring buffer capacity for closed candles.
            store_trades (bool): Whether to retain per-trade records.
        """
        if not isfinite(secs_per_bucket) or secs_per_bucket <= 0.0 or not isfinite(secs_per_bucket * 1000.0) or secs_per_bucket * 1000.0 == 0.0:
            raise ValueError("secs_per_bucket must be finite and positive")
        BaseCandles.__init__(self, num_candles, store_trades)
        self.millis_per_bucket = secs_per_bucket * 1000.0
        # Zero is a valid boundary when replaying trades before the epoch.
        self.next_candle_close_time = -INFINITY

    cdef inline double _compute_next_close(self, double current_next_close, double time_ms_d, bint* should_close):
        """Compute candidate next candle close time without mutating state."""
        cdef:
            double next_close = current_next_close
            double min_next = time_ms_d + self.millis_per_bucket
            double steps

        if not isfinite(min_next) or min_next <= time_ms_d:
            raise ValueError("Candle interval is below timestamp precision")

        should_close[0] = False
        if next_close == -INFINITY:
            next_close = min_next
        elif next_close <= time_ms_d:
            should_close[0] = True
            steps = floor((time_ms_d - next_close) / self.millis_per_bucket) + 1.0
            next_close = next_close + steps * self.millis_per_bucket
            if next_close <= time_ms_d:
                next_close = next_close + self.millis_per_bucket

        if not isfinite(next_close) or next_close <= time_ms_d:
            raise ValueError("Candle interval is below timestamp precision")
        return next_close

    cdef void _validate_trades_for_initialize(self, list trades):
        """Validate time-bucket progression across all non-stale trades before reset."""
        cdef:
            object t
            object raw_time_ms
            object last_time = None
            bint has_last = False
            double time_ms_d
            double next_close = -INFINITY
            bint should_close = False

        for t in trades:
            raw_time_ms = t.time_ms
            if has_last and raw_time_ms < last_time:
                continue
            try:
                time_ms_d = <double>raw_time_ms
            except OverflowError as exc:
                raise ValueError("Trade timestamp must be finite") from exc
            if not isfinite(time_ms_d):
                raise ValueError("Trade timestamp must be finite")
            next_close = self._compute_next_close(next_close, time_ms_d, &should_close)
            has_last = True
            last_time = raw_time_ms

    cdef void _reset_trigger_state(self):
        """Anchor replay boundaries to its first trade instead of construction time."""
        self.next_candle_close_time = -INFINITY

    cpdef void process_trade(self, object trade):
        """Process a single trade tick.

        Args:
            trade (Trade): The trade to ingest.
        """
        cdef:
            object raw_time_ms = trade.time_ms
            bint is_buy = trade.is_buy
            double price = trade.price
            double size = trade.size
            double volume = price * size
            bint is_i64 = False
            i64 ts_i64 = 0
            double time_ms_d
            double next_close
            bint should_close = False

        if not self._check_trade_fresh(raw_time_ms, price, size, &is_i64, &ts_i64):
            return

        if is_i64:
            time_ms_d = <double>ts_i64
        else:
            try:
                time_ms_d = <double>raw_time_ms
            except OverflowError as exc:
                raise ValueError("Trade timestamp must be finite") from exc
            if not isfinite(time_ms_d):
                raise ValueError("Trade timestamp must be finite")

        next_close = self._compute_next_close(self.next_candle_close_time, time_ms_d, &should_close)

        self._commit_trade_time(raw_time_ms, is_i64, ts_i64)
        if should_close and self.latest_candle.num_trades > 0:
            self.insert_and_reset_candle()
        self.next_candle_close_time = next_close

        if self.latest_candle.num_trades == 0:
            self.latest_candle.open_time_ms = raw_time_ms
            self.latest_candle.open_price = price
            self.latest_candle.high_price = price
            self.latest_candle.low_price = price

        self.latest_candle.high_price = fmax(self.latest_candle.high_price, price)
        self.latest_candle.low_price = fmin(self.latest_candle.low_price, price)
        self.latest_candle.close_price = price

        if is_buy:
            self.latest_candle.buy_size += size
            self.latest_candle.buy_volume += volume
        else:
            self.latest_candle.sell_size += size
            self.latest_candle.sell_volume += volume

        self.latest_candle.vwap = self.calculate_vwap(price, size)
        if self._store_trades:
            self.latest_candle.trades.append(trade)
        self.latest_candle.num_trades += 1
        self.latest_candle.close_time_ms = raw_time_ms
