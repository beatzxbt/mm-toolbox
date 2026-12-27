"""Multi-trigger candle aggregator.

Creates a new candle when any of these conditions are met:
- maximum duration is reached,
- maximum number of ticks (trades) is reached,
- maximum volume is reached.
"""

from libc.math cimport fmax, fmin, isfinite, nextafter
from libc.stdint cimport int64_t as i64, uint64_t as u64
from mm_toolbox.candles.base import Trade
from mm_toolbox.candles.base cimport BaseCandles

cdef class MultiCandles(BaseCandles):
    """Candle aggregator triggered by duration, tick count, or volume.

    A new candle is created when any of these conditions are met:
    - Maximum duration is reached
    - Maximum number of ticks (trades) is reached
    - Maximum volume is reached

    Attributes:
        max_duration_millis (double): Max candle duration in milliseconds.
        max_ticks (int): Max number of trades per candle.
        max_size (double): Max total trade size per candle.
    """
    def __init__(self, double max_duration_secs, int max_ticks, double max_size, int num_candles=1000, bint store_trades=True):
        """Initialize the multi-trigger candle aggregator.

        Args:
            max_duration_secs (double): Maximum candle duration in seconds.
            max_ticks (int): Maximum number of trades per candle.
            max_size (double): Maximum total trade size per candle.
            num_candles (int): Ring buffer capacity for closed candles.
            store_trades (bool): Whether to retain per-trade records.

        Raises:
            ValueError: If any limit is not positive.
        """
        if not isfinite(max_duration_secs) or not isfinite(max_duration_secs * 1000.0) or max_duration_secs <= 0.0 or max_duration_secs * 1000.0 == 0.0:
            raise ValueError(
                f"Invalid max_duration_secs; expected >0 but got {max_duration_secs}"
            )
        if max_ticks <= 0:
            raise ValueError(f"Invalid max_ticks; expected >0 but got {max_ticks}")
        if not isfinite(max_size) or max_size <= 0.0:
            raise ValueError(f"Invalid max_size; expected >0 but got {max_size}")

        BaseCandles.__init__(self, num_candles, store_trades)
        self.max_duration_millis = max_duration_secs * 1000.0
        self.max_ticks = max_ticks
        self.max_size = max_size
        self._open_time_is_i64 = False
        self._open_time_i64 = 0

    cdef void _reset_trigger_state(self):
        """Reset cached integer open timestamp on history replay."""
        self._open_time_is_i64 = False
        self._open_time_i64 = 0

    cdef void _validate_trades_for_initialize(self, list trades):
        """Ensure every non-stale trade can make floating-point progress before reset."""
        cdef:
            object t
            object raw_time_ms
            object last_time = None
            bint has_last = False
            double size
            double threshold = self.max_size

        for t in trades:
            raw_time_ms = t.time_ms
            if has_last and raw_time_ms < last_time:
                continue
            size = t.size
            if size > threshold and size - threshold >= size:
                raise ValueError("Bucket threshold is too small relative to trade size")
            has_last = True
            last_time = raw_time_ms

    cpdef void process_trade(self, object trade):
        """Process a single trade tick, splitting across candles if needed.

        Args:
            trade (Trade): The trade to ingest.
        """
        cdef:
            object raw_time_ms = trade.time_ms
            bint is_buy = trade.is_buy
            double price = trade.price
            double trade_size = trade.size
            double threshold = self.max_size
            double rem_hi = trade_size
            double rem_lo = 0.0
            double remaining_size = trade_size
            double total_size
            double available_size
            double chunk_size
            double volume
            double s, bb, err, t_val
            bint is_i64 = False
            i64 ts_i64 = 0
            bint duration_exceeded

        if not self._check_trade_fresh(raw_time_ms, price, trade_size, &is_i64, &ts_i64):
            return

        if remaining_size > threshold and remaining_size - threshold >= remaining_size:
            raise ValueError("Bucket threshold is too small relative to trade size")

        self._commit_trade_time(raw_time_ms, is_i64, ts_i64)

        while remaining_size > 0.0:
            # Initialize a new candle if this is the first trade
            if self.latest_candle.num_trades == 0:
                self.latest_candle.open_time_ms = raw_time_ms
                self._open_time_is_i64 = is_i64
                self._open_time_i64 = ts_i64
                self.latest_candle.open_price = price
                self.latest_candle.high_price = price
                self.latest_candle.low_price = price

            # Check if max duration has been exceeded using exact elapsed time
            if self.latest_candle.num_trades > 0:
                if is_i64 and self._open_time_is_i64:
                    duration_exceeded = <double>(<u64>ts_i64 - <u64>self._open_time_i64) >= self.max_duration_millis
                else:
                    duration_exceeded = raw_time_ms - self.latest_candle.open_time_ms >= self.max_duration_millis
                if duration_exceeded:
                    self.insert_and_reset_candle()
                    continue

            # Check if max ticks has already been reached
            if self.latest_candle.num_trades >= self.max_ticks:
                self.insert_and_reset_candle()
                continue

            total_size = self.latest_candle.buy_size + self.latest_candle.sell_size
            available_size = threshold - total_size
            if available_size <= 0.0:
                self.insert_and_reset_candle()
                continue

            chunk_size = remaining_size if remaining_size <= available_size else available_size
            if chunk_size < remaining_size and remaining_size - chunk_size >= remaining_size:
                if self.latest_candle.num_trades > 0:
                    self.insert_and_reset_candle()
                    continue
                raise ValueError("Bucket threshold is too small relative to trade size")
            volume = price * chunk_size

            # Update HLC statistics
            self.latest_candle.high_price = fmax(self.latest_candle.high_price, price)
            self.latest_candle.low_price = fmin(self.latest_candle.low_price, price)
            self.latest_candle.close_price = price

            if is_buy:
                self.latest_candle.buy_size += chunk_size
                self.latest_candle.buy_volume += volume
            else:
                self.latest_candle.sell_size += chunk_size
                self.latest_candle.sell_volume += volume

            self.latest_candle.vwap = self.calculate_vwap(price, chunk_size)
            if self._store_trades:
                if chunk_size == trade_size:
                    self.latest_candle.trades.append(trade)
                else:
                    self.latest_candle.trades.append(
                        Trade(
                            time_ms=raw_time_ms,
                            is_buy=is_buy,
                            price=price,
                            size=chunk_size,
                        )
                    )
            self.latest_candle.num_trades += 1
            self.latest_candle.close_time_ms = raw_time_ms

            if chunk_size == remaining_size:
                rem_hi = 0.0
                rem_lo = 0.0
                remaining_size = 0.0
            else:
                # Compensated TwoDiff subtraction preserves exact volume conservation across splits.
                s = rem_hi - chunk_size
                bb = s - rem_hi
                err = (rem_hi - (s - bb)) - (chunk_size + bb)
                t_val = err + rem_lo
                rem_hi = s + t_val
                rem_lo = t_val - (rem_hi - s)
                remaining_size = rem_hi + rem_lo
                if remaining_size < 0.0:
                    remaining_size = 0.0

            if self.latest_candle.num_trades >= self.max_ticks:
                self.insert_and_reset_candle()
                continue

            if self.latest_candle.buy_size + self.latest_candle.sell_size >= nextafter(threshold, 0.0):
                self.insert_and_reset_candle()
