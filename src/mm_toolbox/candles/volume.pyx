"""Volume-triggered candle aggregator.

Creates a new candle once the accumulated trade size reaches a
fixed volume threshold.
"""

from libc.math cimport fmax, fmin, isfinite, nextafter
from libc.stdint cimport int64_t as i64
from mm_toolbox.candles.base import Trade
from mm_toolbox.candles.base cimport BaseCandles

cdef class VolumeCandles(BaseCandles):
    """Candle aggregator triggered by a fixed volume threshold.

    A new candle is created once the accumulated trade size reaches
    ``volume_per_bucket``.

    Attributes:
        volume_per_bucket (double): Total size required to close a candle.
    """
    def __init__(self, double volume_per_bucket, int num_candles=1000, bint store_trades=True):
        """Initialize the volume-based candle aggregator.

        Args:
            volume_per_bucket (double): Total trade size per candle (must be > 0).
            num_candles (int): Ring buffer capacity for closed candles.
            store_trades (bool): Whether to retain per-trade records.

        Raises:
            ValueError: If volume_per_bucket is not positive.
        """
        if not isfinite(volume_per_bucket) or volume_per_bucket <= 0.0:
            raise ValueError(
                f"Invalid volume_per_bucket; expected >0 but got {volume_per_bucket}"
            )
        BaseCandles.__init__(self, num_candles, store_trades)
        self.volume_per_bucket = volume_per_bucket

    cdef void _validate_trades_for_initialize(self, list trades):
        """Ensure every non-stale trade can make floating-point progress before reset."""
        cdef:
            object t
            object raw_time_ms
            object last_time = None
            bint has_last = False
            double size
            double threshold = self.volume_per_bucket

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
            double threshold = self.volume_per_bucket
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

        if not self._check_trade_fresh(raw_time_ms, price, trade_size, &is_i64, &ts_i64):
            return

        if remaining_size > threshold and remaining_size - threshold >= remaining_size:
            raise ValueError("Bucket threshold is too small relative to trade size")

        self._commit_trade_time(raw_time_ms, is_i64, ts_i64)

        while remaining_size > 0.0:
            # Initialize a new candle if this is the first trade
            if self.latest_candle.num_trades == 0:
                self.latest_candle.open_time_ms = raw_time_ms
                self.latest_candle.open_price = price
                self.latest_candle.high_price = price
                self.latest_candle.low_price = price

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

            # Update candle statistics
            self.latest_candle.high_price = fmax(self.latest_candle.high_price, price)
            self.latest_candle.low_price = fmin(self.latest_candle.low_price, price)
            self.latest_candle.close_price = price

            # Update volume based on trade direction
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

            if self.latest_candle.buy_size + self.latest_candle.sell_size >= nextafter(threshold, 0.0):
                self.insert_and_reset_candle()
