"""Price-triggered candle aggregator.

Creates a new candle when the price moves by a specified amount
from the opening price of the current candle.
"""

from mm_toolbox.candles.base cimport BaseCandles
from libc.math cimport fabs, fmax, fmin, isfinite

cdef class PriceCandles(BaseCandles):
    """Candle aggregator triggered by price movement.

    A new candle is created when the price moves by ``price_bucket``
    from the opening price of the current candle.

    Attributes:
        price_bucket (double): Price movement threshold.
    """
    def __init__(self, double price_bucket, int num_candles=1000, bint store_trades=True):
        """Initialize the price-based candle aggregator.

        Args:
            price_bucket (double): Price movement threshold (must be > 0).
            num_candles (int): Ring buffer capacity for closed candles.
            store_trades (bool): Whether to retain per-trade records.

        Raises:
            ValueError: If price_bucket is not positive.
        """
        if not isfinite(price_bucket) or price_bucket <= 0.0:
            raise ValueError(f"Invalid price_bucket; expected >0 but got {price_bucket}")
        BaseCandles.__init__(self, num_candles, store_trades)
        self.price_bucket = price_bucket
        self._open_price = 0.0

    cdef void _reset_trigger_state(self):
        """Reset cached opening price on history replay."""
        self._open_price = 0.0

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
            double diff
            bint triggered

        if not self.accept_trade(raw_time_ms, price, size):
            return

        if self.latest_candle.num_trades == 0:
            self.latest_candle.open_time_ms = raw_time_ms
            self.latest_candle.open_price = price
            self.latest_candle.high_price = price
            self.latest_candle.low_price = price
            self._open_price = price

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

        diff = fabs(price - self._open_price)
        if isfinite(diff):
            triggered = diff > self.price_bucket
        else:
            triggered = fabs(price * 0.5 - self._open_price * 0.5) > self.price_bucket * 0.5
        if triggered:
            self.insert_and_reset_candle()
