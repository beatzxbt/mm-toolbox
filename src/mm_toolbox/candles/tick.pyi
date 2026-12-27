from __future__ import annotations

from mm_toolbox.candles.base import BaseCandles, Trade

__all__ = ["TickCandles"]

class TickCandles(BaseCandles):
    """Candle aggregator with fixed-trade-count buckets."""

    def __init__(
        self,
        ticks_per_bucket: int,
        num_candles: int = 1000,
        store_trades: bool = True,
    ) -> None: ...
    def process_trade(self, trade: Trade) -> None: ...
