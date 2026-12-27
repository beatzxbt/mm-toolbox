from __future__ import annotations

from mm_toolbox.candles.base import BaseCandles, Trade

__all__ = ["PriceCandles"]

class PriceCandles(BaseCandles):
    """Candle aggregator with price-move triggers."""

    def __init__(
        self,
        price_bucket: float,
        num_candles: int = 1000,
        store_trades: bool = True,
    ) -> None: ...
    def process_trade(self, trade: Trade) -> None: ...
