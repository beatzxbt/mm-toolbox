from mm_toolbox.candles.base cimport BaseCandles

cdef class PriceCandles(BaseCandles):
    cdef:
        double price_bucket
        double _open_price
    # def __init__(
    #     self,
    #     double price_bucket,
    #     int num_candles=1000,
    #     bint store_trades=True
    # )

    cdef void _reset_trigger_state(self)
    cpdef void process_trade(self, object trade)
