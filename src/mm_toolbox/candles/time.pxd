from mm_toolbox.candles.base cimport BaseCandles

cdef class TimeCandles(BaseCandles):
    cdef:
        double millis_per_bucket
        double next_candle_close_time
    # def __init__(
    #     self,
    #     double secs_per_bucket,
    #     int num_candles=1000,
    #     bint store_trades=True
    # )

    cdef inline double _compute_next_close(self, double current_next_close, double time_ms_d, bint* should_close)
    cdef void _validate_trades_for_initialize(self, list trades)
    cdef void _reset_trigger_state(self)
    cpdef void process_trade(self, object trade)
