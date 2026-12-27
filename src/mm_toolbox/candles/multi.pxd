from libc.stdint cimport int64_t as i64
from mm_toolbox.candles.base cimport BaseCandles

cdef class MultiCandles(BaseCandles):
    cdef:
        double max_duration_millis
        int    max_ticks
        double max_size
        bint   _open_time_is_i64
        i64    _open_time_i64
    # def __init__(
    #     self,
    #     double max_duration_secs,
    #     int max_ticks,
    #     double max_size,
    #     int num_candles=1000,
    #     bint store_trades=True
    # )

    cdef void _validate_trades_for_initialize(self, list trades)
    cdef void _reset_trigger_state(self)
    cpdef void process_trade(self, object trade)
