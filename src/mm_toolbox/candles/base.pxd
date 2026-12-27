from libc.stdint cimport int64_t as i64, uint64_t as u64
from mm_toolbox.ringbuffer.generic cimport GenericRingBuffer

cdef class BaseCandles:
    cdef:
        public object latest_candle
        GenericRingBuffer _ringbuffer
        int _num_candles
        object candle_push_event
        bint _store_trades
        object _pending_candles
        u64 _pending_dropped
        u64 _generation
        bint _has_last_trade
        bint _last_time_is_i64
        i64 _last_trade_time_i64
        object _last_trade_time_ms

        double __cum_volume
        double __total_size
        double __vwap_scale

    cdef inline double  calculate_vwap(self, double price, double size) noexcept nogil
    cdef inline bint    _validate_trade_fields(self, object time_ms, double price, double size, bint* out_is_i64, i64* out_i64) except -1
    cdef inline bint    _check_trade_fresh(self, object time_ms, double price, double size, bint* out_is_i64, i64* out_i64) except -1
    cdef inline void    _commit_trade_time(self, object time_ms, bint is_i64, i64 ts_i64) noexcept
    cdef inline bint    accept_trade(self, object time_ms, double price, double size) except -1
    cdef void           _validate_trades_for_initialize(self, list trades)
    cdef void           _reset_trigger_state(self)
    cdef inline void    insert_and_reset_candle(self)
    cpdef void          initialize(self, list[object] trades)
    cpdef void          process_trade(self, object trade)

    # def               __len__(self) -> int
    # def               __getitem__(self, index: SupportsIndex) -> Candle
    # def               __iter__(self) -> Iterator[Candle]
    # def               __aiter__(self) -> Self
    # async def         __anext__(self) -> Candle
