"""Base candle aggregation types and shared logic.

Provides:
- Trade: immutable trade record (msgspec Struct).
- Candle: mutable candle state with OHLC, volume, VWAP, and per-trade storage.
- BaseCandles: abstract cdef base class for all candle aggregators, including
  ringbuffer management, VWAP tracking, stale-trade filtering, and async
  iteration support.
"""

import asyncio
from collections import deque
from typing import Iterator, Self, SupportsIndex
from msgspec import Struct

from cpython.long cimport PyLong_AsLongLongAndOverflow, PyLong_CheckExact
from libc.float cimport DBL_MAX
from libc.math cimport copysign, isfinite
from libc.stdint cimport int64_t as i64, uint64_t as u64

from mm_toolbox.ringbuffer.generic cimport GenericRingBuffer

class Trade(Struct, frozen=True):
    """Immutable trade record.

    Attributes:
        time_ms (int): Timestamp in milliseconds.
        is_buy (bool): True if the trade is a buy, False for a sell.
        price (float): Trade price.
        size (float): Trade size (quantity).
    """
    time_ms: int
    is_buy: bool
    price: float
    size: float

    @property
    def value(self) -> float:
        """The monetary value of the trade (price * size)."""
        return self.price * self.size

class Candle(Struct):
    """Mutable candle state capturing OHLC, volume, and trade details.

    Attributes:
        open_time_ms (int): Candle open timestamp in milliseconds.
        close_time_ms (int): Candle close timestamp in milliseconds.
        open_price (float): Opening price.
        high_price (float): Highest price seen.
        low_price (float): Lowest price seen.
        close_price (float): Closing price.
        buy_size (float): Total size of buy trades.
        buy_volume (float): Total volume of buy trades.
        sell_size (float): Total size of sell trades.
        sell_volume (float): Total volume of sell trades.
        vwap (float): Volume-weighted average price.
        num_trades (int): Number of trades in the candle.
        trades (list[Trade]): Per-trade records (if storage enabled).
    """
    open_time_ms: int
    close_time_ms: int
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    buy_size: float
    buy_volume: float
    sell_size: float
    sell_volume: float
    vwap: float
    num_trades: int
    trades: list[Trade]

    def reset(self) -> None:
        """Reset the candle to an empty state."""
        self.open_time_ms = 0
        self.close_time_ms = 0
        self.open_price = 0.0
        self.high_price = 0.0
        self.low_price = 0.0
        self.close_price = 0.0
        self.buy_size = 0.0
        self.buy_volume = 0.0
        self.sell_size = 0.0
        self.sell_volume = 0.0
        self.vwap = 0.0
        self.num_trades = 0
        self.trades.clear()

    def copy(self, include_trades: bool = True) -> Self:
        """Create a shallow copy of the candle.

        Args:
            include_trades (bool): If True, include the trades list in the copy.

        Returns:
            Self: A new Candle instance with the same field values.
        """
        return type(self)(
            open_time_ms=self.open_time_ms,
            close_time_ms=self.close_time_ms,
            open_price=self.open_price,
            high_price=self.high_price,
            low_price=self.low_price,
            close_price=self.close_price,
            buy_size=self.buy_size,
            buy_volume=self.buy_volume,
            sell_size=self.sell_size,
            sell_volume=self.sell_volume,
            vwap=self.vwap,
            num_trades=self.num_trades,
            trades=list(self.trades) if include_trades else [],
        )

    @classmethod
    def empty(cls) -> Self:
        """Create an empty candle.

        Returns:
            Self: A new Candle with all fields zeroed and an empty trades list.
        """
        return cls(
            open_time_ms=0,
            close_time_ms=0,
            open_price=0.0,
            high_price=0.0,
            low_price=0.0,
            close_price=0.0,
            buy_size=0.0,
            buy_volume=0.0,
            sell_size=0.0,
            sell_volume=0.0,
            vwap=0.0,
            num_trades=0,
            trades=[]
        )


cdef class BaseCandles:
    """Base class for candle aggregators.

    Summarizes individual trades into Candle buckets stored in a ring buffer.
    Supports async iteration so consumers can await new closed candles.

    Attributes:
        latest_candle (Candle): The candle currently being built.
    """

    def __cinit__(self):
        """Lightweight C-level construction."""
        self.latest_candle = Candle.empty()
        self._num_candles = 0
        self.candle_push_event = []
        self._has_last_trade = False
        self._last_time_is_i64 = False
        self._last_trade_time_i64 = 0
        self._last_trade_time_ms = None
        self._pending_dropped = 0
        self._generation = 0

        # Reserved for VWAP, do not modify
        self.__cum_volume = 0.0
        self.__total_size = 0.0
        self.__vwap_scale = 1.0

    def __init__(self, int num_candles=1000, bint store_trades=True):
        """Initialize the ring buffer and trade storage setting.

        Args:
            num_candles (int): Requested history capacity (rounded up to a power
                of two) and maximum number of pending async deliveries.
            store_trades (bool): Whether to keep per-trade records in each candle.

        Raises:
            ValueError: If num_candles is not positive.
        """
        if num_candles <= 0:
            raise ValueError(f"Invalid number of candles; expected >0 but got {num_candles}")
        self._num_candles = num_candles
        self._ringbuffer = GenericRingBuffer(max_capacity=num_candles, disable_async=True)
        self._store_trades = store_trades
        self._pending_candles = deque(maxlen=num_candles)

    cdef inline double calculate_vwap(self, double price, double size) noexcept nogil:
        """Calculate the running VWAP with overflow-safe power-of-two rescaling.

        Args:
            price (double): Trade price.
            size (double): Trade size.

        Returns:
            double: Current volume-weighted average price.
        """
        cdef:
            double vol = (price * size) * self.__vwap_scale
            double sz = size * self.__vwap_scale
            double new_vol = self.__cum_volume + vol
            double new_sz = self.__total_size + sz
            double result

        if not isfinite(new_vol) or not isfinite(new_sz):
            self.__cum_volume *= 0.25
            self.__total_size *= 0.25
            self.__vwap_scale *= 0.25
            vol *= 0.25
            sz *= 0.25
            new_vol = self.__cum_volume + vol
            new_sz = self.__total_size + sz

        self.__cum_volume = new_vol
        self.__total_size = new_sz
        if self.__total_size > 0.0:
            result = self.__cum_volume / self.__total_size
            if isfinite(result):
                return result
            return copysign(DBL_MAX, result)
        return 0.0

    cdef inline bint _validate_trade_fields(
        self,
        object time_ms,
        double price,
        double size,
        bint* out_is_i64,
        i64* out_i64,
    ) except -1:
        """Validate trade numeric fields and extract exact int64 timestamp if representable."""
        cdef:
            int overflow = 0
            i64 ts_i64 = 0
            double ts_d

        if not isfinite(price) or not isfinite(size) or size < 0.0 or not isfinite(price * size):
            raise ValueError("Trade price and size must be finite, with nonnegative size")

        if PyLong_CheckExact(time_ms):
            ts_i64 = PyLong_AsLongLongAndOverflow(time_ms, &overflow)
            if overflow == 0:
                out_is_i64[0] = True
                out_i64[0] = ts_i64
                return True
            out_is_i64[0] = False
            out_i64[0] = 0
            return True

        out_is_i64[0] = False
        out_i64[0] = 0
        if isinstance(time_ms, int):
            return True
        try:
            ts_d = <double>time_ms
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Trade timestamp must be finite") from exc
        if not isfinite(ts_d):
            raise ValueError("Trade timestamp must be finite")
        return True

    cdef inline bint _check_trade_fresh(
        self,
        object time_ms,
        double price,
        double size,
        bint* out_is_i64,
        i64* out_i64,
    ) except -1:
        """Validate a trade and reject stale input without mutating stream time.

        Invalid values raise before changing state, including on stale input.
        Equal timestamps are accepted, even immediately after a candle closes.
        """
        self._validate_trade_fields(time_ms, price, size, out_is_i64, out_i64)
        if self._has_last_trade:
            if out_is_i64[0] and self._last_time_is_i64:
                if out_i64[0] < self._last_trade_time_i64:
                    return False
            elif time_ms < self._last_trade_time_ms:
                return False
        return True

    cdef inline void _commit_trade_time(self, object time_ms, bint is_i64, i64 ts_i64) noexcept:
        """Advance stream time after all trade validation and feasibility checks pass."""
        self._has_last_trade = True
        self._last_time_is_i64 = is_i64
        self._last_trade_time_i64 = ts_i64
        self._last_trade_time_ms = time_ms

    cdef inline bint accept_trade(self, object time_ms, double price, double size) except -1:
        """Validate a trade, reject stale input, and advance stream time."""
        cdef:
            bint is_i64 = False
            i64 ts_i64 = 0

        if not self._check_trade_fresh(time_ms, price, size, &is_i64, &ts_i64):
            return False
        self._commit_trade_time(time_ms, is_i64, ts_i64)
        return True

    cdef void _validate_trades_for_initialize(self, list trades):
        """Hook for subclasses to validate batch feasibility before state reset."""
        pass

    cdef void _reset_trigger_state(self):
        """Reset subclass trigger state when replaying a fresh history."""
        pass

    cdef inline void insert_and_reset_candle(self):
        """Close the current candle, store it, and reset state.

        Copies ``latest_candle`` into the ring buffer, resolves any pending
        async futures, and resets internal VWAP accumulators.
        """
        cdef object closed_candle = self.latest_candle.copy(
            include_trades=self._store_trades
        )
        self._ringbuffer.insert(closed_candle)

        cdef:
            list active_waiters
            list waiter
            list delivery_box
            bint delivered = False

        if self.candle_push_event:
            active_waiters = []
            for waiter in self.candle_push_event:
                if not waiter[0].done():
                    active_waiters.append(waiter)
            self.candle_push_event = []
            if active_waiters:
                delivery_box = [len(active_waiters), self._generation]
                for waiter in active_waiters:
                    waiter[1] = delivery_box
                    waiter[0].set_result(closed_candle)
                delivered = True

        if not delivered:
            if len(self._pending_candles) == self._pending_candles.maxlen:
                self._pending_dropped += 1
            self._pending_candles.append(closed_candle)

        self.latest_candle.reset()
        self.__cum_volume = 0.0
        self.__total_size = 0.0
        self.__vwap_scale = 1.0

    cpdef void initialize(self, list[object] trades):
        """Bootstrap candle state from a list of historical trades.

        Args:
            trades (list[Trade]): Ordered list of trades to replay.

        Raises:
            ValueError: If trades is empty or contains invalid Trade objects.
        """
        if not trades:
            raise ValueError("Cannot initialize with an empty trade list.")

        cdef:
            object t
            bint is_i64 = False
            i64 ts_i64 = 0
            list waiter

        for t in trades:
            if not isinstance(t, Trade):
                raise ValueError(f"Invalid object typing in list; expected Trade but got {type(t)}")
            self._validate_trade_fields(t.time_ms, t.price, t.size, &is_i64, &ts_i64)

        self._validate_trades_for_initialize(trades)

        self._generation += 1
        self.latest_candle.reset()
        self._ringbuffer = GenericRingBuffer(max_capacity=self._num_candles, disable_async=True)
        self._pending_candles.clear()
        self._pending_dropped = 0
        for waiter in self.candle_push_event:
            waiter[0].cancel()
        self.candle_push_event = []
        self._has_last_trade = False
        self._last_time_is_i64 = False
        self._last_trade_time_i64 = 0
        self._last_trade_time_ms = None
        self._reset_trigger_state()
        self.__cum_volume = 0.0
        self.__total_size = 0.0
        self.__vwap_scale = 1.0

        for t in trades:
            self.process_trade(t)

    cpdef void process_trade(self, object trade):
        """Process a single trade tick.

        Subclasses must override this to implement their specific trigger logic.

        Args:
            trade (Trade): The trade to ingest.

        Raises:
            NotImplementedError: Always; must be overridden.
        """
        raise NotImplementedError("Subclasses must implement this method;")

    def __len__(self):
        """Return the number of closed candles stored.

        Returns:
            int: Count of candles in the ring buffer.
        """
        return len(self._ringbuffer)

    def __getitem__(self, index: SupportsIndex) -> Candle:
        """Access a closed candle by index.

        Args:
            index (SupportsIndex): Candle index (supports negative indexing).

        Returns:
            Candle: The requested candle.

        Raises:
            IndexError: If index is out of range.
        """
        return self._ringbuffer[index]

    def __iter__(self) -> Iterator[Candle]:
        """Iterate over retained closed candles from oldest to newest."""
        for index in range(len(self._ringbuffer)):
            yield self._ringbuffer[index]

    def __aiter__(self) -> Self:
        """Return self as an async iterator.

        Returns:
            Self: Iterator over closed candles.
        """
        return self

    async def __anext__(self) -> Candle:
        """Await the next closed candle.

        Supports multiple concurrent consumers.  If a candle is already
        pending it is returned immediately; otherwise a future is created
        and awaited.

        Returns:
            Candle: The next closed candle.
        """
        cdef:
            object future
            list waiter
            object delivery_box
        if self._pending_dropped:
            dropped = self._pending_dropped
            self._pending_dropped = 0
            raise RuntimeError(f"Candle consumer overrun: {dropped} pending candles were dropped")
        if self._pending_candles:
            return self._pending_candles.popleft()
        future = asyncio.get_running_loop().create_future()
        waiter = [future, None]
        self.candle_push_event.append(waiter)
        try:
            return await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                delivery_box = waiter[1]
                if delivery_box is not None and delivery_box[1] == self._generation:
                    delivery_box[0] -= 1
                    if delivery_box[0] == 0:
                        if len(self._pending_candles) == self._pending_candles.maxlen:
                            self._pending_dropped += 1
                        else:
                            self._pending_candles.appendleft(future.result())
            raise
        finally:
            if waiter in self.candle_push_event:
                self.candle_push_event.remove(waiter)
