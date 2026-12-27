"""Core advanced orderbook engine using compact normalized entries."""

from __future__ import annotations

from libc.math cimport INFINITY, floor, isfinite
from libc.stdint cimport uint64_t as u64
from libc.stdlib cimport free, malloc

from .._precision import impact_limit_tick, reciprocal, required_lots
from .enum.enums cimport CyOrderbookSortedness
from .ladder.ladder cimport OrderbookLadder, OrderbookLadderData
from .level.helpers cimport (
    compact_entries,
    convert_price_from_tick,
    convert_price_to_tick_trusted,
    convert_size_from_lot,
    convert_size_to_lot_trusted,
    reverse_entries,
    validate_price,
    validate_size,
)
from .level.level cimport (
    OrderbookEntry,
    OrderbookLevel,
    OrderbookLevels,
    create_orderbook_entry,
    create_orderbook_level,
)

cdef extern from "c/orderbook_helpers.h":
    u64 orderbook_impact_limit_tick(u64 anchor, u64 bps, bint is_buy) noexcept nogil
    u64 orderbook_weighted_mid_tick(
        u64 bid_ticks,
        u64 ask_ticks,
        u64 bid_lots,
        u64 ask_lots,
    ) noexcept nogil


cdef enum:
    SMALL_DELTA_LIMIT = 8
    ORDER_UNKNOWN = 0
    ORDER_ASCENDING = 1
    ORDER_DESCENDING = 2


cdef struct _DepthQuantity:
    u64 low
    u64 high


cdef inline _DepthQuantity _required_depth(
    double size, double lot_size, double scale, u64 price_ticks,
    double tick_size, bint is_base_currency,
):
    cdef _DepthQuantity result
    cdef object exact
    if (
        is_base_currency
        and scale >= 1.0
        and scale < 4503599627370496.0
        and scale == floor(scale)
        and size * scale < 4503599627370496.0
    ):
        result.low = convert_size_to_lot_trusted(size, scale)
        if convert_size_from_lot(result.low, lot_size) < size:
            result.low += 1
        result.high = 0
    else:
        exact = required_lots(
            size, lot_size, 1 if is_base_currency else price_ticks,
            1.0 if is_base_currency else tick_size,
        )
        # At most 2^24 levels of u64 lots fit in a ladder. An even larger
        # request is unfillable; retain a saturated 128-bit sentinel.
        if exact >= (1 << 128):
            result.low = <u64>-1
            result.high = <u64>-1
        else:
            result.low = exact & ((1 << 64) - 1)
            result.high = exact >> 64
    return result


cdef inline bint _consume_depth(_DepthQuantity* remaining, u64 lots) noexcept:
    cdef u64 previous
    if remaining.high == 0 and remaining.low <= lots:
        remaining.low = 0
        return True
    previous = remaining.low
    remaining.low -= lots
    remaining.high -= previous < lots
    return False


cdef inline int _ask_order_from_sortedness(CyOrderbookSortedness sortedness) noexcept:
    if (
        sortedness == CyOrderbookSortedness.ASCENDING
        or sortedness == CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING
    ):
        return ORDER_ASCENDING
    if (
        sortedness == CyOrderbookSortedness.DESCENDING
        or sortedness == CyOrderbookSortedness.BIDS_ASCENDING_ASKS_DESCENDING
    ):
        return ORDER_DESCENDING
    return ORDER_UNKNOWN


cdef inline int _bid_order_from_sortedness(CyOrderbookSortedness sortedness) noexcept:
    if (
        sortedness == CyOrderbookSortedness.ASCENDING
        or sortedness == CyOrderbookSortedness.BIDS_ASCENDING_ASKS_DESCENDING
    ):
        return ORDER_ASCENDING
    if (
        sortedness == CyOrderbookSortedness.DESCENDING
        or sortedness == CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING
    ):
        return ORDER_DESCENDING
    return ORDER_UNKNOWN


cdef int _infer_entries_order(OrderbookEntry* entries, u64 count) except -1:
    cdef:
        u64 i
        bint ascending = True
        bint descending = True
        u64 previous
        u64 ticks

    if count < 2:
        return ORDER_UNKNOWN

    previous = entries[0].ticks
    for i in range(1, count):
        ticks = entries[i].ticks
        if previous > ticks:
            ascending = False
        if previous < ticks:
            descending = False
        previous = ticks

    if ascending and descending:
        return ORDER_UNKNOWN
    if ascending:
        return ORDER_ASCENDING
    if descending:
        return ORDER_DESCENDING
    raise ValueError("Unsorted orderbook levels; expected stable per-side sorted input")


cdef void _validate_entries_order(
    OrderbookEntry* entries,
    u64 count,
    int expected_order,
) except *:
    cdef:
        u64 i
        u64 previous
        u64 ticks

    if count < 2:
        return

    previous = entries[0].ticks
    if expected_order == ORDER_ASCENDING:
        for i in range(1, count):
            ticks = entries[i].ticks
            if previous > ticks:
                raise ValueError(
                    "Unsorted orderbook levels; expected stable per-side sorted input"
                )
            previous = ticks
    elif expected_order == ORDER_DESCENDING:
        for i in range(1, count):
            ticks = entries[i].ticks
            if previous < ticks:
                raise ValueError(
                    "Unsorted orderbook levels; expected stable per-side sorted input"
                )
            previous = ticks


cdef class CoreAdvancedOrderbook:
    """Core orderbook engine managing normalized bid and ask ladders."""

    def __cinit__(
        self,
        double tick_size,
        double lot_size,
        u64 num_levels,
        CyOrderbookSortedness delta_sortedness,
        CyOrderbookSortedness snapshot_sortedness,
    ):
        if tick_size <= 0.0 or not isfinite(tick_size):
            raise ValueError(f"Invalid tick_size; expected finite >0 but got {tick_size}")
        if lot_size <= 0.0 or not isfinite(lot_size):
            raise ValueError(f"Invalid lot_size; expected finite >0 but got {lot_size}")
        cdef double tick_size_recip = reciprocal(tick_size)
        if not isfinite(tick_size_recip) or tick_size_recip <= 0.0:
            raise ValueError(
                f"Invalid tick_size; reciprocal must be finite >0 but got {tick_size}"
            )
        cdef double lot_size_recip = reciprocal(lot_size)
        if not isfinite(lot_size_recip) or lot_size_recip <= 0.0:
            raise ValueError(
                f"Invalid lot_size; reciprocal must be finite >0 but got {lot_size}"
            )
        if num_levels < 4:
            raise ValueError(f"Invalid num_levels; expected >=4 but got {num_levels}")
        if <int>delta_sortedness < 0 or <int>delta_sortedness > 4:
            raise ValueError(
                f"Invalid delta_sortedness; expected value in 0..4 but got {<int>delta_sortedness}"
            )
        if <int>snapshot_sortedness < 0 or <int>snapshot_sortedness > 4:
            raise ValueError(
                f"Invalid snapshot_sortedness; expected value in 0..4 but got {<int>snapshot_sortedness}"
            )

        self._tick_size = tick_size
        self._lot_size = lot_size
        self._tick_size_recip = tick_size_recip
        self._lot_size_recip = lot_size_recip
        self._max_levels = num_levels
        self._delta_sortedness = delta_sortedness
        self._snapshot_sortedness = snapshot_sortedness
        self._snapshot_ask_order = _ask_order_from_sortedness(snapshot_sortedness)
        self._snapshot_bid_order = _bid_order_from_sortedness(snapshot_sortedness)
        self._delta_ask_order = _ask_order_from_sortedness(delta_sortedness)
        self._delta_bid_order = _bid_order_from_sortedness(delta_sortedness)
        self._is_initialized = False
        self._bids = OrderbookLadder(max_levels=num_levels, is_price_ascending=False)
        self._asks = OrderbookLadder(max_levels=num_levels, is_price_ascending=True)
        self._bids_data = self._bids.get_data()
        self._asks_data = self._asks.get_data()

    cdef inline void _ensure_not_empty(self):
        if self._bids.is_empty() or self._asks.is_empty():
            raise RuntimeError(
                "Empty view on one/both sides of orderbook; cannot compute without data"
            )

    cdef inline bint _check_if_empty(self):
        return not self._bids.is_empty() or not self._asks.is_empty()

    cdef inline OrderbookLevel _level_from_entry(self, OrderbookEntry* entry):
        return create_orderbook_level(
            convert_price_from_tick(entry.ticks, self._tick_size),
            convert_size_from_lot(entry.lots, self._lot_size),
            entry.norders,
        )

    cdef inline OrderbookEntry* _ordered_entry(
        self,
        OrderbookEntry* entries,
        u64 count,
        int source_order,
        int target_order,
        u64 index,
    ) noexcept:
        if source_order == target_order:
            return &entries[index]
        return &entries[count - 1 - index]

    cdef u64 _fill_snapshot_entries(
        self,
        OrderbookEntry* entries,
        u64 count,
        OrderbookLadderData* data,
        int source_order,
        int target_order,
    ) noexcept:
        cdef:
            u64 copy_n = count if count <= data.max_levels else data.max_levels
            u64 i

        for i in range(copy_n):
            data.levels[i] = self._ordered_entry(entries, count, source_order, target_order, i)[0]
        data.num_levels = copy_n
        return copy_n

    cdef void _normalize_levels(self, OrderbookLevels levels, OrderbookEntry* entries):
        cdef u64 i
        for i in range(levels.num_levels):
            validate_price(levels.levels[i].price)
            validate_size(levels.levels[i].size)
            entries[i] = create_orderbook_entry(
                convert_price_to_tick_trusted(levels.levels[i].price, self._tick_size_recip),
                convert_size_to_lot_trusted(levels.levels[i].size, self._lot_size_recip),
                levels.levels[i].norders,
            )

    cdef bint _has_nonzero_entries(self, OrderbookEntry* entries, u64 count) noexcept:
        cdef u64 i
        for i in range(count):
            if entries[i].lots != 0:
                return True
        return False

    cdef inline bint _should_ignore_crossed_deltas(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        int ask_order,
        OrderbookEntry* bids,
        u64 bid_count,
        int bid_order,
    ) noexcept:
        cdef:
            bint has_ask_replacements = self._has_nonzero_entries(asks, ask_count)
            bint has_bid_replacements = self._has_nonzero_entries(bids, bid_count)
            u64 best_ask_ticks
            u64 worst_ask_ticks
            u64 best_bid_ticks
            u64 worst_bid_ticks
            OrderbookEntry* incoming_ask = NULL
            OrderbookEntry* incoming_bid = NULL
            u64 i
            OrderbookEntry* candidate

        # Replenishment must not read a depleted side's top or bottom.
        if self._asks.is_empty() or self._bids.is_empty():
            return False
        best_ask_ticks = self._asks.top().ticks
        worst_ask_ticks = self._asks.bottom().ticks
        best_bid_ticks = self._bids.top().ticks
        worst_bid_ticks = self._bids.bottom().ticks

        for i in range(ask_count):
            candidate = self._ordered_entry(asks, ask_count, ask_order, ORDER_ASCENDING, i)
            if candidate.lots != 0:
                incoming_ask = candidate
                break
        for i in range(bid_count):
            candidate = self._ordered_entry(bids, bid_count, bid_order, ORDER_DESCENDING, i)
            if candidate.lots != 0:
                incoming_bid = candidate
                break

        if (
            incoming_ask != NULL
            and incoming_ask[0].ticks < best_ask_ticks
            and incoming_ask[0].ticks <= worst_bid_ticks
            and not has_bid_replacements
        ):
            return True

        if (
            incoming_bid != NULL
            and incoming_bid[0].ticks > best_bid_ticks
            and incoming_bid[0].ticks >= worst_ask_ticks
            and not has_ask_replacements
        ):
            return True

        return False

    cdef OrderbookEntry* _completed_side_top(
        self,
        OrderbookLadder ladder,
        OrderbookLadderData* data,
        OrderbookEntry* entries,
        u64 count,
        int source_order,
        int target_order,
    ) noexcept:
        """Find the completed side's touch without applying capacity or copying."""
        cdef:
            u64 old_i = 0
            u64 update_i = 0
            OrderbookEntry* old
            OrderbookEntry* update
            OrderbookEntry* candidate
            bint update_first
        while old_i < data.num_levels or update_i < count:
            if update_i >= count:
                return ladder.at(old_i)
            update = self._ordered_entry(entries, count, source_order, target_order, update_i)
            if old_i >= data.num_levels:
                candidate = update
                update_i += 1
            else:
                old = ladder.at(old_i)
                if old.ticks == update.ticks:
                    candidate = update
                    old_i += 1
                    update_i += 1
                else:
                    update_first = (update.ticks < old.ticks if data.is_price_ascending
                                    else update.ticks > old.ticks)
                    if update_first:
                        candidate = update
                        update_i += 1
                    else:
                        return old
            if candidate.lots != 0:
                return candidate
        return NULL

    cdef void _prune_completed_crossing(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        int ask_order,
        OrderbookEntry* bids,
        u64 bid_count,
        int bid_order,
    ) noexcept:
        """Discard crossed depth before bounded insertion can evict valid tails."""
        cdef:
            OrderbookEntry* touch
            u64 ticks
            u64 i
        if ask_count > 0:
            touch = self._completed_side_top(self._asks, self._asks_data, asks,
                                             ask_count, ask_order, ORDER_ASCENDING)
            if touch != NULL:
                ticks = touch.ticks
                while self._bids_data.num_levels and self._bids.top().ticks >= ticks:
                    self._bids.roll_left(0)
                    self._bids.decrement_count()
                for i in range(bid_count):
                    if bids[i].ticks >= ticks:
                        bids[i].lots = 0
        if bid_count > 0:
            touch = self._completed_side_top(self._bids, self._bids_data, bids,
                                             bid_count, bid_order, ORDER_DESCENDING)
            if touch != NULL:
                ticks = touch.ticks
                while self._asks_data.num_levels and self._asks.top().ticks <= ticks:
                    self._asks.roll_left(0)
                    self._asks.decrement_count()
                for i in range(ask_count):
                    if asks[i].ticks <= ticks:
                        asks[i].lots = 0

    cdef bint _can_apply_replacement_side(
        self,
        OrderbookLadder ladder,
        OrderbookLadderData* data,
        OrderbookEntry* entries,
        u64 count,
        int source_order,
        int target_order,
    ) noexcept:
        cdef:
            u64 update_i
            u64 ladder_i = 0
            OrderbookEntry* entry
            u64 current_ticks

        if count == 0:
            return True
        if data.num_levels == 0:
            return False

        for update_i in range(count):
            entry = self._ordered_entry(entries, count, source_order, target_order, update_i)
            if entry.lots == 0:
                return False
            if update_i == 0:
                ladder_i = ladder.seek_start(entry.ticks)
            while ladder_i < data.num_levels:
                current_ticks = ladder.at(ladder_i).ticks
                if current_ticks == entry.ticks:
                    break
                if data.is_price_ascending:
                    if current_ticks > entry.ticks:
                        return False
                else:
                    if current_ticks < entry.ticks:
                        return False
                ladder_i += 1
            if ladder_i >= data.num_levels or ladder.at(ladder_i).ticks != entry.ticks:
                return False
            ladder_i += 1

        return True

    cdef void _apply_replacement_side(
        self,
        OrderbookLadder ladder,
        OrderbookLadderData* data,
        OrderbookEntry* entries,
        u64 count,
        int source_order,
        int target_order,
    ) noexcept:
        cdef:
            u64 update_i
            u64 ladder_i = 0
            OrderbookEntry* entry

        for update_i in range(count):
            entry = self._ordered_entry(entries, count, source_order, target_order, update_i)
            if update_i == 0:
                ladder_i = ladder.seek_start(entry.ticks)
            while ladder.at(ladder_i).ticks != entry.ticks:
                ladder_i += 1
            ladder.assign_entry(ladder_i, entry)
            ladder_i += 1

    cdef bint _try_apply_replacement_deltas(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        int ask_order,
        OrderbookEntry* bids,
        u64 bid_count,
        int bid_order,
    ) noexcept:
        if not self._can_apply_replacement_side(
            self._asks,
            self._asks_data,
            asks,
            ask_count,
            ask_order,
            ORDER_ASCENDING,
        ):
            return False
        if not self._can_apply_replacement_side(
            self._bids,
            self._bids_data,
            bids,
            bid_count,
            bid_order,
            ORDER_DESCENDING,
        ):
            return False

        self._apply_replacement_side(
            self._asks,
            self._asks_data,
            asks,
            ask_count,
            ask_order,
            ORDER_ASCENDING,
        )
        self._apply_replacement_side(
            self._bids,
            self._bids_data,
            bids,
            bid_count,
            bid_order,
            ORDER_DESCENDING,
        )
        if ask_count > 0:
            self._remove_crossed_bids()
        if bid_count > 0:
            self._remove_crossed_asks()
        return True

    cdef inline void _apply_entry_delta(
        self,
        OrderbookLadder ladder,
        OrderbookLadderData* data,
        OrderbookEntry* entry,
    ) noexcept:
        cdef u64 index

        if data.num_levels == 0:
            if entry.lots != 0:
                ladder.insert_entry(0, entry)
                ladder.increment_count()
            return

        index = ladder.seek_start(entry.ticks)
        if index < data.num_levels and ladder.at(index).ticks == entry.ticks:
            if entry.lots == 0:
                ladder.roll_left(index)
                ladder.decrement_count()
            else:
                ladder.assign_entry(index, entry)
        elif entry.lots != 0 and index < data.max_levels:
            ladder.roll_right(index)
            ladder.insert_entry(index, entry)
            ladder.increment_count()

    cdef inline void _apply_small_deltas(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        OrderbookEntry* bids,
        u64 bid_count,
    ) noexcept:
        cdef u64 i

        # Delete first: temporary capacity pressure must not evict an unchanged
        # tail that belongs in the completed batch's retained best levels.
        for i in range(ask_count):
            if asks[i].lots == 0:
                self._apply_entry_delta(self._asks, self._asks_data, &asks[i])
        for i in range(bid_count):
            if bids[i].lots == 0:
                self._apply_entry_delta(self._bids, self._bids_data, &bids[i])
        for i in range(ask_count):
            if asks[i].lots != 0:
                self._apply_entry_delta(self._asks, self._asks_data, &asks[i])
        for i in range(bid_count):
            if bids[i].lots != 0:
                self._apply_entry_delta(self._bids, self._bids_data, &bids[i])
        if ask_count > 0:
            self._remove_crossed_bids()
        if bid_count > 0:
            self._remove_crossed_asks()

    cdef void _remove_crossed_bids(self):
        while (
            self._bids_data.num_levels > 0
            and self._asks_data.num_levels > 0
            and self._bids.top().ticks >= self._asks.top().ticks
        ):
            self._bids.roll_left(0)
            self._bids.decrement_count()

    cdef void _remove_crossed_asks(self):
        while (
            self._bids_data.num_levels > 0
            and self._asks_data.num_levels > 0
            and self._bids.top().ticks >= self._asks.top().ticks
        ):
            self._asks.roll_left(0)
            self._asks.decrement_count()

    cdef inline void _assign_top(self, OrderbookLadder ladder, OrderbookEntry* entry):
        """Set a nonzero authoritative touch, retaining only valid deeper levels.

        Args:
            ladder: The ask or bid ladder receiving the quote.
            entry: Normalized quote with a nonzero quantity.
        """
        cdef OrderbookLadderData* data = ladder.get_data()
        cdef u64 skipped
        cdef u64 top_ticks

        if data.num_levels > 0:
            top_ticks = ladder.top().ticks
            if entry.ticks == top_ticks:
                ladder.assign_entry(0, entry)
                return

            if (
                (data.is_price_ascending and entry.ticks > top_ticks)
                or (not data.is_price_ascending and entry.ticks < top_ticks)
            ):
                # A worse quote invalidates every better-priced level. Seek
                # once and drop the prefix without copying the surviving depth.
                skipped = ladder.seek_start(entry.ticks)
                data.head = (data.head + skipped) % data.max_levels
                data.num_levels -= skipped
                if data.num_levels > 0 and ladder.top().ticks == entry.ticks:
                    ladder.assign_entry(0, entry)
                    return

        ladder.roll_right(0)
        ladder.insert_entry(0, entry)
        ladder.increment_count()

    cdef inline void clear(self):
        self._bids.reset()
        self._asks.reset()
        self._is_initialized = False

    cdef void consume_snapshot_entries(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        OrderbookEntry* bids,
        u64 bid_count,
    ):
        cdef:
            int inferred_ask = ORDER_UNKNOWN
            int inferred_bid = ORDER_UNKNOWN
            int ask_order = self._snapshot_ask_order
            int bid_order = self._snapshot_bid_order
            OrderbookEntry* best_ask = NULL
            OrderbookEntry* best_bid = NULL

        if self._snapshot_sortedness == CyOrderbookSortedness.UNKNOWN:
            if ask_order == ORDER_UNKNOWN:
                inferred_ask = _infer_entries_order(asks, ask_count)
                if inferred_ask != ORDER_UNKNOWN:
                    ask_order = inferred_ask
            else:
                _validate_entries_order(asks, ask_count, ask_order)

            if bid_order == ORDER_UNKNOWN:
                inferred_bid = _infer_entries_order(bids, bid_count)
                if inferred_bid != ORDER_UNKNOWN:
                    bid_order = inferred_bid
            else:
                _validate_entries_order(bids, bid_count, bid_order)

        # Collapse normalized equal ticks in feed order before reversing a side.
        # A final zero quantity deletes the tick, including in snapshots.
        ask_count = compact_entries(asks, ask_count, True)
        bid_count = compact_entries(bids, bid_count, True)

        if ask_order == ORDER_UNKNOWN:
            ask_order = ORDER_ASCENDING
        if bid_order == ORDER_UNKNOWN:
            bid_order = ORDER_DESCENDING

        if ask_count > 0:
            best_ask = self._ordered_entry(asks, ask_count, ask_order, ORDER_ASCENDING, 0)
        if bid_count > 0:
            best_bid = self._ordered_entry(bids, bid_count, bid_order, ORDER_DESCENDING, 0)

        if (
            ask_count > 0
            and bid_count > 0
            and best_bid[0].ticks >= best_ask[0].ticks
        ):
            raise ValueError("Crossed snapshot; best bid must be below best ask")

        # Sortedness inference is part of the snapshot transaction as well.
        if inferred_ask != ORDER_UNKNOWN:
            self._snapshot_ask_order = inferred_ask
        if inferred_bid != ORDER_UNKNOWN:
            self._snapshot_bid_order = inferred_bid
        self._asks.reset()
        self._bids.reset()
        self._fill_snapshot_entries(
            asks,
            ask_count,
            self._asks_data,
            ask_order,
            ORDER_ASCENDING,
        )
        self._fill_snapshot_entries(
            bids,
            bid_count,
            self._bids_data,
            bid_order,
            ORDER_DESCENDING,
        )
        self._is_initialized = True

    cdef void consume_deltas_entries(
        self,
        OrderbookEntry* asks,
        u64 ask_count,
        OrderbookEntry* bids,
        u64 bid_count,
    ):
        if not self._is_initialized:
            return

        cdef:
            int inferred_ask = ORDER_UNKNOWN
            int inferred_bid = ORDER_UNKNOWN
            int ask_order = self._delta_ask_order
            int bid_order = self._delta_bid_order

        if self._delta_sortedness == CyOrderbookSortedness.UNKNOWN:
            if ask_order == ORDER_UNKNOWN:
                inferred_ask = _infer_entries_order(asks, ask_count)
                if inferred_ask != ORDER_UNKNOWN:
                    ask_order = inferred_ask
            else:
                _validate_entries_order(asks, ask_count, ask_order)

            if bid_order == ORDER_UNKNOWN:
                inferred_bid = _infer_entries_order(bids, bid_count)
                if inferred_bid != ORDER_UNKNOWN:
                    bid_order = inferred_bid
            else:
                _validate_entries_order(bids, bid_count, bid_order)

        ask_count = compact_entries(asks, ask_count, False)
        bid_count = compact_entries(bids, bid_count, False)

        if ask_order == ORDER_UNKNOWN:
            ask_order = ORDER_ASCENDING
        if bid_order == ORDER_UNKNOWN:
            bid_order = ORDER_DESCENDING

        # Both inference passes must succeed before either order is committed.
        if inferred_ask != ORDER_UNKNOWN:
            self._delta_ask_order = inferred_ask
        if inferred_bid != ORDER_UNKNOWN:
            self._delta_bid_order = inferred_bid

        if ask_count + bid_count <= SMALL_DELTA_LIMIT:
            if self._should_ignore_crossed_deltas(
                asks,
                ask_count,
                ask_order,
                bids,
                bid_count,
                bid_order,
            ):
                return
            self._prune_completed_crossing(asks, ask_count, ask_order, bids, bid_count, bid_order)
            self._apply_small_deltas(asks, ask_count, bids, bid_count)
            return

        if self._should_ignore_crossed_deltas(
            asks,
            ask_count,
            ask_order,
            bids,
            bid_count,
            bid_order,
        ):
            return

        if self._try_apply_replacement_deltas(
            asks,
            ask_count,
            ask_order,
            bids,
            bid_count,
            bid_order,
        ):
            return

        self._prune_completed_crossing(asks, ask_count, ask_order, bids, bid_count, bid_order)
        if ask_count > 0:
            if ask_order != ORDER_ASCENDING:
                reverse_entries(asks, ask_count)
            self._asks.apply_sorted_deltas(asks, ask_count)
        if bid_count > 0:
            if bid_order != ORDER_DESCENDING:
                reverse_entries(bids, bid_count)
            self._bids.apply_sorted_deltas(bids, bid_count)
        if ask_count > 0:
            self._remove_crossed_bids()
        if bid_count > 0:
            self._remove_crossed_asks()

    cdef void consume_snapshot(self, OrderbookLevels new_asks, OrderbookLevels new_bids):
        cdef:
            OrderbookEntry* ask_entries = NULL
            OrderbookEntry* bid_entries = NULL
            u64 ask_count = new_asks.num_levels
            u64 bid_count = new_bids.num_levels

        cdef u64 max_entries = (<size_t>-1) // sizeof(OrderbookEntry)
        if new_asks.num_levels > max_entries or new_bids.num_levels > max_entries:
            raise MemoryError("Requested snapshot level count exceeds addressable memory")

        if new_asks.num_levels > 0:
            ask_entries = <OrderbookEntry*>malloc(<size_t>new_asks.num_levels * sizeof(OrderbookEntry))
            if ask_entries == NULL:
                raise MemoryError("Failed to allocate normalized ask entries")
        if new_bids.num_levels > 0:
            bid_entries = <OrderbookEntry*>malloc(<size_t>new_bids.num_levels * sizeof(OrderbookEntry))
            if bid_entries == NULL:
                if ask_entries != NULL:
                    free(ask_entries)
                raise MemoryError("Failed to allocate normalized bid entries")

        try:
            self._normalize_levels(new_asks, ask_entries)
            self._normalize_levels(new_bids, bid_entries)
            self.consume_snapshot_entries(ask_entries, ask_count, bid_entries, bid_count)
        finally:
            if ask_entries != NULL:
                free(ask_entries)
            if bid_entries != NULL:
                free(bid_entries)

    cdef void consume_deltas(self, OrderbookLevels asks, OrderbookLevels bids):
        cdef:
            OrderbookEntry* ask_entries = NULL
            OrderbookEntry* bid_entries = NULL
            u64 ask_count = asks.num_levels
            u64 bid_count = bids.num_levels

        cdef u64 max_entries = (<size_t>-1) // sizeof(OrderbookEntry)
        if asks.num_levels > max_entries or bids.num_levels > max_entries:
            raise MemoryError("Requested delta level count exceeds addressable memory")

        if asks.num_levels > 0:
            ask_entries = <OrderbookEntry*>malloc(<size_t>asks.num_levels * sizeof(OrderbookEntry))
            if ask_entries == NULL:
                raise MemoryError("Failed to allocate normalized ask delta entries")
        if bids.num_levels > 0:
            bid_entries = <OrderbookEntry*>malloc(<size_t>bids.num_levels * sizeof(OrderbookEntry))
            if bid_entries == NULL:
                if ask_entries != NULL:
                    free(ask_entries)
                raise MemoryError("Failed to allocate normalized bid delta entries")

        try:
            self._normalize_levels(asks, ask_entries)
            self._normalize_levels(bids, bid_entries)
            self.consume_deltas_entries(ask_entries, ask_count, bid_entries, bid_count)
        finally:
            if ask_entries != NULL:
                free(ask_entries)
            if bid_entries != NULL:
                free(bid_entries)

    cdef void consume_bbo_entries(self, OrderbookEntry ask_entry, OrderbookEntry bid_entry):
        if bid_entry.ticks >= ask_entry.ticks:
            raise ValueError("Crossed BBO; bid price must be below ask price")
        # Reject ambiguous deletion quotes before changing either side.
        if ask_entry.lots == 0 and (
            self._asks.is_empty() or ask_entry.ticks != self._asks.top().ticks
        ):
            raise ValueError("Zero ask BBO must match the current best ask")
        if bid_entry.lots == 0 and (
            self._bids.is_empty() or bid_entry.ticks != self._bids.top().ticks
        ):
            raise ValueError("Zero bid BBO must match the current best bid")

        if ask_entry.lots != 0:
            self._assign_top(self._asks, &ask_entry)
        else:
            self._asks.roll_left(0)
            self._asks.decrement_count()

        if bid_entry.lots != 0:
            self._assign_top(self._bids, &bid_entry)
        else:
            self._bids.roll_left(0)
            self._bids.decrement_count()

        self._remove_crossed_asks()
        self._is_initialized = True

    cdef void consume_bbo(self, OrderbookLevel ask, OrderbookLevel bid):
        self.consume_bbo_values(
            ask.price,
            ask.size,
            bid.price,
            bid.size,
            ask.norders,
            bid.norders,
        )

    cdef void consume_bbo_values(
        self,
        double ask_price,
        double ask_size,
        double bid_price,
        double bid_size,
        u64 ask_norders,
        u64 bid_norders,
    ):
        validate_price(ask_price)
        validate_size(ask_size)
        validate_price(bid_price)
        validate_size(bid_size)

        cdef:
            u64 ask_ticks = convert_price_to_tick_trusted(ask_price, self._tick_size_recip)
            u64 bid_ticks = convert_price_to_tick_trusted(bid_price, self._tick_size_recip)
            OrderbookEntry ask_entry = create_orderbook_entry(
                ask_ticks,
                convert_size_to_lot_trusted(ask_size, self._lot_size_recip),
                ask_norders,
            )
            OrderbookEntry bid_entry = create_orderbook_entry(
                bid_ticks,
                convert_size_to_lot_trusted(bid_size, self._lot_size_recip),
                bid_norders,
            )

        if bid_ticks >= ask_ticks:
            raise ValueError("Crossed BBO; bid price must be below ask price")
        self.consume_bbo_entries(ask_entry, bid_entry)

    cdef inline double get_mid_price(self):
        self._ensure_not_empty()
        cdef u64 bid_ticks = self._bids.top().ticks
        cdef u64 ask_ticks = self._asks.top().ticks
        return convert_price_from_tick(bid_ticks + (ask_ticks - bid_ticks) // 2, self._tick_size)

    cdef inline double get_bbo_spread(self):
        self._ensure_not_empty()
        cdef u64 bid_ticks = self._bids.top().ticks
        cdef u64 ask_ticks = self._asks.top().ticks
        if ask_ticks >= bid_ticks:
            return convert_price_from_tick(ask_ticks - bid_ticks, self._tick_size)
        return -convert_price_from_tick(bid_ticks - ask_ticks, self._tick_size)

    cdef inline double get_wmid_price(self):
        self._ensure_not_empty()
        cdef OrderbookEntry* bid = self._bids.top()
        cdef OrderbookEntry* ask = self._asks.top()
        cdef u64 weighted_ticks = orderbook_weighted_mid_tick(
            bid.ticks, ask.ticks, bid.lots, ask.lots,
        )
        return convert_price_from_tick(weighted_ticks, self._tick_size)

    cdef inline double get_volume_weighted_mid_price(self, double size, bint is_base_currency):
        self._ensure_not_empty()
        if not isfinite(size):
            raise ValueError("Invalid size; expected a finite value")
        cdef double mid_price = self.get_mid_price()
        if size <= 0.0:
            return mid_price
        cdef:
            u64 bid_ticks = self._bids.top().ticks
            u64 mid_ticks = bid_ticks + (self._asks.top().ticks - bid_ticks) // 2
            _DepthQuantity needed
            _DepthQuantity depth
            double target
            double remaining
            double consumed
            double available
            double buy_notional = 0.0
            double sell_notional = 0.0
            u64 i
        if not is_base_currency and (mid_ticks == 0 or mid_price == 0.0):
            raise ValueError("Cannot convert quote size with zero anchor price")
        needed = _required_depth(
            size, self._lot_size, self._lot_size_recip, mid_ticks,
            self._tick_size, is_base_currency,
        )
        depth = needed
        target = size if is_base_currency else (size / mid_price)
        if target == 0.0:
            return mid_price
        remaining = target
        for i in range(self._asks_data.num_levels):
            available = convert_size_from_lot(self._asks.at(i).lots, self._lot_size)
            consumed = available if available < remaining else remaining
            if consumed < 0.0:
                consumed = 0.0
            buy_notional += <double>self._asks.at(i).ticks * consumed
            remaining -= consumed
            if _consume_depth(&depth, self._asks.at(i).lots):
                break
        if depth.low != 0 or depth.high != 0:
            return INFINITY
        remaining = target
        depth = needed
        for i in range(self._bids_data.num_levels):
            available = convert_size_from_lot(self._bids.at(i).lots, self._lot_size)
            consumed = available if available < remaining else remaining
            if consumed < 0.0:
                consumed = 0.0
            sell_notional += <double>self._bids.at(i).ticks * consumed
            remaining -= consumed
            if _consume_depth(&depth, self._bids.at(i).lots):
                break
        if depth.low != 0 or depth.high != 0:
            return INFINITY
        return (buy_notional + sell_notional) * self._tick_size / (2.0 * target)

    cdef inline double get_price_impact(self, double size, bint is_buy, bint is_base_currency):
        self._ensure_not_empty()
        if not isfinite(size):
            raise ValueError("Invalid size; expected a finite value")
        if size <= 0.0:
            return 0.0
        cdef:
            OrderbookLadder side = self._asks if is_buy else self._bids
            OrderbookLadderData* side_data = side.get_data()
            u64 touch_anchor_ticks = side.top().ticks
            _DepthQuantity depth
            u64 last_touched_ticks
            u64 i
        if not is_base_currency and touch_anchor_ticks == 0:
            raise ValueError("Cannot convert quote size with zero anchor price")
        depth = _required_depth(
            size, self._lot_size, self._lot_size_recip, touch_anchor_ticks,
            self._tick_size, is_base_currency,
        )
        for i in range(side_data.num_levels):
            if _consume_depth(&depth, side.at(i).lots):
                last_touched_ticks = side.at(i).ticks
                return (last_touched_ticks - touch_anchor_ticks if is_buy
                        else touch_anchor_ticks - last_touched_ticks) * self._tick_size
        return INFINITY

    cdef inline double get_size_for_price_impact_bps(
        self,
        double impact_bps,
        bint is_buy,
        bint is_base_currency,
    ):
        self._ensure_not_empty()
        if not isfinite(impact_bps):
            raise ValueError("Invalid impact_bps; expected a finite value")
        if impact_bps <= 0.0:
            return 0.0
        cdef:
            OrderbookLadder side = self._asks if is_buy else self._bids
            OrderbookLadderData* side_data = side.get_data()
            u64 touch_anchor_ticks = side.top().ticks
            u64 limit_ticks
            u64 ticks
            u64 lots
            double total_lots = 0.0
            double total_ticks_times_lots = 0.0
            u64 i
        if impact_bps < 18446744073709551616.0 and impact_bps == floor(impact_bps):
            limit_ticks = orderbook_impact_limit_tick(touch_anchor_ticks, <u64>impact_bps, is_buy)
        else:
            limit_ticks = impact_limit_tick(touch_anchor_ticks, impact_bps, is_buy)
        if is_buy:
            for i in range(side_data.num_levels):
                ticks = side.at(i).ticks
                if ticks > limit_ticks:
                    break
                lots = side.at(i).lots
                total_lots += lots
                total_ticks_times_lots += <double>ticks * <double>lots
        else:
            for i in range(side_data.num_levels):
                ticks = side.at(i).ticks
                if ticks < limit_ticks:
                    break
                lots = side.at(i).lots
                total_lots += lots
                total_ticks_times_lots += <double>ticks * <double>lots
        if is_base_currency:
            return total_lots * self._lot_size
        return (self._tick_size * self._lot_size) * total_ticks_times_lots

    cdef inline bint is_bbo_crossed(
        self,
        double other_bid_price,
        double other_ask_price,
    ):
        self._ensure_not_empty()
        validate_price(other_bid_price)
        validate_price(other_ask_price)
        cdef u64 other_bid_ticks = convert_price_to_tick_trusted(
            other_bid_price,
            self._tick_size_recip,
        )
        cdef u64 other_ask_ticks = convert_price_to_tick_trusted(
            other_ask_price,
            self._tick_size_recip,
        )
        return (
            self._bids.top().ticks > other_ask_ticks
            or self._asks.top().ticks < other_bid_ticks
        )

    cdef inline bint does_bbo_price_change(self, double bid_price, double ask_price):
        self._ensure_not_empty()
        validate_price(bid_price)
        validate_price(ask_price)
        cdef u64 other_bid_ticks = convert_price_to_tick_trusted(
            bid_price,
            self._tick_size_recip,
        )
        cdef u64 other_ask_ticks = convert_price_to_tick_trusted(
            ask_price,
            self._tick_size_recip,
        )
        return (
            self._bids.top().ticks != other_bid_ticks
            or self._asks.top().ticks != other_ask_ticks
        )

    cdef inline OrderbookLadderData* get_bids_data(self) noexcept:
        return self._bids_data

    cdef inline OrderbookLadderData* get_asks_data(self) noexcept:
        return self._asks_data
