"""
Minimal delegation tests for the Cython CyAdvancedOrderbook wrapper.

These tests verify that the wrapper correctly delegates to CoreAdvancedOrderbook.
Core logic is tested exhaustively in engine/.
"""
from __future__ import annotations

from libc.stdint cimport uint64_t as u64
from libc.stdlib cimport malloc, free
from libc.math cimport fabs

from mm_toolbox.orderbook.advanced.level.level cimport (
    OrderbookLevel,
    OrderbookLevels,
    create_orderbook_level,
)
from mm_toolbox.orderbook.advanced.cython cimport CyAdvancedOrderbook
from mm_toolbox.orderbook.advanced.enum.enums cimport CyOrderbookSortedness


# =============================================================================
# Test Constants
# =============================================================================
DEF TICK_SIZE = 0.01
DEF LOT_SIZE = 0.001


cdef OrderbookLevels _empty_levels():
    """Return a zeroed OrderbookLevels struct without heap allocation."""
    cdef OrderbookLevels levels
    levels.num_levels = 0
    levels.levels = NULL
    return levels


cdef OrderbookLevels _alloc_levels(u64 count):
    """Allocate an OrderbookLevels struct with given capacity.

    Args:
        count: Number of OrderbookLevel slots to allocate.

    Returns:
        OrderbookLevels with allocated array and num_levels set.
    """
    if count == 0:
        return _empty_levels()
    cdef OrderbookLevel* arr = <OrderbookLevel*>malloc(count * sizeof(OrderbookLevel))
    cdef OrderbookLevels levels
    levels.num_levels = count
    levels.levels = arr
    return levels


cdef void _free_levels(OrderbookLevels* levels):
    """Free OrderbookLevels memory.

    Args:
        levels: Pointer to OrderbookLevels to free.
    """
    if levels != NULL and levels.levels != NULL:
        free(levels.levels)
        levels.levels = NULL
        levels.num_levels = 0


cdef OrderbookLevel _make_level(
    double price,
    double size,
    double tick_size,
    double lot_size,
    u64 norders=1,
):
    return create_orderbook_level(price, size, norders)


cdef OrderbookLevels _make_levels(
    double* prices,
    double* sizes,
    u64 count,
    double tick_size,
    double lot_size,
):
    """Create OrderbookLevels from price/size arrays.

    Args:
        prices: Array of price values.
        sizes: Array of size values.
        count: Number of levels.
        tick_size: Tick size for conversion.
        lot_size: Lot size for conversion.

    Returns:
        OrderbookLevels populated with raw price, size, and norders values.
    """
    cdef OrderbookLevels levels = _alloc_levels(count)
    cdef u64 i
    for i in range(count):
        levels.levels[i] = _make_level(
            prices[i], sizes[i], tick_size, lot_size, 1
        )
    return levels


cdef bint _approx_eq(double a, double b, double tol=1e-9):
    """Check if two doubles are approximately equal.

    Args:
        a: First value.
        b: Second value.
        tol: Absolute tolerance (default 1e-9).

    Returns:
        True if |a - b| < tol.
    """
    return fabs(a - b) < tol


cdef CyAdvancedOrderbook _create_book():
    """Create an CyAdvancedOrderbook with standard test settings.

    Returns:
        Initialized CyAdvancedOrderbook with TICK_SIZE, LOT_SIZE, and 64 levels.
    """
    return CyAdvancedOrderbook(
        tick_size=TICK_SIZE,
        lot_size=LOT_SIZE,
        num_levels=64,
        delta_sortedness=CyOrderbookSortedness.UNKNOWN,
        snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
    )


cdef void _populate_book(CyAdvancedOrderbook book):
    """Populate book with standard 2-level snapshot for delegation tests.

    Args:
        book: CyAdvancedOrderbook to populate with bids [100.00, 99.99] and asks [100.01, 100.02].
    """
    cdef double bid_prices[2]
    cdef double bid_sizes[2]
    cdef double ask_prices[2]
    cdef double ask_sizes[2]
    
    bid_prices[0] = 100.00; bid_prices[1] = 99.99
    bid_sizes[0] = 1.0; bid_sizes[1] = 2.0
    ask_prices[0] = 100.01; ask_prices[1] = 100.02
    ask_sizes[0] = 1.5; ask_sizes[1] = 2.5
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 2, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 2, TICK_SIZE, LOT_SIZE)
    book.consume_snapshot(asks, bids)
    _free_levels(&bids)
    _free_levels(&asks)


def test_wrapper_init():
    """Test CyAdvancedOrderbook initializes without error."""
    cdef CyAdvancedOrderbook book = _create_book()
    assert book is not None


def test_wrapper_consume_snapshot_delegation():
    """Test consume_snapshot delegates correctly and mid price is computed."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)
    cdef double mid = book.get_mid_price()
    assert _approx_eq(mid, 100.00)


def test_wrapper_consume_deltas_delegation():
    """Test consume_deltas delegates correctly and updates BBO size."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)

    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.01
    ask_sizes[0] = 5.0

    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()

    book.consume_deltas(delta_asks, delta_bids)

    cdef OrderbookLevel best_ask = book.get_ask(0)
    cdef OrderbookLevel best_bid = book.get_bid(0)
    assert book.get_num_asks() == 2
    assert book.get_num_bids() == 2
    assert _approx_eq(best_ask.price, 100.01)
    assert _approx_eq(best_ask.size, 5.0)
    assert _approx_eq(best_bid.price, 100.00)
    assert _approx_eq(best_bid.size, 1.0)
    assert _approx_eq(book.get_mid_price(), 100.00)
    _free_levels(&delta_asks)


def test_wrapper_consume_bbo_delegation():
    """Test consume_bbo delegates correctly and updates BBO size and metadata."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)

    cdef OrderbookLevel new_ask = _make_level(
        100.01, 5.0, TICK_SIZE, LOT_SIZE, 7
    )
    cdef OrderbookLevel new_bid = _make_level(
        100.00, 6.0, TICK_SIZE, LOT_SIZE, 9
    )

    book.consume_bbo(new_ask, new_bid)

    cdef OrderbookLevel best_bid = book.get_bid(0)
    cdef OrderbookLevel best_ask = book.get_ask(0)
    assert _approx_eq(best_bid.price, 100.00)
    assert _approx_eq(best_bid.size, 6.0)
    assert best_bid.norders == 9
    assert _approx_eq(best_ask.price, 100.01)
    assert _approx_eq(best_ask.size, 5.0)
    assert best_ask.norders == 7
    assert _approx_eq(book.get_mid_price(), 100.00)


def test_wrapper_consume_bbo_rejects_crossed_input():
    """Test consume_bbo rejects crossed incoming BBO levels."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)

    cdef OrderbookLevel crossed_ask = _make_level(
        100.00, 1.0, TICK_SIZE, LOT_SIZE, 1
    )
    cdef OrderbookLevel crossed_bid = _make_level(
        100.01, 1.0, TICK_SIZE, LOT_SIZE, 1
    )

    cdef bint raised = False
    try:
        book.consume_bbo(crossed_ask, crossed_bid)
    except ValueError:
        raised = True
    assert raised


def test_wrapper_calculation_delegation():
    """Test all price/spread/impact calculations delegate correctly."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)

    assert _approx_eq(book.get_mid_price(), 100.00)
    assert _approx_eq(book.get_bbo_spread(), 0.01)
    # (10000 * 1000 + 10001 * 1500) // 2500 = 10000 -> 100.00
    assert _approx_eq(book.get_wmid_price(), 100.00)
    assert _approx_eq(book.get_volume_weighted_mid_price(0.5, True), 100.005)
    assert _approx_eq(book.get_price_impact(0.5, True, True), 0.0)
    assert _approx_eq(book.get_price_impact(2.0, True, True), 0.01)
    assert _approx_eq(book.get_size_for_price_impact_bps(10.0, True, True), 4.0)
    assert not book.is_bbo_crossed(100.00, 100.01)
    assert book.is_bbo_crossed(100.02, 100.05)
    assert not book.does_bbo_price_change(100.00, 100.01)
    assert book.does_bbo_price_change(99.99, 100.01)


def test_wrapper_clear_delegation():
    """Test clear() empties book and subsequent operations raise RuntimeError."""
    cdef CyAdvancedOrderbook book = _create_book()
    _populate_book(book)
    book.clear()

    cdef bint raised = False
    try:
        book.get_mid_price()
    except RuntimeError:
        raised = True
    assert raised


def test_wrapper_get_bid_ask_out_of_bounds_raises():
    """Test get_bid and get_ask raise IndexError on empty book and OOB indices."""
    cdef CyAdvancedOrderbook book = _create_book()
    cdef bint raised

    # Empty book: index 0 must raise IndexError on both sides
    raised = False
    try:
        book.get_bid(0)
    except IndexError:
        raised = True
    assert raised, "Expected IndexError for get_bid(0) on empty book"

    raised = False
    try:
        book.get_ask(0)
    except IndexError:
        raised = True
    assert raised, "Expected IndexError for get_ask(0) on empty book"

    _populate_book(book)
    # 2 levels on each side: index 0, 1 valid; index 2 and large index must raise IndexError
    assert _approx_eq(book.get_bid(1).price, 99.99)
    assert _approx_eq(book.get_ask(1).price, 100.02)

    for bad_idx in (2, 3, 63, 1000):
        raised = False
        try:
            book.get_bid(bad_idx)
        except IndexError:
            raised = True
        assert raised, f"Expected IndexError for get_bid({bad_idx})"

        raised = False
        try:
            book.get_ask(bad_idx)
        except IndexError:
            raised = True
        assert raised, f"Expected IndexError for get_ask({bad_idx})"


def test_wrapper_init_rejects_tiny_tick_lot():
    """Test CyAdvancedOrderbook rejects tiny tick_size/lot_size whose reciprocal overflows."""
    cdef bint raised = False
    try:
        _book = CyAdvancedOrderbook(1e-309, 0.001, 16)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for tick_size=1e-309"

    raised = False
    try:
        _book = CyAdvancedOrderbook(0.01, 1e-309, 16)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for lot_size=1e-309"


cdef class NativeBookAdapter:
    """Test-only Python bridge exercising the real cdef wrapper."""
    cdef CyAdvancedOrderbook _book

    def __init__(self, double tick_size, double lot_size, capacity=64, sortedness=0):
        self._book = CyAdvancedOrderbook(tick_size, lot_size, capacity,
            <CyOrderbookSortedness><int>sortedness, <CyOrderbookSortedness><int>sortedness)

    cdef OrderbookLevels _from_rows(self, object rows):
        cdef OrderbookLevels levels
        cdef u64 i
        levels.num_levels = len(rows)
        levels.levels = NULL
        if levels.num_levels:
            levels.levels = <OrderbookLevel*>malloc(levels.num_levels * sizeof(OrderbookLevel))
            if levels.levels == NULL:
                raise MemoryError("Failed to allocate adapter levels")
        try:
            for i in range(levels.num_levels):
                levels.levels[i] = create_orderbook_level(rows[i][0], rows[i][1], rows[i][2])
        except:
            _free_levels(&levels)
            raise
        return levels

    def snapshot(self, asks, bids):
        cdef OrderbookLevels ask_levels = self._from_rows(asks)
        cdef OrderbookLevels bid_levels
        bid_levels.levels = NULL
        bid_levels.num_levels = 0
        try:
            bid_levels = self._from_rows(bids)
            self._book.consume_snapshot(ask_levels, bid_levels)
        finally:
            _free_levels(&ask_levels)
            _free_levels(&bid_levels)

    def deltas(self, asks, bids):
        cdef OrderbookLevels ask_levels = self._from_rows(asks)
        cdef OrderbookLevels bid_levels
        bid_levels.levels = NULL
        bid_levels.num_levels = 0
        try:
            bid_levels = self._from_rows(bids)
            self._book.consume_deltas(ask_levels, bid_levels)
        finally:
            _free_levels(&ask_levels)
            _free_levels(&bid_levels)

    def bbo(self, ask, bid):
        self._book.consume_bbo(create_orderbook_level(ask[0], ask[1], ask[2]),
            create_orderbook_level(bid[0], bid[1], bid[2]))

    def clear(self):
        self._book.clear()

    def rows(self, side):
        cdef u64 i, count
        cdef OrderbookLevel level
        cdef list result = []
        if side not in ("asks", "bids"):
            raise ValueError("Expected asks or bids")
        count = self._book.get_num_asks() if side == "asks" else self._book.get_num_bids()
        for i in range(count):
            level = self._book.get_ask(i) if side == "asks" else self._book.get_bid(i)
            result.append((level.price, level.size, level.norders))
        return result

    def query(self, name, *args):
        cdef OrderbookLevel bid, ask
        cdef tuple bbo
        if name == "get_bbo":
            bbo = self._book.get_bbo()
            bid, ask = bbo
            return ((bid.price, bid.size, bid.norders), (ask.price, ask.size, ask.norders))
        if name == "counts":
            return (self._book.get_num_bids(), self._book.get_num_asks())
        if name == "get_mid_price":
            return self._book.get_mid_price()
        if name == "get_bbo_spread":
            return self._book.get_bbo_spread()
        if name == "get_wmid_price":
            return self._book.get_wmid_price()
        if name == "get_volume_weighted_mid_price":
            return self._book.get_volume_weighted_mid_price(args[0], args[1])
        if name == "get_price_impact":
            return self._book.get_price_impact(args[0], args[1], args[2])
        if name == "get_size_for_price_impact_bps":
            return self._book.get_size_for_price_impact_bps(args[0], args[1], args[2])
        if name == "does_bbo_price_change":
            return self._book.does_bbo_price_change(args[0], args[1])
        if name in ("does_bbo_cross", "is_bbo_crossed"):
            return self._book.is_bbo_crossed(args[0], args[1])
        raise ValueError(f"Unknown query: {name}")
