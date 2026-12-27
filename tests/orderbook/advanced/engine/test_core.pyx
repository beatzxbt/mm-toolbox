"""
Layer 3: CoreAdvancedOrderbook tests.

Tests core engine functionality: initialization, snapshot ingestion,
delta processing, BBO updates, price calculations, and state management.
"""
from __future__ import annotations

from libc.stdint cimport uint64_t as u64
from libc.stdlib cimport malloc, free
from libc.math cimport fabs, isinf

from mm_toolbox.orderbook.advanced.level.level cimport (
    OrderbookLevel,
    OrderbookLevels,
    create_orderbook_level,
)
from mm_toolbox.orderbook.advanced.ladder.ladder cimport (
    OrderbookLadder,
    OrderbookLadderData,
    c_ladder_at,
)
from mm_toolbox.orderbook.advanced.core cimport CoreAdvancedOrderbook
from mm_toolbox.orderbook.advanced.enum.enums cimport CyOrderbookSortedness


# =============================================================================
# Test Constants
# =============================================================================
DEF TICK_SIZE = 0.01
DEF LOT_SIZE = 0.001
DEF DEFAULT_LEVELS = 64


# =============================================================================
# Helper Functions
# =============================================================================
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


cdef OrderbookLevel _make_raw_level(
    double price,
    double size,
    double tick_size,
    double lot_size,
    u64 norders=1,
):
    """Create a raw test level while preserving legacy helper call shape."""
    return create_orderbook_level(price, size, norders)


cdef void _free_levels(OrderbookLevels* levels):
    """Free OrderbookLevels memory.

    Args:
        levels: Pointer to OrderbookLevels to free.
    """
    if levels != NULL and levels.levels != NULL:
        free(levels.levels)
        levels.levels = NULL
        levels.num_levels = 0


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
        OrderbookLevels populated with raw price/size values.
    """
    cdef OrderbookLevels levels = _alloc_levels(count)
    cdef u64 i
    for i in range(count):
        levels.levels[i] = _make_raw_level(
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


cdef u64 _entry_ticks(OrderbookLadderData* data, u64 index):
    return c_ladder_at(data, index).ticks


cdef double _entry_price(OrderbookLadderData* data, u64 index):
    return _entry_ticks(data, index) * TICK_SIZE


cdef double _entry_size(OrderbookLadderData* data, u64 index):
    return c_ladder_at(data, index).lots * LOT_SIZE


# LAYER 3: CoreAdvancedOrderbook (RIGOROUS ENGINE TESTING)
# =============================================================================

# -----------------------------------------------------------------------------
# Core helper functions for Layer 3 tests
# -----------------------------------------------------------------------------

cdef CoreAdvancedOrderbook _create_core(
    u64 num_levels=DEFAULT_LEVELS,
    CyOrderbookSortedness delta_sortedness=CyOrderbookSortedness.UNKNOWN,
    CyOrderbookSortedness snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
):
    """Create a CoreAdvancedOrderbook with standard settings.

    Args:
        num_levels: Maximum number of levels per side.
        delta_sortedness: Expected sortedness of delta updates.
        snapshot_sortedness: Expected sortedness of snapshot data.

    Returns:
        Initialized CoreAdvancedOrderbook with TICK_SIZE and LOT_SIZE.
    """
    return CoreAdvancedOrderbook(
        tick_size=TICK_SIZE,
        lot_size=LOT_SIZE,
        num_levels=num_levels,
        delta_sortedness=delta_sortedness,
        snapshot_sortedness=snapshot_sortedness,
    )


cdef void _populate_standard_book(CoreAdvancedOrderbook core):
    """Populate core with standard 3-level book for consistent test baseline.

    Creates bids [100.00, 99.99, 99.98] and asks [100.01, 100.02, 100.03]
    so tests have a predictable starting state.

    Args:
        core: CoreAdvancedOrderbook to populate.
    """
    cdef double bid_prices[3]
    cdef double bid_sizes[3]
    cdef double ask_prices[3]
    cdef double ask_sizes[3]
    
    bid_prices[0] = 100.00; bid_prices[1] = 99.99; bid_prices[2] = 99.98
    bid_sizes[0] = 1.0; bid_sizes[1] = 2.0; bid_sizes[2] = 3.0
    
    ask_prices[0] = 100.01; ask_prices[1] = 100.02; ask_prices[2] = 100.03
    ask_sizes[0] = 1.5; ask_sizes[1] = 2.5; ask_sizes[2] = 3.5
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 3, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 3, TICK_SIZE, LOT_SIZE)
    
    core.consume_snapshot(asks, bids)
    
    _free_levels(&bids)
    _free_levels(&asks)


cdef void _populate_wide_spread_book(CoreAdvancedOrderbook core):
    """Populate core with a wider spread for valid inside-spread BBO tests."""
    cdef double bid_prices[3]
    cdef double bid_sizes[3]
    cdef double ask_prices[3]
    cdef double ask_sizes[3]

    bid_prices[0] = 100.00; bid_prices[1] = 99.99; bid_prices[2] = 99.98
    bid_sizes[0] = 1.0; bid_sizes[1] = 2.0; bid_sizes[2] = 3.0

    ask_prices[0] = 100.03; ask_prices[1] = 100.04; ask_prices[2] = 100.05
    ask_sizes[0] = 1.5; ask_sizes[1] = 2.5; ask_sizes[2] = 3.5

    cdef OrderbookLevels bids = _make_levels(
        bid_prices,
        bid_sizes,
        3,
        TICK_SIZE,
        LOT_SIZE,
    )
    cdef OrderbookLevels asks = _make_levels(
        ask_prices,
        ask_sizes,
        3,
        TICK_SIZE,
        LOT_SIZE,
    )

    core.consume_snapshot(asks, bids)

    _free_levels(&bids)
    _free_levels(&asks)


# -----------------------------------------------------------------------------
# 3.1 Initialization tests
# -----------------------------------------------------------------------------

def test_core_init_valid():
    """Test valid CoreAdvancedOrderbook initialization."""
    cdef CoreAdvancedOrderbook core = CoreAdvancedOrderbook(
        tick_size=0.01,
        lot_size=0.001,
        num_levels=646,
        delta_sortedness=CyOrderbookSortedness.UNKNOWN,
        snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
    )
    # Should not raise


def test_core_init_zero_tick_size():
    """Test zero tick_size raises ValueError."""
    cdef bint raised = False
    try:
        _dummy = CoreAdvancedOrderbook(
            tick_size=0.0,
            lot_size=0.001,
            num_levels=646,
            delta_sortedness=CyOrderbookSortedness.UNKNOWN,
            snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError"


def test_core_init_negative_tick_size():
    """Test negative tick_size raises ValueError."""
    cdef bint raised = False
    try:
        _dummy = CoreAdvancedOrderbook(
            tick_size=-0.01,
            lot_size=0.001,
            num_levels=646,
            delta_sortedness=CyOrderbookSortedness.UNKNOWN,
            snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError"


def test_core_init_zero_lot_size():
    """Test zero lot_size raises ValueError."""
    cdef bint raised = False
    try:
        _dummy = CoreAdvancedOrderbook(
            tick_size=0.01,
            lot_size=0.0,
            num_levels=646,
            delta_sortedness=CyOrderbookSortedness.UNKNOWN,
            snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError"


def test_core_init_negative_lot_size():
    """Test negative lot_size raises ValueError."""
    cdef bint raised = False
    try:
        _dummy = CoreAdvancedOrderbook(
            tick_size=0.01,
            lot_size=-0.001,
            num_levels=646,
            delta_sortedness=CyOrderbookSortedness.UNKNOWN,
            snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError"


def test_core_init_zero_levels():
    """Test zero num_levels raises ValueError."""
    cdef bint raised = False
    try:
        _dummy = CoreAdvancedOrderbook(
            tick_size=0.01,
            lot_size=0.001,
            num_levels=0,
            delta_sortedness=CyOrderbookSortedness.UNKNOWN,
            snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError"


def test_core_init_single_level():
    """Test num_levels below minimum 4 raises ValueError and num_levels=4 succeeds."""
    cdef bint raised
    for bad_levels in (1, 2, 3):
        raised = False
        try:
            _dummy = _create_core(num_levels=bad_levels)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for num_levels={bad_levels}"

    cdef CoreAdvancedOrderbook core = _create_core(num_levels=4)
    assert core.get_bids_data().max_levels == 4
    assert core.get_asks_data().max_levels == 4


def test_core_init_large_levels():
    """Test large num_levels allocation."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=10000)
    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    assert bids_view.max_levels == 10000
    assert asks_view.max_levels == 10000


def test_core_init_all_sortedness_modes():
    """Test all sortedness modes are accepted."""
    cdef CoreAdvancedOrderbook core
    
    core = _create_core(DEFAULT_LEVELS, CyOrderbookSortedness.UNKNOWN)
    core = _create_core(DEFAULT_LEVELS, CyOrderbookSortedness.ASCENDING)
    core = _create_core(DEFAULT_LEVELS, CyOrderbookSortedness.DESCENDING)
    core = _create_core(DEFAULT_LEVELS, CyOrderbookSortedness.BIDS_ASCENDING_ASKS_DESCENDING)
    core = _create_core(DEFAULT_LEVELS, CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING)


# -----------------------------------------------------------------------------
# 3.2 Snapshot Consumption tests
# -----------------------------------------------------------------------------

def test_core_snapshot_basic():
    """Test basic snapshot populates both sides."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    
    assert bids.num_levels == 3
    assert asks.num_levels == 3
    assert _entry_price(bids, 0) == 100.00  # Best bid
    assert _entry_price(asks, 0) == 100.01  # Best ask


def test_core_snapshot_replaces_existing():
    """Test second snapshot completely replaces first."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # New snapshot with different prices
    cdef double bid_prices[2]
    cdef double bid_sizes[2]
    cdef double ask_prices[2]
    cdef double ask_sizes[2]
    
    bid_prices[0] = 200.00; bid_prices[1] = 199.99
    bid_sizes[0] = 5.0; bid_sizes[1] = 6.0
    ask_prices[0] = 200.01; ask_prices[1] = 200.02
    ask_sizes[0] = 5.5; ask_sizes[1] = 6.5
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 2, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 2, TICK_SIZE, LOT_SIZE)
    
    core.consume_snapshot(asks, bids)
    
    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    
    assert bids_view.num_levels == 2
    assert asks_view.num_levels == 2
    assert _entry_price(bids_view, 0) == 200.00
    assert _entry_price(asks_view, 0) == 200.01
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_more_levels_than_max():
    """Test snapshot with more levels than max_levels truncates."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=64)

    cdef double bid_prices[80]
    cdef double bid_sizes[80]
    cdef double ask_prices[80]
    cdef double ask_sizes[80]

    for i in range(80):
        bid_prices[i] = 100.0 - i * 0.01
        bid_sizes[i] = 1.0
        ask_prices[i] = 100.01 + i * 0.01
        ask_sizes[i] = 1.0

    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 80, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 80, TICK_SIZE, LOT_SIZE)

    core.consume_snapshot(asks, bids)

    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()

    assert bids_view.num_levels == 64  # Truncated to max
    assert asks_view.num_levels == 64  # Truncated to max
    assert _entry_price(bids_view, 0) == 100.00  # Best bid preserved
    assert _entry_price(asks_view, 0) == 100.01  # Best ask preserved

    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_fewer_levels_than_max():
    """Test snapshot with fewer levels than max works."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=646)
    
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
    
    core.consume_snapshot(asks, bids)
    
    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    
    assert bids_view.num_levels == 2
    assert asks_view.num_levels == 2
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_single_level_each():
    """Test minimal single-level book."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 100.00
    bid_sizes[0] = 1.0
    ask_prices[0] = 100.01
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    
    core.consume_snapshot(asks, bids)
    
    assert _approx_eq(core.get_bbo_spread(), 0.01)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_sortedness_unknown():
    """Test UNKNOWN sortedness rejects unstable input order."""
    cdef CoreAdvancedOrderbook core = _create_core(
        DEFAULT_LEVELS,
        CyOrderbookSortedness.UNKNOWN,
        CyOrderbookSortedness.UNKNOWN,
    )
    
    # Provide unsorted data
    cdef double bid_prices[3]
    cdef double bid_sizes[3]
    cdef double ask_prices[3]
    cdef double ask_sizes[3]
    
    bid_prices[0] = 99.99; bid_prices[1] = 100.00; bid_prices[2] = 99.98  # Wrong order
    bid_sizes[0] = 1.0; bid_sizes[1] = 2.0; bid_sizes[2] = 3.0
    ask_prices[0] = 100.03; ask_prices[1] = 100.01; ask_prices[2] = 100.02  # Wrong order
    ask_sizes[0] = 1.0; ask_sizes[1] = 2.0; ask_sizes[2] = 3.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 3, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 3, TICK_SIZE, LOT_SIZE)
    
    try:
        core.consume_snapshot(asks, bids)
        assert False
    except ValueError:
        pass
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_populates_ticks_and_lots():
    """Snapshot normalization always computes internal entries."""
    cdef CoreAdvancedOrderbook core = _create_core()

    cdef OrderbookLevels bids = _alloc_levels(1)
    cdef OrderbookLevels asks = _alloc_levels(1)

    bids.levels[0] = create_orderbook_level(100.00, 1.0, 1)
    asks.levels[0] = create_orderbook_level(100.01, 1.0, 1)

    core.consume_snapshot(asks, bids)

    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    assert _entry_ticks(bids_view, 0) == 10000
    assert _entry_ticks(asks_view, 0) == 10001

    _free_levels(&bids)
    _free_levels(&asks)


def test_core_snapshot_overwrites_ticks_and_lots():
    """Second snapshot completely overwrites prior internal ticks, lots, and norders."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)

    cdef OrderbookLevels bids = _alloc_levels(1)
    cdef OrderbookLevels asks = _alloc_levels(1)

    bids.levels[0] = create_orderbook_level(250.50, 4.25, 11)
    asks.levels[0] = create_orderbook_level(250.75, 6.75, 13)

    core.consume_snapshot(asks, bids)

    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    assert bids_view.num_levels == 1
    assert asks_view.num_levels == 1
    assert _entry_ticks(bids_view, 0) == 25050
    assert c_ladder_at(bids_view, 0).lots == 4250
    assert c_ladder_at(bids_view, 0).norders == 11
    assert _entry_ticks(asks_view, 0) == 25075
    assert c_ladder_at(asks_view, 0).lots == 6750
    assert c_ladder_at(asks_view, 0).norders == 13

    _free_levels(&bids)
    _free_levels(&asks)


# -----------------------------------------------------------------------------
# 3.3 Delta Processing - Asks
# -----------------------------------------------------------------------------

def test_core_delta_ask_consume_bbo_size():
    """Test updating BBO ask size with matching ticks."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Update BBO ask (100.01) with new size
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.01
    ask_sizes[0] = 5.0  # New size
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert _entry_size(asks, 0) == 5.0
    assert _entry_price(asks, 0) == 100.01  # Price unchanged
    
    _free_levels(&delta_asks)


def test_core_delta_ask_delete_bbo():
    """Test deleting BBO ask with lots=0."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Delete BBO ask (100.01)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.01
    ask_sizes[0] = 0.0  # Delete marker
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 2
    assert _entry_price(asks, 0) == 100.02  # New BBO
    
    _free_levels(&delta_asks)


def test_core_delta_ask_insert_new_bbo():
    """Test inserting new BBO ask with lower tick inside the spread."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    # Insert new BBO at 100.02 (between best bid 100.00 and old best ask 100.03)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.02
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert asks.num_levels == 4
    assert _entry_ticks(asks, 0) == 10002
    assert _entry_size(asks, 0) == 1.0
    assert _entry_ticks(asks, 1) == 10003
    assert bids.num_levels == 3
    assert _entry_ticks(bids, 0) == 10000
    
    _free_levels(&delta_asks)


def test_core_delta_ask_insert_new_bbo_removes_overlapping_bids():
    """Test new ask that crosses existing bids removes them."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Initial: best bid = 100.00, best ask = 100.01
    # Insert ask at 99.99 (crosses bids 100.00 and 99.99)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 99.99  # Below best bid
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    
    assert asks.num_levels == 4
    assert _entry_ticks(asks, 0) == 9999
    assert bids.num_levels == 1
    assert _entry_ticks(bids, 0) == 9998
    
    _free_levels(&delta_asks)


def test_core_delta_ask_insert_middle():
    """Test inserting ask into a tick gap between existing levels."""
    cdef CoreAdvancedOrderbook core = _create_core()
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double snap_ask_prices[3]
    cdef double snap_ask_sizes[3]
    bid_prices[0] = 100.00; bid_sizes[0] = 1.0
    snap_ask_prices[0] = 100.01; snap_ask_sizes[0] = 1.5
    snap_ask_prices[1] = 100.03; snap_ask_sizes[1] = 2.5
    snap_ask_prices[2] = 100.05; snap_ask_sizes[2] = 3.5

    cdef OrderbookLevels snap_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels snap_asks = _make_levels(snap_ask_prices, snap_ask_sizes, 3, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(snap_asks, snap_bids)
    _free_levels(&snap_bids)
    _free_levels(&snap_asks)

    # Insert at 100.02 (between 100.01 and 100.03)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.02
    ask_sizes[0] = 0.5
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 4
    assert _entry_ticks(asks, 0) == 10001
    assert _entry_ticks(asks, 1) == 10002
    assert _approx_eq(_entry_size(asks, 1), 0.5)
    assert _entry_ticks(asks, 2) == 10003
    assert _entry_ticks(asks, 3) == 10005
    
    _free_levels(&delta_asks)


def test_core_delta_ask_update_middle():
    """Test updating non-BBO ask level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Update second level (100.02)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.02
    ask_sizes[0] = 10.0  # New size
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert _entry_price(asks, 1) == 100.02
    assert _entry_size(asks, 1) == 10.0
    
    _free_levels(&delta_asks)


def test_core_delta_ask_delete_middle():
    """Test deleting non-BBO ask level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Delete second level (100.02)
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.02
    ask_sizes[0] = 0.0  # Delete
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 2
    assert _entry_price(asks, 0) == 100.01
    assert _entry_price(asks, 1) == 100.03  # 100.02 removed
    
    _free_levels(&delta_asks)


def test_core_delta_ask_beyond_worst_full_book():
    """Test ask beyond worst price when book is full is ignored."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=64)

    # Fill to capacity with 64 levels each side
    cdef double bid_prices[64]
    cdef double bid_sizes[64]
    cdef double ask_prices[64]
    cdef double ask_sizes[64]

    for i in range(64):
        bid_prices[i] = 100.0 - i * 0.01
        bid_sizes[i] = 1.0
        ask_prices[i] = 100.01 + i * 0.01
        ask_sizes[i] = 1.0

    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 64, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks_snap = _make_levels(ask_prices, ask_sizes, 64, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks_snap, bids)

    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    assert asks_view.num_levels == 64  # Full

    # Try to insert beyond worst ask (100.64)
    cdef double delta_ask_prices[1]
    cdef double delta_ask_sizes[1]
    delta_ask_prices[0] = 100.80  # Beyond worst
    delta_ask_sizes[0] = 1.0

    cdef OrderbookLevels delta_asks = _make_levels(
        delta_ask_prices,
        delta_ask_sizes,
        1,
        TICK_SIZE,
        LOT_SIZE,
    )
    cdef OrderbookLevels delta_bids = _empty_levels()

    core.consume_deltas(delta_asks, delta_bids)

    asks_view = core.get_asks_data()
    assert asks_view.num_levels == 64  # Still 64
    assert _approx_eq(_entry_price(asks_view, 63), 100.64)  # Still worst ask

    _free_levels(&bids)
    _free_levels(&asks_snap)
    _free_levels(&delta_asks)


def test_core_delta_ask_delete_nonexistent():
    """Test deleting nonexistent ask is no-op."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef u64 initial_count = asks.num_levels
    
    # Try to delete nonexistent level
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.05  # Doesn't exist
    ask_sizes[0] = 0.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    asks = core.get_asks_data()
    assert asks.num_levels == initial_count  # Unchanged
    
    _free_levels(&delta_asks)


def test_core_delta_ask_multiple_sequential():
    """Test processing multiple ask deltas (insert, delete, update) in one batch."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    # Multiple deltas: insert new BBO 100.02, delete old BBO 100.03, update 100.04
    cdef double ask_prices[3]
    cdef double ask_sizes[3]
    ask_prices[0] = 100.02; ask_sizes[0] = 1.0  # New BBO
    ask_prices[1] = 100.03; ask_sizes[1] = 0.0  # Delete old BBO
    ask_prices[2] = 100.04; ask_sizes[2] = 5.0  # Update
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 3, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 3
    assert _entry_ticks(asks, 0) == 10002
    assert _approx_eq(_entry_size(asks, 0), 1.0)
    assert _entry_ticks(asks, 1) == 10004
    assert _approx_eq(_entry_size(asks, 1), 5.0)
    assert _entry_ticks(asks, 2) == 10005
    assert _approx_eq(_entry_size(asks, 2), 3.5)
    
    _free_levels(&delta_asks)


# -----------------------------------------------------------------------------
# 3.4 Delta Processing - Bids
# -----------------------------------------------------------------------------

def test_core_delta_bid_consume_bbo_size():
    """Test updating BBO bid size."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 100.00
    bid_sizes[0] = 5.0
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert _entry_size(bids, 0) == 5.0
    
    _free_levels(&delta_bids)


def test_core_delta_bid_delete_bbo():
    """Test deleting BBO bid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 100.00
    bid_sizes[0] = 0.0
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert bids.num_levels == 2
    assert _approx_eq(_entry_price(bids, 0), 99.99)  # New BBO
    
    _free_levels(&delta_bids)


def test_core_delta_bid_insert_new_bbo():
    """Test inserting new BBO bid with higher tick inside the spread."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 100.01  # Higher than 100.00, below ask 100.03
    bid_sizes[0] = 1.5
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert bids.num_levels == 4
    assert _entry_ticks(bids, 0) == 10001
    assert _approx_eq(_entry_size(bids, 0), 1.5)
    assert _entry_ticks(bids, 1) == 10000
    assert asks.num_levels == 3
    
    _free_levels(&delta_bids)


def test_core_delta_bid_insert_new_bbo_removes_overlapping_asks():
    """Test new bid that crosses existing asks removes them."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Insert bid at 100.02 (above best ask 100.01 and equal to 100.02)
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 100.02
    bid_sizes[0] = 1.0
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    
    assert bids.num_levels == 4
    assert _entry_ticks(bids, 0) == 10002
    assert asks.num_levels == 1
    assert _entry_ticks(asks, 0) == 10003
    
    _free_levels(&delta_bids)


def test_core_delta_bid_update_middle():
    """Test updating non-BBO bid level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 99.99
    bid_sizes[0] = 10.0
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert _entry_size(bids, 1) == 10.0
    
    _free_levels(&delta_bids)


def test_core_delta_bid_delete_middle():
    """Test deleting non-BBO bid level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    bid_prices[0] = 99.99
    bid_sizes[0] = 0.0
    
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_asks = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert bids.num_levels == 2
    assert _entry_price(bids, 1) == 99.98
    
    _free_levels(&delta_bids)


# -----------------------------------------------------------------------------
# 3.5 Combined Delta Scenarios
# -----------------------------------------------------------------------------

def test_core_delta_both_sides():
    """Test deltas on both sides simultaneously."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    
    ask_prices[0] = 100.01; ask_sizes[0] = 5.0
    bid_prices[0] = 100.00; bid_sizes[0] = 5.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    
    assert _entry_size(asks, 0) == 5.0
    assert _entry_size(bids, 0) == 5.0
    
    _free_levels(&delta_asks)
    _free_levels(&delta_bids)


def test_core_delta_empty_arrays():
    """Test empty delta arrays are no-op."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* asks_before = core.get_asks_data()
    cdef u64 ask_count = asks_before.num_levels
    
    cdef OrderbookLevels delta_asks = _empty_levels()
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks_after = core.get_asks_data()
    assert asks_after.num_levels == ask_count


def test_core_delta_on_empty_book():
    """Test deltas on uninitialized book return early without populating either side."""
    cdef CoreAdvancedOrderbook core = _create_core()
    # Don't populate - book is uninitialized
    
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.01
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    assert core.get_asks_data().num_levels == 0
    assert core.get_bids_data().num_levels == 0
    _free_levels(&delta_asks)


def test_core_delta_deplete_entire_side():
    """Test deleting all levels on ask side empties the side completely."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* asks_before = core.get_asks_data()
    assert asks_before.num_levels == 3
    
    # Delete all three asks
    cdef double ask_prices[3]
    cdef double ask_sizes[3]
    ask_prices[0] = 100.01; ask_sizes[0] = 0.0
    ask_prices[1] = 100.02; ask_sizes[1] = 0.0
    ask_prices[2] = 100.03; ask_sizes[2] = 0.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 3, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert asks.num_levels == 0
    assert bids.num_levels == 3
    cdef bint raised = False
    try:
        core.get_mid_price()
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError when ask side is depleted"
    
    _free_levels(&delta_asks)


# -----------------------------------------------------------------------------
# 3.6 BBO Operations
# -----------------------------------------------------------------------------

def test_core_bbo_update_same_tick():
    """Test updating BBO with same tick changes size/norders."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLevel new_ask = _make_raw_level(
        100.01, 5.0, TICK_SIZE, LOT_SIZE, 10
    )
    cdef OrderbookLevel new_bid = _make_raw_level(
        100.00, 5.0, TICK_SIZE, LOT_SIZE, 10
    )
    
    core.consume_bbo(new_ask, new_bid)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    
    assert _entry_size(asks, 0) == 5.0
    assert _entry_size(bids, 0) == 5.0


def test_core_bbo_replaces_all_levels_better_than_quote():
    """A BBO outside the snapshot replaces all obsolete prices and metadata."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    core.consume_bbo_values(100.04, 8.0, 99.97, 7.0, 17, 19)

    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert asks.num_levels == 1
    assert bids.num_levels == 1
    assert _entry_ticks(asks, 0) == 10004
    assert _entry_ticks(bids, 0) == 9997
    assert c_ladder_at(asks, 0).lots == 8000
    assert c_ladder_at(bids, 0).lots == 7000
    assert c_ladder_at(asks, 0).norders == 17
    assert c_ladder_at(bids, 0).norders == 19


def test_core_bbo_prunes_wrapped_ladders_and_preserves_deeper_levels():
    """Moving away from a wrapped top retains depth and overwrites the new touch."""
    cdef CoreAdvancedOrderbook core
    cdef OrderbookLadderData* asks
    cdef OrderbookLadderData* bids
    cdef u64 capacity

    for capacity in (4, 7):
        core = _create_core(num_levels=capacity)
        _populate_wide_spread_book(core)
        # Both insertions wrap the head from slot zero to the final slot.
        core.consume_bbo_values(100.02, 6.0, 100.01, 5.0, 13, 11)
        core.consume_bbo_values(100.04, 8.0, 99.99, 7.0, 17, 19)

        asks = core.get_asks_data()
        bids = core.get_bids_data()
        assert asks.num_levels == 2
        assert bids.num_levels == 2
        assert _entry_ticks(asks, 0) == 10004
        assert _entry_ticks(asks, 1) == 10005
        assert _entry_ticks(bids, 0) == 9999
        assert _entry_ticks(bids, 1) == 9998
        assert c_ladder_at(asks, 0).lots == 8000
        assert c_ladder_at(bids, 0).lots == 7000
        assert c_ladder_at(asks, 0).norders == 17
        assert c_ladder_at(bids, 0).norders == 19
        assert _entry_size(asks, 1) == 3.5
        assert _entry_size(bids, 1) == 3.0


def test_core_bbo_delete_matching():
    """Test deleting BBO with lots=0."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Delete BBO ask
    cdef OrderbookLevel del_ask = _make_raw_level(
        100.01, 0.0, TICK_SIZE, LOT_SIZE, 0
    )
    cdef OrderbookLevel same_bid = _make_raw_level(
        100.00, 1.0, TICK_SIZE, LOT_SIZE, 1
    )
    
    core.consume_bbo(del_ask, same_bid)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 2
    assert _entry_price(asks, 0) == 100.02


def test_core_bbo_insert_tighter_ask():
    """Test inserting tighter (better) ask."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    cdef OrderbookLevel tighter_ask = _make_raw_level(
        100.02, 4.0, TICK_SIZE, LOT_SIZE, 3  # Better than 100.03
    )
    cdef OrderbookLevel same_bid = _make_raw_level(
        100.00, 1.0, TICK_SIZE, LOT_SIZE, 1
    )
    
    core.consume_bbo(tighter_ask, same_bid)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 4
    assert _entry_ticks(asks, 0) == 10002
    assert _approx_eq(_entry_size(asks, 0), 4.0)
    assert c_ladder_at(asks, 0).norders == 3
    assert _entry_ticks(asks, 1) == 10003


def test_core_bbo_insert_tighter_bid():
    """Test inserting tighter (better) bid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    cdef OrderbookLevel same_ask = _make_raw_level(
        100.03, 1.5, TICK_SIZE, LOT_SIZE, 1
    )
    cdef OrderbookLevel tighter_bid = _make_raw_level(
        100.01, 4.0, TICK_SIZE, LOT_SIZE, 3  # Better than 100.00
    )
    
    core.consume_bbo(same_ask, tighter_bid)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert bids.num_levels == 4
    assert _entry_ticks(bids, 0) == 10001
    assert _approx_eq(_entry_size(bids, 0), 4.0)
    assert c_ladder_at(bids, 0).norders == 3
    assert _entry_ticks(bids, 1) == 10000


def test_core_bbo_crossed_input_raises():
    """Test crossed BBO input is rejected before mutating the book."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Bid at 100.02 crosses ask at 100.01
    cdef OrderbookLevel same_ask = _make_raw_level(
        100.01, 9.0, TICK_SIZE, LOT_SIZE, 9
    )
    cdef OrderbookLevel crossing_bid = _make_raw_level(
        100.02, 8.0, TICK_SIZE, LOT_SIZE, 8
    )

    try:
        core.consume_bbo(same_ask, crossing_bid)
        assert False, "Expected ValueError"
    except ValueError:
        pass

    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert asks.num_levels == 3
    assert bids.num_levels == 3
    assert _entry_ticks(asks, 0) == 10001
    assert _approx_eq(_entry_size(asks, 0), 1.5)
    assert _entry_ticks(bids, 0) == 10000
    assert _approx_eq(_entry_size(bids, 0), 1.0)


def test_core_bbo_on_empty_book():
    """Test BBO on empty book populates both sides and initializes the book."""
    cdef CoreAdvancedOrderbook core = _create_core()
    # Don't populate
    
    cdef OrderbookLevel ask = _make_raw_level(
        100.01, 2.5, TICK_SIZE, LOT_SIZE, 3
    )
    cdef OrderbookLevel bid = _make_raw_level(
        100.00, 1.5, TICK_SIZE, LOT_SIZE, 2
    )
    
    core.consume_bbo(ask, bid)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert bids.num_levels == 1
    assert asks.num_levels == 1
    assert _entry_ticks(bids, 0) == 10000
    assert _approx_eq(_entry_size(bids, 0), 1.5)
    assert c_ladder_at(bids, 0).norders == 2
    assert _entry_ticks(asks, 0) == 10001
    assert _approx_eq(_entry_size(asks, 0), 2.5)
    assert c_ladder_at(asks, 0).norders == 3
    assert _approx_eq(core.get_mid_price(), 100.00)


def test_core_bbo_populates_ticks_and_lots():
    """BBO ingestion always derives internal entries from raw values."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)

    cdef OrderbookLevel ask = create_orderbook_level(100.01, 2.0, 1)
    cdef OrderbookLevel bid = create_orderbook_level(100.00, 2.0, 1)
    core.consume_bbo(ask, bid)

    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert _entry_ticks(asks, 0) == 10001
    assert _entry_ticks(bids, 0) == 10000


# -----------------------------------------------------------------------------
# 3.7 Price Calculations
# -----------------------------------------------------------------------------

# Mid Price tests

def test_core_mid_price_standard():
    """Test mid price calculation."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double mid = core.get_mid_price()
    # (100.00 + 100.01) / 2 = 100.005
    assert _approx_eq(mid, 100.00)  # Integer tick arithmetic: (10000 + 10001) // 2 * 0.01


def test_core_mid_price_1_tick_spread():
    """Test mid price with minimal 1-tick spread."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 100.00
    bid_sizes[0] = 1.0
    ask_prices[0] = 100.01
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks, bids)
    
    cdef double mid = core.get_mid_price()
    assert _approx_eq(mid, 100.00)  # Integer tick arithmetic: (10000 + 10001) // 2 * 0.01
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_mid_price_wide_spread():
    """Test mid price with wide spread."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 99.00
    bid_sizes[0] = 1.0
    ask_prices[0] = 101.00
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks, bids)
    
    cdef double mid = core.get_mid_price()
    assert _approx_eq(mid, 100.00)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_mid_price_empty_raises():
    """Test mid price on empty book raises RuntimeError."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.get_mid_price()
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


# BBO Spread tests

def test_core_spread_1_tick():
    """Test spread of exactly 1 tick."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double spread = core.get_bbo_spread()
    assert _approx_eq(spread, 0.01)


def test_core_spread_multi_tick():
    """Test spread of multiple ticks."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 100.00
    bid_sizes[0] = 1.0
    ask_prices[0] = 100.05  # 5 ticks
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks, bids)
    
    cdef double spread = core.get_bbo_spread()
    assert _approx_eq(spread, 0.05)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_spread_empty_raises():
    """Test spread on empty book raises."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.get_bbo_spread()
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


# WMID tests

def test_core_wmid_equal_volumes():
    """Test WMID with equal volumes equals mid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 100.00
    bid_sizes[0] = 1.0  # Equal
    ask_prices[0] = 100.01
    ask_sizes[0] = 1.0  # Equal
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks, bids)
    
    cdef double wmid = core.get_wmid_price()
    cdef double mid = core.get_mid_price()
    assert _approx_eq(wmid, mid)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_wmid_bid_heavy():
    """Test WMID skews toward bid when bid-heavy."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    # Use wider spread so integer tick truncation doesn't mask the skew
    bid_prices[0] = 100.00
    bid_sizes[0] = 10.0  # Heavy
    ask_prices[0] = 100.10
    ask_sizes[0] = 1.0   # Light
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks, bids)
    
    cdef double wmid = core.get_wmid_price()
    cdef double mid = core.get_mid_price()
    # (10000 * 10000 + 10010 * 1000) // 11000 = 10000 -> 100.00 < mid (100.05)
    assert _approx_eq(wmid, 100.00)
    assert wmid < mid
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_wmid_empty_raises():
    """Test WMID on empty book raises."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.get_wmid_price()
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


# Volume-Weighted Mid Price tests

def test_core_vwmp_zero_size():
    """Test VWMP with zero size returns mid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double vwmp = core.get_volume_weighted_mid_price(0.0, True)
    cdef double mid = core.get_mid_price()
    assert _approx_eq(vwmp, mid)


def test_core_vwmp_negative_size():
    """Test VWMP with negative size returns mid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double vwmp = core.get_volume_weighted_mid_price(-1.0, True)
    cdef double mid = core.get_mid_price()
    assert _approx_eq(vwmp, mid)


def test_core_vwmp_small_size():
    """Test VWMP with small size fills within BBO."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double vwmp = core.get_volume_weighted_mid_price(0.5, True)
    # Buy VWAP 100.01 and sell VWAP 100.00 -> midpoint 100.005
    assert _approx_eq(vwmp, 100.005)


def test_core_vwmp_exceeds_liquidity():
    """Test VWMP with huge size returns positive infinity."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double vwmp = core.get_volume_weighted_mid_price(1e9, True)
    assert isinf(vwmp) and vwmp > 0.0


def test_core_raw_snapshot_and_deltas_resolve_duplicate_ticks():
    """Raw Cython entry points retain final quantities before reversing input."""
    cdef CoreAdvancedOrderbook core = CoreAdvancedOrderbook(
        1.0, 1.0, 16,
        CyOrderbookSortedness.DESCENDING,
        CyOrderbookSortedness.DESCENDING,
    )
    cdef OrderbookLevels asks = _alloc_levels(5)
    cdef OrderbookLevels bids = _alloc_levels(3)
    cdef OrderbookLadderData* ask_data
    cdef OrderbookLadderData* bid_data
    try:
        asks.levels[0] = create_orderbook_level(120.0, 5.0, 5)
        asks.levels[1] = create_orderbook_level(110.0, 4.0, 4)
        asks.levels[2] = create_orderbook_level(110.2, 0.0, 0)
        asks.levels[3] = create_orderbook_level(100.2, 2.0, 2)
        asks.levels[4] = create_orderbook_level(100.1, 7.0, 7)
        bids.levels[0] = create_orderbook_level(99.0, 2.0, 2)
        bids.levels[1] = create_orderbook_level(99.2, 6.0, 6)
        bids.levels[2] = create_orderbook_level(90.0, 3.0, 3)
        core.consume_snapshot(asks, bids)
        ask_data = core.get_asks_data()
        bid_data = core.get_bids_data()
        assert ask_data.num_levels == 2
        assert c_ladder_at(ask_data, 0).ticks == 100
        assert c_ladder_at(ask_data, 0).lots == 7
        assert c_ladder_at(ask_data, 0).norders == 7
        assert c_ladder_at(ask_data, 1).ticks == 120
        assert bid_data.num_levels == 2
        assert c_ladder_at(bid_data, 0).lots == 6

        # The small path must delete the final zero at a duplicated tick.
        asks.num_levels = 2
        bids.num_levels = 0
        asks.levels[0] = create_orderbook_level(100.0, 9.0, 9)
        asks.levels[1] = create_orderbook_level(100.1, 0.0, 0)
        core.consume_deltas(asks, bids)
        assert ask_data.num_levels == 1
        assert c_ladder_at(ask_data, 0).ticks == 120
    finally:
        _free_levels(&asks)
        _free_levels(&bids)


def test_core_rejected_snapshot_does_not_commit_inferred_order():
    """A rejected first snapshot must not constrain the next valid snapshot."""
    cdef CoreAdvancedOrderbook core = _create_core()
    cdef OrderbookLevels asks = _alloc_levels(2)
    cdef OrderbookLevels bids = _alloc_levels(2)
    cdef bint raised = False
    try:
        asks.levels[0] = create_orderbook_level(100.0, 1.0, 1)
        asks.levels[1] = create_orderbook_level(110.0, 1.0, 1)
        bids.levels[0] = create_orderbook_level(120.0, 1.0, 1)
        bids.levels[1] = create_orderbook_level(130.0, 1.0, 1)
        try:
            core.consume_snapshot(asks, bids)
        except ValueError:
            raised = True
        assert raised
        assert core.get_asks_data().num_levels == 0
        assert core.get_bids_data().num_levels == 0

        asks.levels[0] = create_orderbook_level(110.0, 1.0, 1)
        asks.levels[1] = create_orderbook_level(100.0, 1.0, 1)
        bids.levels[0] = create_orderbook_level(90.0, 1.0, 1)
        bids.levels[1] = create_orderbook_level(80.0, 1.0, 1)
        core.consume_snapshot(asks, bids)
        assert c_ladder_at(core.get_asks_data(), 0).ticks == 10000
        assert c_ladder_at(core.get_asks_data(), 1).ticks == 11000
        assert c_ladder_at(core.get_bids_data(), 0).ticks == 9000
    finally:
        _free_levels(&asks)
        _free_levels(&bids)


def test_core_execution_vwap_uses_partial_final_fill():
    """Execution VWAP uses every fill; marginal prices previously returned 95."""
    cdef CoreAdvancedOrderbook core = CoreAdvancedOrderbook(
        1.0, 1.0, 16,
        CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING,
        CyOrderbookSortedness.BIDS_DESCENDING_ASKS_ASCENDING,
    )
    cdef OrderbookLevels asks = _alloc_levels(2)
    cdef OrderbookLevels bids = _alloc_levels(2)
    try:
        asks.levels[0] = create_orderbook_level(100.0, 1.0, 1)
        asks.levels[1] = create_orderbook_level(110.0, 9.0, 1)
        bids.levels[0] = create_orderbook_level(99.0, 5.0, 1)
        bids.levels[1] = create_orderbook_level(80.0, 5.0, 1)
        core.consume_snapshot(asks, bids)
        # Buy VWAP 109 and sell VWAP 89.5 give 99.25 without tick flooring.
        assert _approx_eq(core.get_volume_weighted_mid_price(10.0, True), 99.25)
        assert _approx_eq(core.get_volume_weighted_mid_price(2.5, True), 102.5)
        assert _approx_eq(core.get_volume_weighted_mid_price(247.5, False), 102.5)
        assert isinf(core.get_volume_weighted_mid_price(10.5, True))
    finally:
        _free_levels(&asks)
        _free_levels(&bids)


# Price Impact tests

def test_core_impact_zero_size():
    """Test price impact with zero size returns 0."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double impact = core.get_price_impact(0.0, True, True)
    assert impact == 0.0


def test_core_impact_negative_size():
    """Test price impact with negative size returns 0."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double impact = core.get_price_impact(-1.0, True, True)
    assert impact == 0.0


def test_core_impact_buy_single_level():
    """Test buy impact within single level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # BBO ask has 1.5 size, buy 0.5 - stays within first level
    cdef double impact = core.get_price_impact(0.5, True, True)
    assert _approx_eq(impact, 0.0)


def test_core_impact_sell_single_level():
    """Test sell impact within single level."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # BBO bid has 1.0 size, sell 0.5 - stays within first level
    cdef double impact = core.get_price_impact(0.5, False, True)
    assert _approx_eq(impact, 0.0)


def test_core_impact_buy_multi_level():
    """Test buy impact sweeping multiple levels."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Buy 3.0: exceeds BBO ask size (1.5), sweeps to 100.02
    cdef double impact = core.get_price_impact(3.0, True, True)
    assert _approx_eq(impact, 0.01)


def test_core_impact_exceeds_liquidity():
    """Test impact exceeding liquidity returns positive infinity."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef double impact = core.get_price_impact(1e9, True, True)
    assert isinf(impact) and impact > 0.0


def test_core_impact_empty_raises():
    """Test impact on empty book raises."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.get_price_impact(1.0, True, True)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


# -----------------------------------------------------------------------------
# 3.8 Crossing and Change Detection
# -----------------------------------------------------------------------------

def test_core_is_crossed_no_cross():
    """Test no crossing detected."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Other bid < my ask, other ask > my bid
    cdef bint crossed = core.is_bbo_crossed(99.99, 100.02)
    assert crossed == False


def test_core_is_crossed_bid_crosses_ask():
    """Test bid crossing my ask."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Other bid >= my ask (100.01)
    cdef bint crossed = core.is_bbo_crossed(100.02, 100.05)
    assert crossed == True


def test_core_is_crossed_ask_crosses_bid():
    """Test ask crossing my bid."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    # Other ask <= my bid (100.00)
    cdef bint crossed = core.is_bbo_crossed(99.95, 99.99)
    assert crossed == True


def test_core_is_crossed_equal_touch_prices():
    """Test equality at either touch does not strictly cross."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)

    assert core.is_bbo_crossed(100.01, 100.05) == False
    assert core.is_bbo_crossed(99.95, 100.00) == False


def test_core_is_crossed_empty_raises():
    """Test crossing check on empty raises."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.is_bbo_crossed(100.0, 100.01)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


def test_core_bbo_change_no_change():
    """Test no change when prices match."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef bint changed = core.does_bbo_price_change(100.00, 100.01)
    assert changed == False


def test_core_bbo_change_bid_differs():
    """Test change when bid differs."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef bint changed = core.does_bbo_price_change(99.99, 100.01)
    assert changed == True


def test_core_bbo_change_ask_differs():
    """Test change when ask differs."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef bint changed = core.does_bbo_price_change(100.00, 100.02)
    assert changed == True


def test_core_bbo_change_both_differ():
    """Test change when both differ."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef bint changed = core.does_bbo_price_change(99.99, 100.02)
    assert changed == True


def test_core_bbo_change_empty_raises():
    """Test change check on empty raises."""
    cdef CoreAdvancedOrderbook core = _create_core()
    
    try:
        core.does_bbo_price_change(100.0, 100.01)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


# -----------------------------------------------------------------------------
# 3.9 State Management
# -----------------------------------------------------------------------------

def test_core_clear():
    """Test clear empties both sides."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    core.clear()
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    
    assert bids.num_levels == 0
    assert asks.num_levels == 0


def test_core_operations_after_clear_raise():
    """Test operations fail after clear."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    core.clear()
    
    try:
        core.get_mid_price()
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass


def test_core_repopulate_after_clear():
    """Test repopulating after clear works."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    core.clear()
    _populate_standard_book(core)
    
    cdef double mid = core.get_mid_price()
    assert _approx_eq(mid, 100.00)  # Integer tick arithmetic: (10000 + 10001) // 2 * 0.01


def test_core_view_accessors():
    """Test view accessors return valid pointers."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* bids = core.get_bids_data()
    cdef OrderbookLadderData* asks = core.get_asks_data()
    
    assert bids != NULL
    assert asks != NULL
    assert bids.num_levels == 3
    assert asks.num_levels == 3


def test_core_views_reflect_mutations():
    """Test views reflect ladder mutations."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_standard_book(core)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    assert asks.num_levels == 3
    
    # Delete BBO ask
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    ask_prices[0] = 100.01
    ask_sizes[0] = 0.0
    
    cdef OrderbookLevels delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels delta_bids = _empty_levels()
    
    core.consume_deltas(delta_asks, delta_bids)
    
    asks = core.get_asks_data()
    assert asks.num_levels == 2
    
    _free_levels(&delta_asks)


# -----------------------------------------------------------------------------
# 3.10 Tail Cases and Stress
# -----------------------------------------------------------------------------

def test_core_rapid_insert_delete():
    """Test rapid insert/delete cycles at BBO."""
    cdef CoreAdvancedOrderbook core = _create_core()
    _populate_wide_spread_book(core)
    
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    cdef OrderbookLevels delta_asks
    cdef OrderbookLevels delta_bids = _empty_levels()
    cdef u64 i
    
    for i in range(100):
        # Insert new BBO inside the spread
        ask_prices[0] = 100.02
        ask_sizes[0] = 1.0
        delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
        core.consume_deltas(delta_asks, delta_bids)
        _free_levels(&delta_asks)
        
        # Delete it
        ask_sizes[0] = 0.0
        delta_asks = _make_levels(ask_prices, ask_sizes, 1, TICK_SIZE, LOT_SIZE)
        core.consume_deltas(delta_asks, delta_bids)
        _free_levels(&delta_asks)
    
    cdef OrderbookLadderData* asks = core.get_asks_data()
    cdef OrderbookLadderData* bids = core.get_bids_data()
    assert asks.num_levels == 3
    assert bids.num_levels == 3
    assert _entry_ticks(asks, 0) == 10003
    assert _entry_ticks(bids, 0) == 10000


def test_core_fill_to_max_then_insert():
    """Test inserting a better level into a full book evicts the worst level."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=64)

    # Fill to capacity with 64 levels each side: bids 99.99..99.36, asks 100.02..100.65
    cdef double bid_prices[64]
    cdef double bid_sizes[64]
    cdef double ask_prices[64]
    cdef double ask_sizes[64]

    for i in range(64):
        bid_prices[i] = (9999 - i) / 100.0
        bid_sizes[i] = 1.0
        ask_prices[i] = (10002 + i) / 100.0
        ask_sizes[i] = 1.0

    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 64, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks_snap = _make_levels(ask_prices, ask_sizes, 64, TICK_SIZE, LOT_SIZE)
    core.consume_snapshot(asks_snap, bids)

    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    assert asks_view.num_levels == 64
    assert _entry_ticks(asks_view, 0) == 10002
    assert _entry_ticks(asks_view, 63) == 10065

    # Insert a better ask at 100.01 (evicts worst ask 100.65)
    cdef double delta_ask_prices[1]
    cdef double delta_ask_sizes[1]
    delta_ask_prices[0] = 100.01
    delta_ask_sizes[0] = 2.0

    cdef OrderbookLevels delta_asks = _make_levels(
        delta_ask_prices,
        delta_ask_sizes,
        1,
        TICK_SIZE,
        LOT_SIZE,
    )
    cdef OrderbookLevels delta_bids = _empty_levels()

    core.consume_deltas(delta_asks, delta_bids)

    asks_view = core.get_asks_data()
    assert asks_view.num_levels == 64
    assert _entry_ticks(asks_view, 0) == 10001
    assert _approx_eq(_entry_size(asks_view, 0), 2.0)
    assert _entry_ticks(asks_view, 1) == 10002
    assert _entry_ticks(asks_view, 63) == 10064

    _free_levels(&bids)
    _free_levels(&asks_snap)
    _free_levels(&delta_asks)


def test_core_empty_full_empty_cycle():
    """Test full lifecycle: empty -> full -> empty."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=64)
    
    # Empty
    assert core.get_bids_data().num_levels == 0
    
    # Fill
    _populate_standard_book(core)
    assert core.get_bids_data().num_levels == 3
    
    # Empty again
    core.clear()
    assert core.get_bids_data().num_levels == 0
    
    # Fill again
    _populate_standard_book(core)
    assert core.get_bids_data().num_levels == 3


def test_core_very_small_tick_size():
    """Test with very small tick size."""
    cdef CoreAdvancedOrderbook core = CoreAdvancedOrderbook(
        tick_size=1e-8,
        lot_size=0.001,
        num_levels=646,
        delta_sortedness=CyOrderbookSortedness.UNKNOWN,
        snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
    )
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 0.00012345
    bid_sizes[0] = 1.0
    ask_prices[0] = 0.00012346
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, 1e-8, 0.001)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, 1e-8, 0.001)
    
    core.consume_snapshot(asks, bids)
    
    cdef double spread = core.get_bbo_spread()
    assert _approx_eq(spread, 1e-8, tol=1e-15)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_very_large_tick_size():
    """Test with very large tick size."""
    cdef CoreAdvancedOrderbook core = CoreAdvancedOrderbook(
        tick_size=1000.0,
        lot_size=0.001,
        num_levels=646,
        delta_sortedness=CyOrderbookSortedness.UNKNOWN,
        snapshot_sortedness=CyOrderbookSortedness.UNKNOWN,
    )
    
    cdef double bid_prices[1]
    cdef double bid_sizes[1]
    cdef double ask_prices[1]
    cdef double ask_sizes[1]
    
    bid_prices[0] = 50000.0
    bid_sizes[0] = 1.0
    ask_prices[0] = 51000.0
    ask_sizes[0] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 1, 1000.0, 0.001)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 1, 1000.0, 0.001)
    
    core.consume_snapshot(asks, bids)
    
    cdef double spread = core.get_bbo_spread()
    assert _approx_eq(spread, 1000.0)
    
    _free_levels(&bids)
    _free_levels(&asks)


def test_core_asymmetric_depths():
    """Test asymmetric book depths."""
    cdef CoreAdvancedOrderbook core = _create_core(num_levels=64)
    
    cdef double bid_prices[5]
    cdef double bid_sizes[5]
    cdef double ask_prices[2]
    cdef double ask_sizes[2]
    
    # 5 bids
    for i in range(5):
        bid_prices[i] = 100.0 - i * 0.01
        bid_sizes[i] = 1.0
    
    # Only 2 asks
    ask_prices[0] = 100.01
    ask_prices[1] = 100.02
    ask_sizes[0] = 1.0
    ask_sizes[1] = 1.0
    
    cdef OrderbookLevels bids = _make_levels(bid_prices, bid_sizes, 5, TICK_SIZE, LOT_SIZE)
    cdef OrderbookLevels asks = _make_levels(ask_prices, ask_sizes, 2, TICK_SIZE, LOT_SIZE)
    
    core.consume_snapshot(asks, bids)
    
    cdef OrderbookLadderData* bids_view = core.get_bids_data()
    cdef OrderbookLadderData* asks_view = core.get_asks_data()
    
    assert bids_view.num_levels == 5
    assert asks_view.num_levels == 2
    
    _free_levels(&bids)
    _free_levels(&asks)


# =============================================================================
