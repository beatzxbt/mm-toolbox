"""
Rounding utilities for prices and sizes in financial markets.

Provides configurable rounding of prices and sizes to tick and lot size
multiples. Supports both scalar and NumPy array operations with
bid/ask/size-specific rounding directions.
"""
import msgspec
import math
import numpy as np
cimport numpy as cnp
from numpy cimport (
    ndarray as cndarray,
    PyArray_EMPTY as cPyArray_EMPTY,
)
from libc.math cimport ceil, floor, fabs, isfinite
from libc.stdio cimport snprintf
from libc.stdlib cimport strtod


def _power10_exponent(object value, str field):
    """Validate canonical finite decimal powers once, outside rounding paths."""
    cdef double v
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Invalid {field}; expected a real number, got {type(value).__name__}")
    v = <double>value
    if not isfinite(v) or v <= 0.0:
        raise ValueError(f"Invalid {field}; must be greater than 0 and finite")
    exponent = int(round(math.log10(v)))
    if exponent < -308 or exponent > 308 or v != float(f"1e{exponent}"):
        raise ValueError(f"Invalid {field}; must be a power of ten in [1e-308, 1e308]")
    return exponent

class RounderConfig(msgspec.Struct):
    tick_size: float
    lot_size: float
    round_bids_down: bool
    round_asks_up: bool
    round_size_up: bool

    def __post_init__(self) -> None:
        _power10_exponent(self.tick_size, "tick_size")
        _power10_exponent(self.lot_size, "lot_size")

    @classmethod
    def default(cls, tick_size: float, lot_size: float) -> "RounderConfig":
        return cls(
            tick_size=tick_size,
            lot_size=lot_size,
            round_bids_down=True,
            round_asks_up=True,
            round_size_up=True,
        )

cdef class Rounder:
    """Provides rounding operations on prices and sizes according to specified tick and lot sizes.

    Attributes:
        config: RounderConfig instance with tick/lot sizes and rounding directions.
        tick_size: Minimum price increment.
        lot_size: Minimum size increment.
    """

    def __cinit__(self, object config):
        """Initialize a new Rounder.

        Args:
            config: RounderConfig with tick_size, lot_size, and rounding flags.

        Raises:
            TypeError: If *config* is not a :class:`RounderConfig`.
        """
        if not isinstance(config, RounderConfig):
            raise TypeError(
                f"config must be RounderConfig, got {type(config).__name__}"
            )

        tick_exp = _power10_exponent(config.tick_size, "tick_size")
        lot_exp = _power10_exponent(config.lot_size, "lot_size")

        self.config: RounderConfig = config
        self.tick_size = config.tick_size
        self.lot_size = config.lot_size

        self._bid_up = not config.round_bids_down
        self._ask_up = config.round_asks_up
        self._size_up = config.round_size_up

        # Derive reciprocal scales from decimal exponents, avoiding 1 / tick drift.
        self._tick_exp = tick_exp
        self._lot_exp = lot_exp
        self._inverse_tick_size = float(f"1e{-tick_exp}")
        self._inverse_lot_size = float(f"1e{-lot_exp}")
        self._tick_rounding_factor = float(f"1e{abs(tick_exp)}")
        self._lot_rounding_factor = float(f"1e{abs(lot_exp)}")

    cdef inline double _grid_value(self, double ticks, double step, double factor, int exp) noexcept nogil:
        """Reconstruct the nearest IEEE-754 float64 to a decimal grid point."""
        cdef char buf[64]
        if ticks == 0.0:
            return 0.0
        # Powers of ten up to 10**22 are exact in IEEE-754 double, so a single
        # division or multiplication produces the exact canonical grid point.
        if -22 <= exp <= 22:
            return ticks / factor if exp < 0 else ticks * step
        # Outside [-22, 22], 10**|exp| is rounded in float64; format and parse
        # with strtod to avoid double-rounding drift on extreme exponents.
        snprintf(buf, sizeof(buf), "%.0fe%d", ticks, exp)
        return strtod(buf, NULL)

    cdef inline double _quantize(self, double value, double step, double inverse, double factor, int exp, bint up):
        """Round on a decimal grid, correcting quotient boundary errors."""
        cdef double quotient = value * inverse
        cdef double ticks, result, adjacent
        if not isfinite(value) or not isfinite(quotient) or fabs(quotient) > 4503599627370495.0:
            raise ValueError("Value must be finite and within the supported 2**52 tick range")
        ticks = ceil(quotient) if up else floor(quotient)
        result = self._grid_value(ticks, step, factor, exp)
        if up:
            while result < value:
                ticks += 1.0
                result = self._grid_value(ticks, step, factor, exp)
            while True:
                adjacent = self._grid_value(ticks - 1.0, step, factor, exp)
                if adjacent >= value:
                    ticks -= 1.0
                    result = adjacent
                else:
                    break
        else:
            while result > value:
                ticks -= 1.0
                result = self._grid_value(ticks, step, factor, exp)
            while True:
                adjacent = self._grid_value(ticks + 1.0, step, factor, exp)
                if adjacent <= value:
                    ticks += 1.0
                    result = adjacent
                else:
                    break
        if not isfinite(result):
            raise ValueError("Rounded result exceeds finite float range")
        if result == 0.0:
            result = 0.0
        return result

    cpdef double bid(self, double price):
        """Round a bid price to the nearest tick size multiple.

        Args:
            price: Price to round.

        Returns:
            Rounded bid price.
        """
        return self._quantize(
            price,
            self.tick_size,
            self._inverse_tick_size,
            self._tick_rounding_factor,
            self._tick_exp,
            self._bid_up,
        )

    cpdef double ask(self, double price):
        """Round an ask price to the nearest tick size multiple.

        Args:
            price: Price to round.

        Returns:
            Rounded ask price.
        """
        return self._quantize(
            price,
            self.tick_size,
            self._inverse_tick_size,
            self._tick_rounding_factor,
            self._tick_exp,
            self._ask_up,
        )

    cpdef double size(self, double size):
        """Round a size to the nearest lot size multiple.

        Args:
            size: Size to round.

        Returns:
            Rounded size.
        """
        return self._quantize(
            size,
            self.lot_size,
            self._inverse_lot_size,
            self._lot_rounding_factor,
            self._lot_exp,
            self._size_up,
        )

    cpdef cnp.ndarray bids(self, cnp.ndarray prices):
        """Round an array of prices to the nearest tick size multiple (bids).

        Args:
            prices: NumPy array of prices.

        Returns:
            NumPy array of rounded bid prices.
        """
        cdef:
            const double[:] prices_view
            Py_ssize_t i, n
            cnp.npy_intp dim
            cndarray result
            double[:] result_view
            double tick_size = self.tick_size
            double inverse_tick_size = self._inverse_tick_size
            double tick_rounding_factor = self._tick_rounding_factor
            int tick_exp = self._tick_exp

        if prices is None:
            raise TypeError("prices must be a numpy.ndarray, got None")

        prices_view = prices
        n = prices_view.shape[0]
        dim = n
        result = <cndarray> cPyArray_EMPTY(1, &dim, cnp.NPY_FLOAT64, 0)
        result_view = result

        for i in range(n):
            result_view[i] = self._quantize(
                prices_view[i], tick_size, inverse_tick_size,
                tick_rounding_factor, tick_exp, self._bid_up
            )
        return result

    cpdef cnp.ndarray asks(self, cnp.ndarray prices):
        """Round an array of prices to the nearest tick size multiple (asks).

        Args:
            prices: NumPy array of prices.

        Returns:
            NumPy array of rounded ask prices.
        """
        cdef:
            const double[:] prices_view
            Py_ssize_t i, n
            cnp.npy_intp dim
            cndarray result
            double[:] result_view
            double tick_size = self.tick_size
            double inverse_tick_size = self._inverse_tick_size
            double tick_rounding_factor = self._tick_rounding_factor
            int tick_exp = self._tick_exp

        if prices is None:
            raise TypeError("prices must be a numpy.ndarray, got None")

        prices_view = prices
        n = prices_view.shape[0]
        dim = n
        result = <cndarray> cPyArray_EMPTY(1, &dim, cnp.NPY_FLOAT64, 0)
        result_view = result

        for i in range(n):
            result_view[i] = self._quantize(
                prices_view[i], tick_size, inverse_tick_size,
                tick_rounding_factor, tick_exp, self._ask_up
            )
        return result

    cpdef cnp.ndarray sizes(self, cnp.ndarray sizes):
        """Round an array of sizes to the nearest lot size multiple.

        Args:
            sizes: NumPy array of sizes.

        Returns:
            NumPy array of rounded sizes.
        """
        cdef:
            const double[:] sizes_view
            Py_ssize_t i, n
            cnp.npy_intp dim
            cndarray result
            double[:] result_view
            double lot_size = self.lot_size
            double inverse_lot_size = self._inverse_lot_size
            double lot_rounding_factor = self._lot_rounding_factor
            int lot_exp = self._lot_exp

        if sizes is None:
            raise TypeError("sizes must be a numpy.ndarray, got None")

        sizes_view = sizes
        n = sizes_view.shape[0]
        dim = n
        result = <cndarray> cPyArray_EMPTY(1, &dim, cnp.NPY_FLOAT64, 0)
        result_view = result

        for i in range(n):
            result_view[i] = self._quantize(
                sizes_view[i], lot_size, inverse_lot_size,
                lot_rounding_factor, lot_exp, self._size_up
            )
        return result
