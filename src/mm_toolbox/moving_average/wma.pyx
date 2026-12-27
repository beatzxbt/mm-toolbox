"""Weighted moving average (WMA) implementation.

The WMA uses linearly increasing weights from 1 to N, where N is the
window size.
"""

cimport numpy as cnp
from libc.float cimport DBL_MAX
from libc.math cimport copysign, fabs, isfinite
from libc.stdint cimport uint64_t as u64

from mm_toolbox.ringbuffer.numeric cimport NumericRingBuffer
from mm_toolbox.moving_average.base cimport MovingAverage

cdef class WeightedMovingAverage(MovingAverage):
    """Weighted moving average with linearly increasing weights.

    Maintains rolling sums for amortized O(1) updates with periodic and
    overflow/cancellation-triggered resynchronization from raw inputs.

    Attributes:
        _window_double (double): Window size cast to double for arithmetic.
        _raw_values (NumericRingBuffer): Ring buffer of raw input values.
        _rolling_sum (double): Cached sum of the current window.
        _rolling_wsum (double): Cached weighted sum of the current window.
    """

    def __init__(self, int window, bint is_fast=False):
        """Initialize the WMA.

        Args:
            window (int): Number of samples in the moving average window.
            is_fast (bool): If True, skip storing historical values.
        """
        super().__init__(window, is_fast)

        # Cast window to a double as many calculations require
        # so below. Messy, but speeds things up considerably.
        self._window_double = <double>self._window
        self._denom = self._window_double * (self._window_double + 1.0) * 0.5

        self._raw_values = NumericRingBuffer(window, dtype='float64', disable_async=True)
        self._rolling_sum = 0.0
        self._rolling_wsum = 0.0
        self._resync_interval = window if window > 64 else 64
        self._updates_since_resync = 0

    cdef void _resync(self):
        """Recompute rolling sum, weighted sum, and current value from raw window values."""
        cdef:
            const double[::1] buf = self._raw_values._buffer
            u64 tail = self._raw_values._tail
            u64 mask = self._raw_values._mask
            u64 idx = tail
            Py_ssize_t i, n = self._window
            double denom = self._denom
            double s = 0.0
            double sc = 0.0
            double ws = 0.0
            double wsc = 0.0
            double val, wval, t, wt, s_tot, ws_tot
            double ms, mc, q, mt, res
            bint overflowed = False

        for i in range(n):
            val = buf[idx]
            idx = (idx + 1) & mask
            t = s + val
            wval = (<double>(i + 1)) * val
            wt = ws + wval
            if not isfinite(t) or not isfinite(wt):
                overflowed = True
                break
            if fabs(s) >= fabs(val):
                sc += (s - t) + val
            else:
                sc += (val - t) + s
            s = t
            if fabs(ws) >= fabs(wval):
                wsc += (ws - wt) + wval
            else:
                wsc += (wval - wt) + ws
            ws = wt

        if not overflowed:
            s_tot = s + sc
            ws_tot = ws + wsc
            if isfinite(s_tot) and isfinite(ws_tot):
                self._rolling_sum = s_tot
                self._rolling_wsum = ws_tot
                self._value = ws_tot / denom
                self._updates_since_resync = 0
                return

        # Half-scaled Neumaier weighted sum cannot overflow even at [DBL_MAX] * window.
        idx = tail
        ms = 0.0
        mc = 0.0
        for i in range(n):
            q = (buf[idx] * 0.5) * ((<double>(i + 1)) / denom)
            idx = (idx + 1) & mask
            mt = ms + q
            if fabs(ms) >= fabs(q):
                mc += (ms - mt) + q
            else:
                mc += (q - mt) + ms
            ms = mt

        res = (ms + mc) * 2.0
        if not isfinite(res):
            res = copysign(DBL_MAX, ms + mc)
        self._rolling_sum = copysign(DBL_MAX, res) * 2.0
        self._rolling_wsum = copysign(DBL_MAX, res) * 2.0
        self._value = res
        self._updates_since_resync = 0

    cdef double _compute_next_from_raw(self, double new_val):
        """Compute projected WMA directly from raw window values + new_val without mutating state."""
        cdef:
            const double[::1] buf = self._raw_values._buffer
            u64 tail = self._raw_values._tail
            u64 mask = self._raw_values._mask
            u64 idx = (tail + 1) & mask
            Py_ssize_t i, n = self._window
            double denom = self._denom
            double ws = 0.0
            double wsc = 0.0
            double val, wval, wt, ws_tot
            double ms, mc, q, mt, res
            bint overflowed = False

        for i in range(n):
            if i < n - 1:
                val = buf[idx]
                idx = (idx + 1) & mask
            else:
                val = new_val
            wval = (<double>(i + 1)) * val
            wt = ws + wval
            if not isfinite(wt):
                overflowed = True
                break
            if fabs(ws) >= fabs(wval):
                wsc += (ws - wt) + wval
            else:
                wsc += (wval - wt) + ws
            ws = wt

        if not overflowed:
            ws_tot = ws + wsc
            if isfinite(ws_tot):
                return ws_tot / denom

        idx = (tail + 1) & mask
        ms = 0.0
        mc = 0.0
        for i in range(n):
            if i < n - 1:
                val = buf[idx]
                idx = (idx + 1) & mask
            else:
                val = new_val
            q = (val * 0.5) * ((<double>(i + 1)) / denom)
            mt = ms + q
            if fabs(ms) >= fabs(q):
                mc += (ms - mt) + q
            else:
                mc += (q - mt) + ms
            ms = mt

        res = (ms + mc) * 2.0
        if not isfinite(res):
            return copysign(DBL_MAX, ms + mc)
        return res

    cpdef double initialize(self, cnp.ndarray values):
        """Warm the WMA from an array of historical values.

        Args:
            values (cnp.ndarray): Array of length ``window``.

        Returns:
            double: The initial WMA value.

        Raises:
            ValueError: If the input length does not match ``window``.
        """
        cdef:
            const double[:] values_view = self.validate_values(values)
            Py_ssize_t i, n = values_view.shape[0]

        if n != self._window:
            raise ValueError(
                f"Input array length must match window; expected {self._window} but got {n}"
            )

        self.reset_history()
        self._raw_values.clear()
        self._rolling_sum = 0.0
        self._rolling_wsum = 0.0

        for i in range(n):
            self._raw_values.insert(values_view[i])

        self._resync()
        self._is_warm = True
        self.push_to_ringbuffer()

        return self._value

    cpdef double next(self, double new_val):
        """Calculate the next WMA value without updating state.

        Args:
            new_val (double): New input value to evaluate.

        Returns:
            double: The projected WMA value.
        """
        self.ensure_warm()
        self.validate_value(new_val)

        cdef:
            double old_val = self._raw_values.peekleft()
            double old_sum = self._rolling_sum
            double old_wsum = self._rolling_wsum
            double new_sum = old_sum - old_val + new_val
            double new_wsum = old_wsum - old_sum + self._window_double * new_val

        if (
            not isfinite(new_sum)
            or not isfinite(new_wsum)
            or fabs(new_sum) < 1e-3 * fabs(old_sum)
            or fabs(new_wsum) < 1e-3 * fabs(old_wsum)
        ):
            return self._compute_next_from_raw(new_val)
        return new_wsum / self._denom

    cpdef double update(self, double new_val):
        """Update the WMA with a new value.

        Args:
            new_val (double): New input value to ingest.

        Returns:
            double: The updated WMA value.
        """
        self.ensure_warm()
        self.validate_value(new_val)

        cdef:
            double old_val = self._raw_values.consume()
            double old_sum = self._rolling_sum
            double old_wsum = self._rolling_wsum
            double new_sum = old_sum - old_val + new_val
            double new_wsum = old_wsum - old_sum + self._window_double * new_val

        self._raw_values.insert(new_val)
        self._updates_since_resync += 1
        if (
            self._updates_since_resync >= self._resync_interval
            or not isfinite(new_sum)
            or not isfinite(new_wsum)
            or fabs(new_sum) < 1e-3 * fabs(old_sum)
            or fabs(new_wsum) < 1e-3 * fabs(old_wsum)
        ):
            self._resync()
        else:
            self._rolling_sum = new_sum
            self._rolling_wsum = new_wsum
            self._value = new_wsum / self._denom

        self.push_to_ringbuffer()
        return self._value
