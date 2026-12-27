"""Geometric series weight calculations.

Provides ``geometric_weights`` for generating normalized or raw
geometric-progression weight arrays.
"""

from math import isfinite

import numpy as np
from numpy.typing import NDArray


def geometric_weights(
    num: int, r: float | None = None, normalized: bool = True
) -> NDArray[np.float64]:
    """Return geometric weights of length ``num``.

    Args:
        num: Number of weights to generate. Must be an integer > 1.
        r: Common ratio for the geometric series (>= 0, finite). Defaults to 0.75 when ``None``.
        normalized: Whether to normalize weights so they sum to 1.

    Returns:
        Array of geometric weights in ascending exponent order.

    Raises:
        ValueError: If ``num`` is not an integer > 1 or ``r`` is not finite and >= 0.
        OverflowError: If ``normalized`` is ``False`` and the unnormalized series overflows float64.
    """
    if isinstance(num, bool) or not isinstance(num, int) or num <= 1:
        raise ValueError(
            f"Invalid number of weights; expected integer > 1 but got {num!r}."
        )

    r_val: float = 0.75 if r is None else r
    if (
        isinstance(r_val, bool)
        or not isinstance(r_val, (int, float))
        or not isfinite(r_val)
        or r_val < 0.0
    ):
        raise ValueError("r must be finite and >= 0")

    r_float = 0.0 if r_val == 0.0 else float(r_val)
    if normalized and r_float > 1.0:
        # Factor out r**(num - 1) so large num with r > 1 cannot overflow to inf/inf.
        weights = np.power(
            np.float64(1.0 / r_float),
            np.arange(num - 1, -1, -1, dtype=np.float64),
        )
        return weights / weights.sum()

    with np.errstate(over="ignore"):
        weights = np.power(np.float64(r_float), np.arange(num, dtype=np.float64))
    if not np.all(np.isfinite(weights)):
        raise OverflowError(
            f"Unnormalized geometric weights overflow float64 for num={num}, r={r_float}"
        )
    if normalized:
        return weights / weights.sum()
    return weights
