from __future__ import annotations

from enum import IntEnum

from msgspec import Struct

class RateLimitState(IntEnum):
    """State of rate limiter after a consumption attempt."""

    NORMAL = 0
    WARNING = 1
    BLOCKED = 2
    OVERRIDE = 3

class ConsumeResult(Struct):
    """Result of a token consumption attempt."""

    allowed: bool
    state: RateLimitState
    remaining: int
    usage: float
