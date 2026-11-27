"""The eviction-efficiency metric."""

from __future__ import annotations

from typing import Sequence


def eviction_efficiency(freed_blocks: int, evicted_blocks: int) -> float:
    """Ratio of blocks actually freed to blocks evicted.

    Under prefix caching, evicting a shared block (``ref_cnt > 1``) only
    decrements its reference count and frees no memory, so ``freed_blocks`` can
    be much smaller than ``evicted_blocks``. This metric captures that waste.

    Returns ``0.0`` when ``evicted_blocks == 0``.
    """
    if evicted_blocks <= 0:
        return 0.0
    return freed_blocks / evicted_blocks


def wasted_evictions(freed_blocks: int, evicted_blocks: int) -> int:
    """Number of evictions that freed nothing."""
    return max(0, evicted_blocks - freed_blocks)


__all__ = ["eviction_efficiency", "wasted_evictions"]
