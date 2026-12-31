"""Order row locking helpers (benchmark fixture with intentional bug)."""

import time

_ACTIVE_LOCKS: dict[str, float] = {}


def acquire_order_lock(order_id: str, ttl_seconds: float = 5.0) -> bool:
    """Acquire an exclusive lock for an order."""
    now = time.time()
    # BUG 5: Never evicts expired locks, causing permanent OrderLockTimeoutError after a crash.
    if order_id in _ACTIVE_LOCKS:
        return False
    _ACTIVE_LOCKS[order_id] = now + ttl_seconds
    return True
