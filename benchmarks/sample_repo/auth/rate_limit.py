"""API sliding-window rate limiter (benchmark fixture with intentional bug)."""


class RateLimiter:
    """In-memory per-IP request limiter."""

    def __init__(self, max_requests: int = 100) -> None:
        self._max_requests = max_requests
        self._counts: dict[str, int] = {}

    def allow_request(self, client_ip: str) -> bool:
        """Return True if client is under quota."""
        current = self._counts.get(client_ip, 0)
        # BUG 8: Uses '>' instead of '>=' allowing max_requests + 1 requests through.
        if current > self._max_requests:
            return False
        self._counts[client_ip] = current + 1
        return True
