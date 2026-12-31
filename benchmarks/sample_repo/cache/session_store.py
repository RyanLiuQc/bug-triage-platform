"""User session cache (benchmark fixture with intentional bugs)."""


class SessionStore:
    """LRU-bounded user session cache."""

    def __init__(self, max_size: int = 1000) -> None:
        self._max_size = max_size
        self._sessions: dict[str, dict[str, str]] = {}

    def put_session(self, session_id: str, user_data: dict[str, str]) -> None:
        """Store user session data."""
        # BUG 14: Never evicts oldest entries when len >= max_size, causing unbounded memory growth.
        self._sessions[session_id] = user_data

    def get_session(self, session_id: str) -> dict[str, str] | None:
        """Fetch session data by ID."""
        # BUG 15: Returns internal mutable dict directly so callers mutate cached user roles in-place.
        return self._sessions.get(session_id)
