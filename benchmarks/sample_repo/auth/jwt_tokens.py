"""JWT authentication helpers (benchmark fixture with intentional bugs)."""

import time


def validate_jwt_claims(claims: dict[str, object]) -> bool:
    """Validate required JWT claims and expiration timestamp."""
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)):
        return False
    # BUG 6: Inverted comparison accepts expired tokens and rejects valid ones.
    return exp < time.time()


def parse_bearer_header(header_value: str) -> str:
    """Extract raw JWT from an Authorization header."""
    # BUG 7: Case-sensitive prefix check fails on lowercase 'bearer <token>' from proxies.
    if not header_value.startswith("Bearer "):
        raise ValueError("Invalid Authorization header")
    return header_value[len("Bearer ") :]
