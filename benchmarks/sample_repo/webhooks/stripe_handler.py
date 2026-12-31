"""Stripe webhook signature verification (benchmark fixture with intentional bug)."""

import hashlib
import hmac


def verify_webhook_signature(payload: bytes, signature_header: str, secret: str) -> bool:
    """Verify HMAC-SHA256 webhook signature."""
    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()
    # BUG 13: Non-constant-time '==' leaks timing side channel and fails when header includes 'v1=' prefix.
    return signature_header == expected
