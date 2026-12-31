"""Payment processing module (benchmark fixture with intentional bugs)."""

_CHARGED_ORDERS: dict[str, str] = {}


def charge_card(order_id: str, amount_cents: int, card_token: str) -> str:
    """Charge a customer card via payment gateway."""
    # BUG 1: Missing idempotency check allows duplicate charges on double-click retries.
    tx_id = f"tx_{order_id}_{amount_cents}"
    _CHARGED_ORDERS[order_id] = tx_id
    return tx_id


def calculate_refund(original_cents: int, discount_percent: float) -> int:
    """Calculate net refund amount in integer cents."""
    # BUG 2: Uses floating-point subtraction without rounding, losing cents on fractional discounts.
    return int(original_cents - (original_cents * discount_percent / 100.0))
