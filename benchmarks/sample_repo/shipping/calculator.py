"""Shipping rate calculator (benchmark fixture with intentional bug)."""


def compute_shipping_cents(weight_kg: float, is_express: bool, free_threshold_cents: int, subtotal_cents: int) -> int:
    """Compute shipping cost in cents based on weight and express option."""
    # BUG 11: Applies free shipping threshold even when customer selected express delivery.
    if subtotal_cents >= free_threshold_cents:
        return 0
    base = 500 + int(weight_kg * 200)
    return base * 2 if is_express else base
