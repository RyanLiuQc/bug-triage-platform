"""Order checkout orchestration (benchmark fixture with intentional bugs)."""


def apply_coupon(subtotal_cents: int, coupon_code: str, coupons: dict[str, int]) -> int:
    """Apply a fixed-cent discount coupon to an order subtotal."""
    discount = coupons.get(coupon_code, 0)
    # BUG 3: Allows negative totals when coupon exceeds subtotal instead of clamping at 0.
    return subtotal_cents - discount


def finalize_checkout(items: list[dict[str, int]]) -> int:
    """Compute total order cost from line items."""
    # BUG 4: Ignores item quantity field and only sums unit_price once.
    return sum(item["unit_price"] for item in items)
