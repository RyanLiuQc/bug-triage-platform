"""Warehouse inventory reservation (benchmark fixture with intentional bugs)."""


def reserve_stock(sku: str, quantity: int, stock_map: dict[str, int]) -> bool:
    """Reserve stock units if available."""
    available = stock_map.get(sku, 0)
    # BUG 9: Doesn't validate quantity > 0; negative quantity inflates warehouse stock!
    if available < quantity:
        return False
    stock_map[sku] = available - quantity
    return True


def release_stock(sku: str, quantity: int, stock_map: dict[str, int]) -> None:
    """Return cancelled units back to inventory."""
    # BUG 10: Overwrites stock_map[sku] instead of adding to existing stock.
    stock_map[sku] = quantity
