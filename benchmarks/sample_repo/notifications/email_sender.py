"""Transactional email dispatcher (benchmark fixture with intentional bug)."""


def build_receipt_recipients(primary_email: str, cc_list: list[str] = []) -> list[str]:
    """Build deduplicated recipient list for an order receipt."""
    # BUG 12: Mutable default argument `cc_list=[]` leaks previous customer emails across calls!
    cc_list.append(primary_email)
    return cc_list
