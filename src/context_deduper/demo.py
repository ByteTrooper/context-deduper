"""Synthetic retrieved chunks for the demo: duplicates, a copy and a distinct one.

Made-up text, not real documents.
"""

from __future__ import annotations

from typing import List

_CHUNKS: List[str] = [
    "Refunds are processed within five business days to the original payment "
    "method. If the payment method has expired, support issues a credit note "
    "instead and emails it to the customer.",
    "Refunds are processed within five business days to the original payment "
    "method. If the payment method has expired, support issues a credit note "
    "instead and emails it to the customer.",  # exact duplicate
    "Refunds are processed within five business days to the original payment "
    "method. If the payment method has expired, support issues a credit note "
    "instead and mails it to the customer.",  # paraphrase: one word changed
    "Support issues a credit note instead and emails it to the customer.",  # copied line
    "Delivery estimates are three to five working days for metro pin codes and "
    "up to eight working days elsewhere. Tracking links are sent by SMS when "
    "the parcel leaves the warehouse.",
    "Gift cards cannot be exchanged for cash. Unused balances stay valid for "
    "twelve months from the date of issue.",
    "   ",  # empty chunk
]


def demo_chunks() -> List[str]:
    return list(_CHUNKS)
