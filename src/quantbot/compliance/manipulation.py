from __future__ import annotations
from quantbot.domain.orders import OrderIntent


def detect_prohibited_intent(intent: OrderIntent) -> list[str]:
    flags: list[str] = []
    meta = intent.metadata
    for key in ["wash_trade", "self_trade", "spoofing", "layering", "manipulation_intent"]:
        if meta.get(key):
            flags.append(key)
    return flags
