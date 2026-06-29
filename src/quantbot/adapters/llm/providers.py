from __future__ import annotations
from quantbot.supervisor.schema import SupervisorDecision

class DisabledProvider:
    def review(self, summary: str) -> SupervisorDecision:
        return SupervisorDecision(action='NO_CHANGE', confidence=1.0, rationale='LLM disabled safe fallback')

class MockProvider:
    def review(self, summary: str) -> SupervisorDecision:
        action = 'RECOMMEND_PAUSE' if 'unknown_order_count' in summary and '1' in summary else 'NO_CHANGE'
        return SupervisorDecision(action=action, confidence=0.5, rationale='Mock provider deterministic shadow recommendation')
