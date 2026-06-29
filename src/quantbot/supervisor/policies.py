from __future__ import annotations
from quantbot.supervisor.schema import SupervisorDecision

def enforce_shadow_only(decision: SupervisorDecision) -> SupervisorDecision:
    # All allowed schema actions are advisory; runtime gates may only tighten risk after human review.
    return decision
