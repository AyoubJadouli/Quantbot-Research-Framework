from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

AllowedAction = Literal['NO_CHANGE','RECOMMEND_PAUSE','RECOMMEND_HALT','REQUEST_HUMAN','ANNOTATE_REGIME','TIGHTEN_RISK_RECOMMENDATION']

class SupervisorDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: AllowedAction
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    annotation: str | None = None

FORBIDDEN_ACTIONS = {'RESUME','PLACE_ORDER','CANCEL_ORDER','REPLACE_ORDER','SET_QUANTITY','LOOSEN_RISK','CHANGE_SHARIA_POLICY','EDIT_ALLOWLIST'}
