from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from quantbot.adapters.llm.oca import OcaProvider
from quantbot.adapters.llm.providers import DisabledProvider, MockProvider
from quantbot.supervisor.schema import SupervisorDecision
from quantbot.supervisor.summaries import sanitized_summary


class SupervisorRunner:
    def __init__(
        self,
        provider_name: str = 'disabled',
        mock: bool = False,
        supervisor_config: Any | None = None,
    ) -> None:
        self.provider: Any
        if mock or provider_name == 'mock':
            self.provider = MockProvider()
        elif provider_name == 'oca':
            self.provider = OcaProvider(
                config_path=getattr(supervisor_config, "oca_config_path", None),
                token_path=getattr(supervisor_config, "oca_token_path", None),
                timeout_seconds=getattr(supervisor_config, "oca_timeout_seconds", 300.0),
            )
        else:
            self.provider = DisabledProvider()

    def review(self, payload: dict[str, object]) -> SupervisorDecision:
        summary = sanitized_summary(payload)
        try:
            return SupervisorDecision.model_validate(self.provider.review(summary))
        except (ValidationError, TypeError, ValueError):
            return SupervisorDecision(
                action='NO_CHANGE',
                confidence=1.0,
                rationale='Malformed supervisor output safe fallback',
            )
