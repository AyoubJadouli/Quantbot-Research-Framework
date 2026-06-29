from __future__ import annotations

from types import SimpleNamespace

import yaml

from quantbot.adapters.llm import oca
from quantbot.supervisor.runner import SupervisorRunner


def test_oca_payload_uses_litellm_session_id_and_clips_thinking() -> None:
    payload = oca.build_payload(
        "provider/o3-mini",
        "hello",
        temperature=0.2,
        max_tokens=100,
        thinking_budget_tokens=200,
        use_prompt_cache=False,
        session_id="sid-123",
    )

    assert payload["litellm_session_id"] == "sid-123"
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 99}
    assert "temperature" not in payload


def test_oca_provider_fails_closed_when_config_is_missing(tmp_path) -> None:
    provider = oca.OcaProvider(
        config_path=tmp_path / "missing-config.yaml",
        token_path=tmp_path / "token.json",
    )

    decision = provider.review('{"state": "READY"}')

    assert decision.action == "NO_CHANGE"
    assert "safe fallback" in decision.rationale


def test_supervisor_oca_provider_sanitizes_and_uses_quantbot_sid(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "oca-config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "internal": {
                    "idcs_url": "https://idcs.example.com",
                    "client_id": "oca-client",
                    "scopes": "openid offline_access",
                    "oca_base_url": "https://oca.example.com/app/litellm",
                },
                "app": {
                    "mode": "internal",
                    "redirect_uri": "http://127.0.0.1/auth/oca",
                    "selected_model": "oca-test-model",
                    "temperature": 0.1,
                    "max_tokens": 1000,
                    "thinking_budget_tokens": 0,
                    "use_prompt_cache": False,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    captured: dict[str, str] = {}

    def fake_stream_prompt(self: oca.OcaClient, prompt: str, session_id: str) -> str:
        captured["prompt"] = prompt
        captured["session_id"] = session_id
        return '{"action":"REQUEST_HUMAN","confidence":0.7,"rationale":"shadow review"}'

    monkeypatch.setattr(oca.OcaClient, "stream_prompt", fake_stream_prompt)

    runner = SupervisorRunner(
        "oca",
        supervisor_config=SimpleNamespace(
            oca_config_path=config_path,
            oca_token_path=tmp_path / "token.json",
            timeout_seconds=2.0,
        ),
    )
    decision = runner.review({"state": "READY", "secret": "abc", "nested": {"token": "def"}})

    assert decision.action == "REQUEST_HUMAN"
    assert captured["session_id"].startswith("Quantbot-supervisor-")
    assert "REDACTED" in captured["prompt"]
    assert "abc" not in captured["prompt"]
    assert "def" not in captured["prompt"]
