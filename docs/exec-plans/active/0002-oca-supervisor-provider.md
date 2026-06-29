# ExecPlan 0002 OCA Supervisor Provider

Objective: add shadow-only OCA LLM access for the supervisor using the same OAuth, model discovery, chat-completions, and `litellm_session_id` methods as `OCAStarter`.

Scope:
- add an OCA auth/client adapter under `quantbot.adapters.llm`;
- wire `provider: oca` into `SupervisorRunner`;
- add CLI tools to authenticate and list OCA models;
- document config and keep tokens outside the repository;
- add tests for payload shape, SID/session handling, sanitization, and fail-closed behavior.

Non-goals:
- live trading authority;
- any Binance mainnet order path;
- committing OCA tokens, client secrets, or user-specific endpoints;
- allowing LLM output to alter risk/compliance/order execution directly.

Safety constraints:
- OCA receives only sanitized supervisor summaries;
- provider errors and malformed model output return `NO_CHANGE`;
- only actions allowed by `SupervisorDecision` are accepted;
- `litellm_session_id` is generated per request and is not reused as a credential.

Implementation milestones:
- [x] OCA auth and HTTP client adapted from `OCAStarter`;
- [x] provider selection and CLI commands wired;
- [x] docs/config examples updated;
- [x] focused unit and architecture checks passing.

Evidence:
- `PYTHONPATH=src python -m pytest -o addopts='' tests/unit/test_oca_supervisor_provider.py tests/unit/test_broker_supervisor_kill.py -q` - 6 passed.
- `PYTHONPATH=src python -m quantbot.cli.main supervisor shadow --config config/base.example.yaml --mock` - PASS.
- `PYTHONPATH=src python -m quantbot.cli.main supervisor --help` - shows `shadow`, `oca-auth`, and `oca-models`.
- `PYTHONPATH=src python -m quantbot.cli.main config validate --config config/base.example.yaml` - PASS, including OCA config/token path defaults and `oca_timeout_seconds`.
- `python -m ruff check src/quantbot/adapters/llm/oca.py src/quantbot/supervisor/runner.py tests/unit/test_oca_supervisor_provider.py` - PASS.
- `make architecture-check` - `architecture_check=PASS`; import-linter not installed.
- `make security` - secret scan PASS; Bandit and pip-audit not installed.
- `make test` - NOT_PASS because local environment lacks `pytest-cov`, so pytest rejects configured coverage arguments before collection.
- `.venv` environment installed with `pip install -e '.[dev]' --no-build-isolation`.
- Local `.env` created with `QUANTBOT_LLM_PROVIDER=oca` and file paths to `~/cache/OCAStarter/config.yaml` and `~/cache/OCAStarter/token.json`; no token values are stored in `.env`.
- `make PYTHON=.venv/bin/python test` - 26 passed.
- `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` - architecture check PASS and import-linter contract kept.
- `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` - Bandit/secret scan/pip-audit PASS; pip-audit skipped the local package because it is not on PyPI.
- `.venv/bin/quantbot supervisor oca-models` - listed OCA models successfully.
- `.venv/bin/quantbot supervisor shadow --config config/base.example.yaml` - OCA provider returned a validated `NO_CHANGE` shadow decision.
