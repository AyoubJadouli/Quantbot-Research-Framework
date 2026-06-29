# ExecPlan 0004 CLI and Web UI Completion

Objective: make the local research MVP usable from both CLI and browser while preserving the paper-only, capital-preserving safety boundary.

Scope:
- replace the placeholder dashboard with a local FastAPI/Jinja UI;
- expose read-only APIs for status, artifacts, universe candidates, reports, and ledger records;
- keep the panic endpoint guarded by the local panic token;
- add CLI commands for demo orchestration, system checks, artifact discovery, and candidate inspection;
- update tests and README.

Non-goals:
- no Binance mainnet order path;
- no signed exchange account operations;
- no live trading automation;
- no automated halal approval.

Safety constraints:
- browser and CLI must label generated asset lists as review candidates only;
- default status remains paper/offline-oriented;
- destructive controls require explicit local panic token;
- UI cannot bypass risk, compliance, or execution gates.

Implementation milestones:
- [x] dashboard view model and API routes;
- [x] Jinja template and CSS;
- [x] CLI completion commands;
- [x] tests and docs;
- [x] run verification and record evidence.

Evidence:
- Dashboard view model added in `src/quantbot/ui/view_model.py`.
- Web routes in `src/quantbot/ui/routes.py` now expose:
  - `/`
  - `/health/live`
  - `/health/ready`
  - `/metrics`
  - `/api/status`
  - `/api/dashboard`
  - `/api/artifacts`
  - `/api/results/{name}`
  - `/api/universe/candidates`
  - `/api/ledger`
  - `/api/ledger/{table}`
  - `/api/panic`
- Browser UI implemented in `src/quantbot/ui/templates/dashboard.html` and `src/quantbot/ui/static/dashboard.css`.
- CLI commands added or expanded:
  - `quantbot demo`
  - `quantbot research candidates`
  - `quantbot system health --table`
  - `quantbot system doctor`
  - `quantbot system artifacts`
  - `quantbot system summary`
  - `quantbot ledger latest`
  - `quantbot ledger backup`
  - `quantbot panic --token ...`
- README command list updated with the new CLI and UI workflow.
- Package data updated so UI templates and CSS are included in builds.
- Focused e2e check: `.venv/bin/python -m pytest -o addopts='' tests/e2e/test_cli_ui.py -q` -> `2 passed`.
- Full test suite: `make PYTHON=.venv/bin/python test` -> `31 passed`.
- Architecture check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` -> `architecture_check=PASS`.
- Security check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` -> `secret_scan=PASS`; pip-audit found no known vulnerabilities, with the existing local-package audit skip for `halal-spot-quantbot`.
- CLI smoke:
  - `.venv/bin/quantbot system health --config config/base.example.yaml --table` -> `ready=true`, `artifact_ready=true`, `state=READY`.
  - `.venv/bin/quantbot system artifacts` -> all tracked demo artifacts present.
  - `.venv/bin/quantbot research candidates --limit 5` -> returned latest `needs_scholar_review` shortlist.
  - `.venv/bin/quantbot demo --events /private/tmp/quantbot-demo/events.jsonl.gz --dataset /private/tmp/quantbot-demo/dataset --model-out /private/tmp/quantbot-demo/model --results /private/tmp/quantbot-demo/results --n 220` -> completed; matplotlib reported cache-directory warnings but wrote the demo artifacts.
- Local UI server started with `.venv/bin/quantbot ui serve --config config/base.example.yaml --host 127.0.0.1 --port 8000`.
- HTTP smoke:
  - `curl http://127.0.0.1:8000/` returned the dashboard HTML.
  - `curl http://127.0.0.1:8000/api/status` returned `ready=true`, `artifact_ready=true`, `state=READY`.
