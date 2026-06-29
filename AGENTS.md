# AGENTS.md

Purpose: maintain a capital-preserving, halal-policy-aware Binance Spot research and paper-trading MVP. It is not a live trading bot and must not acquire a Binance mainnet order path.

Required reading by task type:
- Strategy/research: `docs/research/feasibility-report.md`, `docs/research/rejected-approaches.md`, `docs/testing/strategy.md`, `docs/experiences/README.md`, and any relevant `docs/experiences/*.md`.
- Exchange/data: `docs/architecture/event-model.md`, `docs/architecture/execution-and-reconciliation.md`.
- Risk/execution: `docs/architecture/risk-and-kill-switch.md`, `src/quantbot/risk/AGENTS.md`, `src/quantbot/execution/AGENTS.md`.
- Compliance: `docs/compliance/scholarly-positions.md`, `src/quantbot/compliance/AGENTS.md`.
- ML: `docs/architecture/ml-lifecycle.md`, `src/quantbot/ml/AGENTS.md`, `docs/experiences/README.md`, and any relevant `docs/experiences/*.md`.
- LLM supervisor: `docs/architecture/supervisor.md`, `src/quantbot/supervisor/AGENTS.md`.

Commands:
```bash
python -m pip install -e . --no-build-isolation
make test
make architecture-check
make security
make demo
quantbot --help
```

Safety constraints:
- No mainnet order endpoint, credential example, or command capable of submitting mainnet orders.
- Default is `NO_TRADE`; unknown execution, stale data, unreconciled balances, expired screening, and model mismatch fail closed.
- Strategies emit `SignalProposal` only. They must never construct broker-native requests.
- Only `ApprovedPaperOrder` may reach `BrokerPort`.
- LLM code is shadow-only and receives sanitized summaries.

Dependency boundaries:
`domain <- application <- ports <- adapters <- interfaces`. Domain imports only stdlib. CLI/UI call application services. Supervisor must not import broker implementations.

Change protocol:
For substantial changes create/update an ExecPlan in `docs/exec-plans/active`, implement in small increments, run relevant checks, update docs/tests, record evidence, and move completed plans only after acceptance criteria pass.

Experience memory protocol:
- For every strategy experiment, backtest, data download, model-training run, tuning run, paper simulation, architecture lesson, or rejected approach, create or update a short Markdown experience document in `docs/experiences/`.
- Treat experience documents as durable LLM memory, similar in spirit to `SKILL.md`: start with a compact summary, list exact artifacts/results, record commands and parameters when useful, explain what was learned, and state the next decision.
- Update the relevant experience document before finalizing the task, even when the result is negative. Negative results are first-class knowledge and must not be lost.
- Link source artifacts such as `labs/results/**/summary.json`, notebooks, plots, model checkpoints, docs, and scripts. Prefer stable relative paths.
- Keep experience documents concise, factual, and append-friendly. Do not bury results only in terminal output, chat history, or generated JSON files.
- When a new experience document is created, add it to `docs/experiences/README.md` so future agents can find it quickly.
