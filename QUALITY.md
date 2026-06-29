# Quality and Capability Status

Status labels: `IMPLEMENTED_AND_TESTED`, `IMPLEMENTED_WITH_MOCKS`, `IMPLEMENTED_NOT_NETWORK_TESTED`, `SCAFFOLDED`, `DEFERRED`, `BLOCKED_WITH_REASON`, `NOT_APPLICABLE`.

Execution date: 2026-06-20. Environment: local sandbox, Python 3.13.5, no Binance credentials, no Docker daemon, no network package installation.

## Capability matrix

| Capability | Status | Source files | Test files | Executed command / artifact | Limitation | Next task |
|---|---|---|---|---|---|---|
| Offline synthetic generation | IMPLEMENTED_AND_TESTED | `src/quantbot/adapters/synthetic/generator.py` | `tests/unit/test_orderbook_replay.py`, `tests/fault/test_faults_and_recovery.py` | `make test`; `make demo`; `data/replays/demo_events.jsonl.gz` | Synthetic regimes are illustrative, not a live-market model. | Add richer multi-symbol scenario generation. |
| Replay recorder/replayer | IMPLEMENTED_AND_TESTED | `src/quantbot/adapters/replay/recorder.py` | `tests/unit/test_orderbook_replay.py`, `tests/fault/test_faults_and_recovery.py` | `make test`; `validate_replay` reports duplicates/gaps | Pause/step mode is minimal. | Add interactive replay stepping. |
| Local order book reconstruction | IMPLEMENTED_AND_TESTED | `src/quantbot/data/orderbook.py` | `tests/unit/test_orderbook_replay.py` | `make test` | No live re-snapshot adapter in P0. | Wire public snapshot port in P1. |
| Feature library | IMPLEMENTED_AND_TESTED | `src/quantbot/data/features.py` | `tests/integration/test_pipeline_backtest_ledger.py` | `make demo`; `data/datasets/demo/dataset.csv` | L2 features are limited to synthetic/book-top data in demo. | Add prospective L2 collection. |
| Triple-barrier/net/meta labels | IMPLEMENTED_AND_TESTED | `src/quantbot/data/labels.py` | `tests/integration/test_pipeline_backtest_ledger.py` | `make test`; `data/datasets/demo/manifest.json` | Fill-adjusted label only scaffolded through net friction. | Add fill-probability labels from collected L2. |
| Transparent baseline strategy | IMPLEMENTED_AND_TESTED | `src/quantbot/strategy/transparent_baseline.py` | `tests/unit/test_strategy_ml_validation.py` | `make demo`; `labs/results/backtest/summary.json` | Strategy is research baseline, not an edge claim. | Expand experiment ledger. |
| Tabular ML baseline | IMPLEMENTED_AND_TESTED | `src/quantbot/ml/baseline.py` | `tests/unit/test_strategy_ml_validation.py`, `tests/integration/test_pipeline_backtest_ledger.py` | `make demo`; `labs/checkpoints/baseline/model.joblib` | Synthetic training only; no live edge evidence. | Add model registry and calibrated live-shadow evaluation. |
| Time-aware validation | IMPLEMENTED_AND_TESTED | `src/quantbot/research/validation.py` | `tests/unit/test_strategy_ml_validation.py` | `make test` | CPCV is not fully expanded. | Implement combinatorial purged CV. |
| PBO / deflated Sharpe approximation | IMPLEMENTED_AND_TESTED | `src/quantbot/research/overfitting.py` | `tests/unit/test_strategy_ml_validation.py` | `make test` | Approximate implementation only. | Validate formulas against reference examples. |
| Conservative cost model | IMPLEMENTED_AND_TESTED | `src/quantbot/execution/cost_model.py` | `tests/unit/test_cost_risk_compliance.py` | `make test` | Uses configured fee floor, not live account query. | Add live commission query in public/testnet-safe mode. |
| Event-driven backtester | IMPLEMENTED_AND_TESTED | `src/quantbot/backtest/engine.py` | `tests/integration/test_pipeline_backtest_ledger.py` | `make demo`; `labs/results/backtest/*` | Single-symbol demo only. | Add portfolio/multi-symbol testing. |
| Paper broker and fault injection | IMPLEMENTED_AND_TESTED | `src/quantbot/execution/paper_broker.py`, `src/quantbot/simulation/engine.py` | `tests/unit/test_broker_supervisor_kill.py`, `tests/fault/test_faults_and_recovery.py` | `make demo`; `labs/results/simulation/summary.json` | Fill realism is L1/synthetic fidelity only. | Add L2 fill-probability simulation. |
| Risk manager | IMPLEMENTED_AND_TESTED | `src/quantbot/risk/manager.py`, `src/quantbot/risk/kill_switch.py` | `tests/unit/test_cost_risk_compliance.py`, `tests/unit/test_broker_supervisor_kill.py` | `make test` | Some gates are simplified but fail closed. | Add per-symbol and session telemetry gates. |
| Sharia policy engine | IMPLEMENTED_AND_TESTED | `src/quantbot/compliance/policy.py`, `src/quantbot/compliance/screening.py` | `tests/unit/test_cost_risk_compliance.py` | `make test`; `config/asset-screening.example.yaml` | Policy engine is not a fatwa or certification. | Establish scholar-reviewed screening workflow. |
| SQLite ledger/recovery | IMPLEMENTED_AND_TESTED | `src/quantbot/adapters/sqlite/ledger.py` | `tests/integration/test_pipeline_backtest_ledger.py` | `make test`; `labs/results/demo.sqlite3` | Migration framework is minimal. | Add Alembic or versioned migration runner. |
| Monitoring and health | IMPLEMENTED_WITH_MOCKS | `src/quantbot/monitoring/`, `src/quantbot/ui/routes.py` | `tests/e2e/test_cli_ui.py` | `make test`; `/health/live`, `/health/ready`, `/metrics` | Local smoke only, no long-running soak. | Add runtime soak and Prometheus scrape tests. |
| CLI | IMPLEMENTED_AND_TESTED | `src/quantbot/cli/main.py` | `tests/e2e/test_cli_ui.py` | `quantbot --help`; `make demo` | Live dashboard is minimal Rich status rendering, not a full TUI. | Add interactive Rich live dashboard. |
| Web UI | IMPLEMENTED_WITH_MOCKS | `src/quantbot/ui/` | `tests/e2e/test_cli_ui.py` | FastAPI TestClient smoke | No browser visual test. | Add Playwright/local browser smoke. |
| LLM supervisor | IMPLEMENTED_WITH_MOCKS | `src/quantbot/supervisor/`, `src/quantbot/adapters/llm/` | `tests/unit/test_broker_supervisor_kill.py` | `make demo`; `supervisor_shadow.json` | Disabled/mock only; no external provider tested. | Add local/provider adapters behind strict schema. |
| Binance live public data | IMPLEMENTED_NOT_NETWORK_TESTED | `src/quantbot/adapters/binance_public/client.py` | architecture and smoke import only | Not network-tested | Network unavailable/undesired in CI; no private/order endpoints. | P1 public data soak test. |
| Binance Spot Testnet | DEFERRED | `src/quantbot/adapters/binance_testnet/README.md`, `docs/runbooks/testnet.md` | none | Not run | Requires credentials and explicit approval; disabled by default. | Add disabled adapter with mocked orders first. |
| Binance mainnet orders | NOT_APPLICABLE | none | `tests/architecture/test_architecture.py` | `make architecture-check`; no endpoint strings in source | Forbidden in P0. | Remains blocked until explicit multi-party approval. |
| PyArrow Parquet output | BLOCKED_WITH_REASON | `src/quantbot/data/datasets.py` | demo manifest | `dataset.parquet.NOT_WRITTEN` | PyArrow/fastparquet unavailable in sandbox. | Install optional research extras in dev environment. |
| Ruff/Mypy/Bandit/import-linter/pip-audit | BLOCKED_WITH_REASON | `pyproject.toml`, `Makefile` | command logs | `make lint`, `make typecheck`, `make security`, `make architecture-check` | Tools unavailable; network install unavailable. Secret scan and architecture script did run. | Run with dev extras in Codex/CI image. |
| Docker build | BLOCKED_WITH_REASON | `Dockerfile`, `compose.yaml` | command log | `make docker-build` | Docker command unavailable in sandbox. | Run on Docker-enabled host. |

## Executed checks

| Command | Result | Notes |
|---|---:|---|
| `make test` | PASS | 23 tests passed, 75% coverage, 2 ResourceWarning warnings from SQLite connection cleanup. |
| `make architecture-check` | PASS / partial | Architecture script PASS; import-linter NOT_RUN because unavailable. |
| `make security` | PASS / partial | Secret scan PASS; Bandit and pip-audit NOT_RUN because unavailable. |
| `make demo` | PASS | Offline synthetic -> dataset -> ML -> rules/ML backtests -> simulation -> report -> supervisor shadow. |
| `make build` | PASS | Wheel and sdist created. |
| `pip install --force-reinstall --no-deps dist/*.whl` | PASS | Installed wheel in current environment. |
| `quantbot --help` | PASS | Console entry point available. |
| `make lint` | NOT_RUN | Ruff unavailable. |
| `make typecheck` | NOT_RUN | Mypy unavailable. |
| `make docker-build` | NOT_RUN | Docker unavailable. |
