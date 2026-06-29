# Quantbot Full Project Documentation

Last updated: 2026-06-29

## Executive Summary

Quantbot is an offline-first Binance Spot research and paper-simulation platform.  Its purpose is to test whether any spot-only strategy has durable evidence of net edge after fees, slippage assumptions, validation discipline, compliance constraints, and fail-closed safety gates.

It is not a live trading bot.  It does not contain a Binance mainnet order path.  It does not certify Sharia compliance, provide investment advice, or claim profitability.  The default operational answer under uncertainty is abstention.

The current project verdict is:

- Platform: `CONDITIONAL_GO` for offline research, replay, backtesting, paper simulation, reporting, and evidence collection.
- Live deployment: blocked.
- High-frequency 5-minute LSTM/All4One/One4All strategies: not promoted; latest 30-day holdout failed the required positive-return, wins-greater-than-losses, and two-trades-per-day conditions.
- Slow monthly regime rotation: strongest current research baseline, but still sparse, concentrated, and not deployable without further stress testing.
- Compliance mode: research-only or explicitly configured policy modes; missing or stale screening fails closed.

Primary reading:

- `README.md`: install, core commands, quick repository map.
- `ARCHITECTURE.md`: shortest architecture summary.
- `docs/research/feasibility-report.md`: original feasibility verdict.
- `docs/experiences/README.md`: durable experiment memory index.
- `latex-publication/main.pdf`: academic paper generated from the research record.

## Non-Negotiable Safety Boundary

Quantbot preserves a strict authority chain:

```text
MarketEvent
  -> FeatureSnapshot
  -> SignalProposal
  -> OrderIntent
  -> RiskDecision
  -> ShariaComplianceDecision
  -> KillSwitchDecision
  -> ExecutionPolicyDecision
  -> ApprovedPaperOrder
  -> BrokerPort
```

The safety rules are:

- Strategies emit `SignalProposal`; they do not construct broker-native orders.
- Only `ApprovedPaperOrder` may reach `BrokerPort`.
- Execution is paper-only in P0.
- Unknown execution state blocks further action until reconciliation.
- Risk, compliance, stale data, stale screening, model mismatch, and kill-switch state fail closed.
- LLM supervision is shadow-only and cannot place, size, cancel, resume, loosen risk, or change compliance.
- Binance mainnet order submission is out of scope and must not be added.

Detailed references:

- `docs/adr/0001-no-mainnet.md`
- `docs/architecture/risk-and-kill-switch.md`
- `docs/architecture/execution-and-reconciliation.md`
- `src/quantbot/risk/AGENTS.md`
- `src/quantbot/execution/AGENTS.md`
- `src/quantbot/supervisor/AGENTS.md`

## Repository Map

Top-level directories:

| Path | Purpose |
|---|---|
| `src/quantbot/` | Application source code. |
| `tests/` | Unit, integration, architecture, fault, and e2e tests. |
| `config/` | Example and local YAML configs for research, policy, providers, portfolio, permissiveness, and stressed modes. |
| `data/` | Local replay, dataset, and kline storage.  Large data is local artifact material. |
| `labs/` | Checkpoints, notebooks, result JSON/CSV/plots, coverage, and generated experiment artifacts. |
| `docs/` | Architecture, compliance, research, runbooks, testing, experience memory, and execution plans. |
| `scripts/` | Research runners, training scripts, validators, demo generator, and utility scripts. |
| `latex-publication/` | Academic paper source, generated figures/tables, and compiled PDF. |
| `dist/` | Local package build output. |

Important root files:

| File | Purpose |
|---|---|
| `AGENTS.md` | Required working rules for agents and contributors. |
| `README.md` | Quickstart and command list. |
| `ARCHITECTURE.md` | Minimal architecture summary. |
| `QUALITY.md` | Capability matrix and historical check results. |
| `PLANS.md` | ExecPlan protocol. |
| `Makefile` | Common validation, demo, build, and report commands. |
| `pyproject.toml` | Package metadata, dependencies, optional extras, pytest/ruff/mypy/import-linter config. |

## Package Architecture

The code follows a ports-and-adapters shape:

```text
domain <- application <- ports <- adapters <- interfaces
```

Module responsibilities:

| Module | Role |
|---|---|
| `quantbot.domain` | Pure stdlib domain objects: events, market state, account, orders, signals, decisions. |
| `quantbot.application` | Approval workflow orchestration and application services. |
| `quantbot.ports` | Interfaces for broker, clock, ledger, market data, model, notifier, and supervisor. |
| `quantbot.adapters` | Concrete I/O adapters: synthetic data, replay, SQLite, public Binance data, Parquet, LLM provider adapters. |
| `quantbot.config` | YAML loading, schema validation, and config hashing. |
| `quantbot.data` | Replay-to-dataset construction, features, labels, manifests, order book, data quality. |
| `quantbot.strategy` | Transparent and meta-labeled signal proposals. |
| `quantbot.research` | Public-data research workflows, optimizers, validation, overfitting diagnostics, strategy-family experiments. |
| `quantbot.ml` | Baseline model, calibration, decision utility, inference, registry, drift, training helpers. |
| `quantbot.backtest` | Event-driven research backtester and result summaries. |
| `quantbot.simulation` | Paper-simulation engine and fault scenarios. |
| `quantbot.execution` | Conservative cost model, fills, paper broker, reconciliation, reservations. |
| `quantbot.risk` | Limits, sizing, kill switch, deterministic fail-closed risk manager. |
| `quantbot.compliance` | Policy engine, screening, and manipulation checks. |
| `quantbot.supervisor` | Shadow-only LLM supervisor schemas, summaries, policies, runner. |
| `quantbot.monitoring` | Health, alerts, metrics, logging. |
| `quantbot.reporting` | Charts, reports, and digest generation. |
| `quantbot.portfolio` | Local portfolio valuation from user-entered quantities and public prices. |
| `quantbot.cli` | Typer CLI and Rich dashboard rendering. |
| `quantbot.ui` | Local FastAPI UI, routes, view model, templates, static assets. |

Architecture references:

- `docs/architecture/system.md`
- `docs/architecture/event-model.md`
- `docs/architecture/accounting.md`
- `docs/architecture/ml-lifecycle.md`
- `docs/architecture/supervisor.md`
- `docs/diagrams/`

## Installation And Quickstart

Install editable:

```bash
python -m pip install -e . --no-build-isolation
quantbot --help
```

Run the complete offline demo:

```bash
make demo
```

The demo:

1. generates deterministic synthetic market events;
2. builds a dataset;
3. trains a baseline model;
4. evaluates the model;
5. runs rules and ML backtests;
6. runs fault-injected paper simulation;
7. writes a SQLite ledger;
8. builds local reports and artifacts.

Useful commands:

```bash
make test
make architecture-check
make security
make demo
quantbot system health --config config/base.example.yaml
quantbot system doctor --config config/base.example.yaml
quantbot system artifacts
quantbot ui serve --config config/base.example.yaml --host 127.0.0.1 --port 8000
```

TeX publication:

```bash
cd latex-publication
make pdf
```

## Configuration

Configuration files live in `config/`.

| File | Purpose |
|---|---|
| `base.example.yaml` | Baseline local config. |
| `research.example.yaml` | Offline research and paper-simulation config. |
| `conservative.example.yaml` | More restrictive risk posture. |
| `stressed.example.yaml` | Fault/stress configuration. |
| `providers.example.yaml` | External provider settings skeleton. |
| `secrets.example.yaml` | Example shape only; do not commit real secrets. |
| `asset-screening.example.yaml` | Conditional asset-screening example. |
| `asset-screening.public-research.example.yaml` | Public research candidate screening example. |
| `portfolio.example.yaml` | Portfolio valuation template. |
| `portfolio.local.yaml` | Local user portfolio values; keep personal details private. |
| `permissiveness.*.yaml` | Research-only permissiveness profiles. |
| `dynamic-trend.research.yaml` | Dynamic trend validation profile. |
| `live-test-15m.yaml` | Paper live-test style configuration. |

Config hashes are part of model and dataset evidence.  Treat config changes as experimental degrees of freedom and document them in the relevant experience file.

## Data Model And Data Flow

Data sources:

- Synthetic deterministic events for offline demos.
- Replay files under `data/replays/`.
- Public Binance Spot market data for research downloads and scans.
- Local kline snapshots under `data/klines/` for heavier research scripts.

Data lifecycle:

1. `MarketEvent` records event identity, source, timestamps, sequence IDs, trace/correlation IDs, replay flag, and payload checksum.
2. Order-book and candle transformations produce feature snapshots.
3. Dataset builders write CSV/manifests under `data/datasets/`.
4. Models train from datasets and record metadata under `labs/checkpoints/`.
5. Backtests and simulations write summaries, trades, charts, and ledgers under `labs/results/`.

Detailed references:

- `docs/architecture/event-model.md`
- `src/quantbot/data/datasets.py`
- `src/quantbot/data/features.py`
- `src/quantbot/data/labels.py`
- `src/quantbot/data/manifests.py`
- `src/quantbot/data/quality.py`
- `data/README.md`

## Strategy And Research Program

The project started from a conservative feasibility assessment: no-trade is always a valid benchmark, high-frequency income claims are rejected, and live deployment requires evidence that has not yet been obtained.

Strategy families explored:

- transparent abstention-heavy volatility breakout;
- tabular meta-label filters;
- public-data universe ranking;
- cross-pair volume/perturbation;
- dip/peak cross-pair ML;
- All4One multi-pair candidate selection;
- One4All shared ten-pair LSTM;
- false-min/false-max retraining;
- first-touch and after-min labels;
- expected-net and tail-loss outcome heads;
- market-breadth blacklist filters;
- weekly retraining and causal threshold selection;
- slow monthly regime rotation.

Current research conclusion:

- Validation-tuned intraday strategies can look strong.
- Frozen intraday walk-forward and latest 30-day holdout tests usually failed.
- Sparse precision pockets exist, but widening them to two trades per day made expectancy negative.
- Exact min/max labels are weak tradeable targets.
- Binary +30 bps touch labels hide large timeout-loss tails.
- Slow monthly regime rotation is the most robust research baseline, but still not a deployment candidate.

Primary research references:

- `docs/experiences/strategy-research-results.md`
- `docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md`
- `docs/experiences/lstm-predictable-targets-literature-2026-06-29.md`
- `docs/research/all-strategies-and-results-through-2026-06-28.md`
- `docs/research/strategy-results-conclusion.md`
- `docs/research/rejected-approaches.md`
- `latex-publication/main.pdf`

## Machine Learning Lifecycle

P0 production-shaped ML is intentionally modest: CPU-friendly tabular meta-labels, dataset/config hashes, feature schema tracking, calibration metrics, abstention thresholds, and drift checks.

The research branch additionally contains many experimental deep-learning scripts.  These scripts are research artifacts, not production order authority.  Important constraints:

- ML targets must represent net edge, tradeable barrier events, expected utility, or meta-labels.
- AUC or precision on a label is insufficient; paper-simulator performance after fees and path ordering matters.
- Thresholds selected on validation must be frozen before holdout.
- Model mismatch, missing metadata, stale model, or drift should fail closed.
- ML code must never bypass risk, compliance, kill switch, or execution-policy gates.

Useful files:

- `docs/architecture/ml-lifecycle.md`
- `src/quantbot/ml/AGENTS.md`
- `src/quantbot/ml/`
- `src/quantbot/research/validation.py`
- `src/quantbot/research/overfitting.py`
- `scripts/train_one4all_false_minmax_lstm.py`
- `scripts/train_one4all_first_touch_best_peak_lstm.py`
- `scripts/run_one4all_30d_holdout_calibrated.py`

## Backtesting, Paper Simulation, And Execution

Backtesting and simulation are separate but related:

- `quantbot.backtest` evaluates strategy/model behavior over replayed events.
- `quantbot.simulation` adds paper broker behavior and fault scenarios.
- `quantbot.execution` owns costs, fills, reconciliation, reservations, and paper broker behavior.

Execution constraints:

- Paper broker supports partial, missed, rejected, stale, and unknown statuses.
- Idempotent client order IDs are required.
- Timeout means unknown execution state.
- Unknown execution state blocks new orders until reconciled.
- Cost modeling uses conservative fee assumptions and must not silently improve a no-go into a go.

References:

- `docs/architecture/execution-and-reconciliation.md`
- `docs/runbooks/unknown-order.md`
- `docs/runbooks/restore-ledger.md`
- `src/quantbot/execution/`
- `src/quantbot/backtest/`
- `src/quantbot/simulation/`

## Risk, Kill Switch, And Capital Preservation

Risk behavior is deterministic and fail-closed.

Risk responsibilities:

- exposure and notional limits;
- inventory and no-sell-beyond-inventory checks;
- stale data and unknown-state gates;
- Decimal accounting;
- kill-switch state;
- paper-order approval gating.

Kill-switch behavior:

1. block new entries;
2. stop strategy emissions;
3. cancel only safely known unfilled entries in modes that support cancel;
4. reconcile state;
5. choose `HOLD_AND_HALT`, `BOUNDED_EXIT`, or `MANUAL_REVIEW_REQUIRED`.

References:

- `docs/architecture/risk-and-kill-switch.md`
- `docs/runbooks/kill-switch.md`
- `docs/runbooks/stale-data.md`
- `src/quantbot/risk/`

## Compliance And Asset Screening

The compliance layer is a configurable policy engine, not a fatwa.

Supported policy positions:

| Position | Software mode | Behavior |
|---|---|---|
| Strict/prohibitive | `strict_block_all_crypto` | All proposals denied. |
| Conditional permissibility | `conditional_allowlist` | Only explicitly screened, non-expired, allowed assets can pass. |
| Research-only | `research_only_no_orders` | Analysis and paper research only; orders denied. |

Screening requirements in conditional mode:

- authority/source;
- screening date;
- expiry;
- status;
- stablecoin status;
- reason;
- evidence reference;
- prohibited-activity flags.

Missing, expired, ambiguous, or prohibited entries fail closed.  Public-data universe scans may generate `needs_scholar_review` lists, but those lists are not approval.

References:

- `docs/compliance/scholarly-positions.md`
- `docs/compliance/screening-process.md`
- `docs/compliance/technical-policy-mapping.md`
- `src/quantbot/compliance/`

## LLM Supervisor

The supervisor is shadow-only.

Allowed actions:

- `NO_CHANGE`
- `RECOMMEND_PAUSE`
- `RECOMMEND_HALT`
- `REQUEST_HUMAN`
- `ANNOTATE_REGIME`
- `TIGHTEN_RISK_RECOMMENDATION`

Forbidden actions:

- place orders;
- size orders;
- cancel orders directly;
- resume trading;
- loosen risk;
- alter compliance;
- import broker adapters.

Provider support includes a mock provider and OCA adapter.  OCA config and tokens live outside the repository by default under `~/cache/OCAStarter/`.

References:

- `docs/architecture/supervisor.md`
- `src/quantbot/supervisor/`
- `src/quantbot/adapters/llm/`

## CLI And UI

The CLI entry point is:

```bash
quantbot
```

Command groups:

- `research`
- `config`
- `data`
- `dataset`
- `train`
- `backtest`
- `simulation`
- `paper`
- `portfolio`
- `report`
- `ledger`
- `system`
- `supervisor`
- `ui`

The UI is local-operations only:

```bash
quantbot ui serve --config config/base.example.yaml --host 127.0.0.1 --port 8000
```

It shows run summaries, artifact presence, latest universe candidates, ledger counts, and panic audit state.  It cannot submit exchange orders.

References:

- `src/quantbot/cli/main.py`
- `src/quantbot/ui/`
- `tests/e2e/test_cli_ui.py`

## Reports, Artifacts, And Publication

Common artifact locations:

| Path | Contents |
|---|---|
| `labs/results/` | Backtest/simulation summaries, CSVs, plots, coverage, SQLite demo ledger. |
| `labs/checkpoints/` | Trained baseline and research model artifacts. |
| `labs/notebooks/` | Research notebooks and visual audits. |
| `data/datasets/` | Built datasets and manifests. |
| `data/replays/` | Replay event files. |
| `latex-publication/` | Paper source, bibliography, figures, tables, PDF. |

Publication:

- Source: `latex-publication/main.tex`
- PDF: `latex-publication/main.pdf`
- Figures: `latex-publication/figures/`
- Tables: `latex-publication/tables/`
- Asset generator: `latex-publication/scripts/generate_publication_assets.py`
- Build command: `cd latex-publication && make pdf`

The current paper is framed as a negative empirical study: intraday crypto sequence models failed under chronological validation, while slow rotation remains only a research baseline.

## Testing And Quality

Core commands:

```bash
make test
make architecture-check
make security
make demo
```

Test structure:

| Path | Purpose |
|---|---|
| `tests/unit/` | Domain, strategy, compliance, risk, ML, public workflow, research unit coverage. |
| `tests/integration/` | Pipeline, backtest, and ledger integration. |
| `tests/fault/` | Fault and recovery behavior. |
| `tests/e2e/` | CLI/UI smoke behavior. |
| `tests/architecture/` | Dependency and forbidden-path checks. |

Quality references:

- `QUALITY.md`
- `docs/testing/strategy.md`
- `docs/testing/evidence.md`
- `scripts/architecture_check.py`
- `scripts/secret_scan.py`

## Contributor Workflow

For substantial changes:

1. Read `AGENTS.md`.
2. Read task-specific docs listed in `AGENTS.md`.
3. Create or update an active ExecPlan under `docs/exec-plans/active/`.
4. Make small scoped changes.
5. Run relevant checks.
6. Update docs/tests/experience memory.
7. Record evidence in the ExecPlan.

Experience memory protocol:

- Strategy experiments, backtests, data downloads, model training, tuning runs, paper simulations, architecture lessons, and rejected approaches must update `docs/experiences/`.
- Negative results are first-class knowledge.
- Link source artifacts instead of relying on terminal output.

ExecPlan references:

- `PLANS.md`
- `docs/exec-plans/active/`
- `docs/exec-plans/completed/`
- `docs/experiences/README.md`

## Common Workflows

### Run the Offline Demo

```bash
make demo
quantbot system artifacts
```

### Validate Architecture And Safety

```bash
make architecture-check
make security
```

### Build A Synthetic Dataset

```bash
quantbot data generate-synthetic --out data/replays/demo_events.jsonl.gz --seed 42 --n 600
quantbot dataset build --events data/replays/demo_events.jsonl.gz --out data/datasets/demo
```

### Train And Evaluate A Baseline

```bash
quantbot train baseline --dataset data/datasets/demo/dataset.csv --out labs/checkpoints/baseline
quantbot evaluate --dataset data/datasets/demo/dataset.csv --model labs/checkpoints/baseline/model.joblib --out labs/results/evaluation
```

### Run Paper Backtest And Simulation

```bash
quantbot backtest run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/backtest
quantbot simulation run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/simulation
```

### Build The Academic Paper

```bash
cd latex-publication
make pdf
```

## Known Limitations

- No proof of profitability.
- No live mainnet execution.
- No automated Sharia certification.
- Candle-level research cannot model live queue position, spread capture, latency, missed fills, or exchange outages.
- Public Binance data adapters are not a private/order API.
- Many deep-learning scripts are research artifacts and may be expensive or environment-sensitive.
- Some quality tools may be unavailable unless dev extras are installed.
- The slow rotation baseline is sparse and concentrated.
- Intraday LSTM and All4One/One4All strategies are not promoted after the latest holdout failures.

## Decision Matrix

| Question | Current Answer |
|---|---|
| Is the platform useful for offline research? | Yes, conditional on preserving safety constraints. |
| Is the high-frequency intraday LSTM strategy deployable? | No. |
| Did the latest 30-day holdout meet the requested two-trades-per-day positive profile? | No. |
| Is slow monthly rotation the current best research baseline? | Yes, but not deployable. |
| Can the LLM supervisor trade? | No. |
| Can the system place Binance mainnet orders? | No, and it must not gain that path. |
| Can public-data scans approve assets? | No; they only produce review candidates. |

## Where To Go Next

If you want to understand the platform:

1. `README.md`
2. `ARCHITECTURE.md`
3. `docs/full-project.md`
4. `docs/architecture/system.md`

If you want to continue strategy research:

1. `docs/experiences/README.md`
2. `docs/experiences/strategy-research-results.md`
3. `docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md`
4. `docs/research/rejected-approaches.md`

If you want to work on safety:

1. `docs/architecture/risk-and-kill-switch.md`
2. `docs/architecture/execution-and-reconciliation.md`
3. `docs/compliance/screening-process.md`
4. `tests/architecture/test_architecture.py`

If you want to update the paper:

1. `latex-publication/README.md`
2. `latex-publication/main.tex`
3. `latex-publication/scripts/generate_publication_assets.py`
4. `latex-publication/main.pdf`
