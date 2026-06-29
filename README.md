# Quantbot Research Framework

Quantbot is a research framework for testing Binance Spot-only strategy ideas under conservative fees, chronological validation, compliance gates, and fail-closed paper simulation.

It is not a live trading bot.  It does not contain a Binance mainnet order path.  It does not claim profitability, Sharia certification, legal advice, tax advice, or investment advice.

The current status is research-only:

- Offline research and paper simulation: `CONDITIONAL_GO`
- Live deployment: blocked
- 5-minute All4One/One4All LSTM strategies: not promoted after the latest 12-month train / 3-month calibration / 30-day holdout failure
- Slow monthly regime rotation: strongest current research baseline, still sparse and not deployable
- Default action under uncertainty: abstain

For the full project map, read [`docs/full-project.md`](docs/full-project.md).

## Core Principles

1.  Research comes before trading.
2.  No-trade is always a valid benchmark.
3.  Every strategy must survive fees, stops, timeouts, stale data checks, compliance, and chronological validation.
4.  Validation pockets are hypotheses, not evidence of deployment readiness.
5.  Unknown execution state, stale screening, model mismatch, stale data, and unreconciled balances fail closed.
6.  LLM supervision is shadow-only.
7.  Mainnet order submission is forbidden in this project.

## Safety Boundary

The approval path is intentionally narrow:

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

```mermaid
flowchart LR
    A[MarketEvent] --> B[FeatureSnapshot]
    B --> C[SignalProposal]
    C --> D[OrderIntent]
    D --> E{RiskDecision}
    E -->|deny| NT1[NO_TRADE]
    E -->|allow| F{ShariaComplianceDecision}
    F -->|deny or stale| NT2[NO_TRADE]
    F -->|allow| G{KillSwitchDecision}
    G -->|halt| NT3[NO_TRADE]
    G -->|allow| H{ExecutionPolicyDecision}
    H -->|deny or unknown state| NT4[NO_TRADE]
    H -->|paper only| I[ApprovedPaperOrder]
    I --> J[BrokerPort]
    J --> K[PaperBroker]
```

Strategies and models emit proposals.  They do not construct broker-native orders.  Only `ApprovedPaperOrder` may reach the broker port, and the P0 broker is paper-only.

Read:

- [`ARCHITECTURE.md`](ARCHITECTURE.md)
- [`docs/architecture/risk-and-kill-switch.md`](docs/architecture/risk-and-kill-switch.md)
- [`docs/architecture/execution-and-reconciliation.md`](docs/architecture/execution-and-reconciliation.md)
- [`docs/adr/0001-no-mainnet.md`](docs/adr/0001-no-mainnet.md)

## Repository Layout

| Path | Purpose |
|---|---|
| `src/quantbot/` | Framework source code. |
| `tests/` | Unit, integration, fault, e2e, and architecture tests. |
| `config/` | Example research, policy, provider, portfolio, and permissiveness configs. |
| `scripts/` | Research runners, training scripts, validation tools, and demos. |
| `docs/` | Architecture, compliance, research reports, runbooks, experience memory, and ExecPlans. |
| `docs/full-project.md` | End-to-end project guide. |
| `docs/experiences/` | Durable memory for experiments and negative results. |
| `data/` | Local datasets/replays/kline payloads. Ignored except README/placeholders. |
| `labs/` | Local checkpoints/results/notebooks. Results/checkpoints are ignored. |
| `latex-publication/` | Academic paper source, figures, tables, and PDF. |

## Install

Use Python 3.11 to 3.13.

```bash
python -m pip install -e . --no-build-isolation
quantbot --help
```

Optional extras:

```bash
python -m pip install -e ".[dev]" --no-build-isolation
python -m pip install -e ".[research,torch]" --no-build-isolation
```

## First Run

Run the offline deterministic demo:

```bash
make demo
```

The demo creates synthetic replay events, builds a dataset, trains a baseline model, evaluates it, runs rules and ML backtests, runs a fault-injected paper simulation, writes a SQLite ledger, and builds local reports.

Inspect artifacts:

```bash
quantbot system artifacts
quantbot system health --config config/base.example.yaml
quantbot system doctor --config config/base.example.yaml
```

## Research Workflow

Use this project as a research framework, not a signal factory.

1.  Start with a hypothesis.
2.  Define a tradeable target: net return, target-before-stop, expected utility, downside tail, or meta-label.
3.  Build data with chronological boundaries.
4.  Train only on past data.
5.  Select thresholds only on calibration data.
6.  Freeze the profile.
7.  Evaluate unseen walk-forward or holdout data.
8.  Compare against no-trade, hold, simple momentum, and cost-aware baselines.
9.  Record both positive and negative results in `docs/experiences/`.
10. Keep the strategy research-only unless it passes promotion gates.

```mermaid
flowchart TD
    H[Hypothesis] --> T[Tradeable target]
    T --> D[Chronological dataset]
    D --> TR[Train on past data]
    TR --> C[Calibrate thresholds]
    C --> F[Freeze profile]
    F --> OOS[Walk-forward or holdout]
    OOS --> B[Compare baselines]
    B --> E[Record evidence]
    E --> DEC{Promotion gates passed?}
    DEC -->|no| N[Keep research-only]
    DEC -->|yes| P[Paper-shadow review]
    P --> R[Risk, compliance, security, and operations review]
```

Current research memory:

- [`docs/experiences/README.md`](docs/experiences/README.md)
- [`docs/experiences/strategy-research-results.md`](docs/experiences/strategy-research-results.md)
- [`docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md`](docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md)
- [`docs/research/rejected-approaches.md`](docs/research/rejected-approaches.md)

## Latest Strategy Verdict

The latest high-frequency intraday result is negative.

The final One4All LSTM holdout protocol used:

- 5-minute candles
- 10 spot pairs
- 12 months training
- 3 months calibration
- latest 30 days holdout
- 4-hour decision window
- 30 bps target condition
- minimum 60 holdout trades for the two-trades-per-day requirement

Outcome:

- after-min primary holdout: negative
- high-coverage after-min holdout: negative
- sell30-outcome holdout: negative
- accepted-candidate precision collapsed from calibration to holdout
- timeout losses dominated binary target-touch wins

Decision: do not promote intraday All4One/One4All LSTM strategies.

The slow monthly regime-rotation family remains the strongest research baseline, but it is too sparse and concentrated for deployment.

## Research-To-Production Ladder

Quantbot should move toward production only by passing gates.  Skipping gates is a safety failure.

| Stage | Purpose | Required Evidence | Status |
|---|---|---|---|
| `R0` hypothesis | Define idea and target | Written hypothesis, no code authority | Active |
| `R1` offline replay | Deterministic local tests | Dataset manifest, config hash, baseline comparison | Active |
| `R2` validation | Tune on past validation only | Chronological split, costs, no-trade benchmark | Active |
| `R3` frozen holdout | Test unseen data | Positive net return, wins > losses, drawdown acceptable | Intraday LSTM failed |
| `R4` walk-forward | Repeated causal selection | Multiple positive unseen folds, no brittle threshold | Not passed |
| `R5` paper shadow | Live public data, paper only | Reconciliation, stale-data gates, kill-switch evidence | Limited research |
| `R6` production review | Human governance | Security, legal/tax, exchange, compliance, scholar review | Blocked |
| `R7` live trading | Real orders | Not in this repository | Forbidden |

Production readiness would require sustained out-of-sample evidence, live public-data soak tests, operational monitoring, incident runbooks, security review, legal/tax review, exchange integration review, and scholar-approved asset screening.  None of that converts this repository into a mainnet order bot.

```mermaid
flowchart LR
    R0[R0 Hypothesis] --> R1[R1 Offline replay]
    R1 --> R2[R2 Validation]
    R2 --> R3{R3 Frozen holdout}
    R3 -->|failed for intraday LSTM| STOP[Stay research-only]
    R3 -->|pass| R4[R4 Walk-forward]
    R4 --> R5[R5 Paper shadow]
    R5 --> R6[R6 Production review]
    R6 --> BLOCKED[Live trading remains outside this repo]
```

## Common Commands

Validate the project:

```bash
make architecture-check
make test
make security
```

Run demo and reports:

```bash
make demo
make backtest
make simulation
make report
```

Build public-data research datasets:

```bash
quantbot data download-public --symbols BTCUSDT,ETHUSDT,SOLUSDT --interval 1m --limit 1000
quantbot dataset build-public --symbols BTCUSDT,ETHUSDT,SOLUSDT --interval 1m
```

Train and evaluate a baseline:

```bash
quantbot train baseline --dataset data/datasets/demo/dataset.csv --out labs/checkpoints/baseline
quantbot evaluate --dataset data/datasets/demo/dataset.csv --model labs/checkpoints/baseline/model.joblib --out labs/results/evaluation
```

Run paper simulation:

```bash
quantbot backtest run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/backtest
quantbot simulation run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/simulation
```

Run the local UI:

```bash
quantbot ui serve --config config/base.example.yaml --host 127.0.0.1 --port 8000
```

Build the paper:

```bash
cd latex-publication
make pdf
```

## Experiment Documentation Rules

For every strategy experiment, backtest, data download, training run, tuning run, paper simulation, architecture lesson, or rejected approach:

1.  Update or create a file in `docs/experiences/`.
2.  Record exact dates, parameters, periods, commands, returns, fills, wins/losses, and artifacts.
3.  Mark validation-tuned results clearly.
4.  Record negative results.
5.  Link artifacts rather than relying on terminal output.
6.  Keep conclusions research-only unless promotion gates pass.

For substantial work, create or update an ExecPlan under `docs/exec-plans/active/`.

## Compliance Model

The compliance layer is a policy engine, not a religious ruling.

Modes:

- `strict_block_all_crypto`
- `conditional_allowlist`
- `research_only_no_orders`

Conditional mode requires explicit asset screening with source, date, expiry, status, reason, and evidence.  Missing, stale, ambiguous, or prohibited screening fails closed.  Public universe scans produce review candidates only; they are not approval.

```mermaid
flowchart TD
    P[Signal proposal] --> M{Policy mode}
    M -->|strict_block_all_crypto| D1[Denied]
    M -->|research_only_no_orders| D2[Paper research only]
    M -->|conditional_allowlist| S{Screening valid?}
    S -->|missing| D3[Denied]
    S -->|expired| D4[Denied]
    S -->|prohibited or ambiguous| D5[Denied]
    S -->|approved and current| R[Continue to risk and execution policy]
```

Read:

- [`docs/compliance/scholarly-positions.md`](docs/compliance/scholarly-positions.md)
- [`docs/compliance/screening-process.md`](docs/compliance/screening-process.md)
- [`src/quantbot/compliance/AGENTS.md`](src/quantbot/compliance/AGENTS.md)

## LLM Supervisor

The LLM supervisor can summarize, annotate, and recommend caution.  It cannot trade.

Allowed actions:

- `NO_CHANGE`
- `RECOMMEND_PAUSE`
- `RECOMMEND_HALT`
- `REQUEST_HUMAN`
- `ANNOTATE_REGIME`
- `TIGHTEN_RISK_RECOMMENDATION`

Forbidden actions:

- place orders
- size orders
- cancel orders directly
- resume trading
- loosen risk
- alter compliance
- import broker adapters

Read [`docs/architecture/supervisor.md`](docs/architecture/supervisor.md).

## Git And Privacy Hygiene

The repository is prepared for Git, but generated data and private state must stay out.

Ignored by default:

- `.env`
- local portfolio files
- virtual environments
- caches
- build output
- generated datasets/replays/klines
- labs results/checkpoints/data
- model weights
- local logs

Trackable:

- source code
- tests
- docs
- config examples
- notebooks with cleared outputs
- LaTeX paper source and small publication artifacts

Before initializing or committing:

```bash
git init
git status --short
git check-ignore -v .env .venv/ data/replays/demo_events.jsonl.gz labs/results/coverage.json
.venv/bin/python scripts/secret_scan.py .
```

Do not commit credentials, personal paths, raw data payloads, large experiment outputs, or local portfolio values.

## Publication

The academic paper is under `latex-publication/`.

Important files:

- `latex-publication/main.tex`
- `latex-publication/references.bib`
- `latex-publication/scripts/generate_publication_assets.py`
- `latex-publication/main.pdf`

The paper is framed as a negative empirical study of intraday crypto sequence models under chronological validation.  It is anonymized and rebuilds without the deleted heavy `labs/results` payloads.

## Quality Status

Recent checks after documentation/privacy cleanup:

- `secret_scan=PASS`
- LaTeX paper rebuilds
- publication asset generator compiles
- generated `data/` and `labs/results/` payloads removed

For the broader historical capability matrix, read [`QUALITY.md`](QUALITY.md).

## Known Limitations

- No profitability proof.
- No live execution.
- No Binance mainnet order path.
- No automated Sharia certification.
- Candle-level backtests cannot model queue position, latency, missed fills, or live exchange outages.
- Many deep-learning scripts are research artifacts, not production services.
- Some checks require optional dev tooling.
- Deleted local data/results must be regenerated or reacquired for heavy research reruns.

## Where To Start

New contributor:

1.  Read this README.
2.  Read [`docs/full-project.md`](docs/full-project.md).
3.  Run `make demo`.
4.  Run `make architecture-check`.
5.  Read [`docs/experiences/README.md`](docs/experiences/README.md).

Researcher:

1.  Start from an ExecPlan.
2.  Use chronological splits.
3.  Compare to no-trade and simple baselines.
4.  Record all results in `docs/experiences/`.

Production reviewer:

1.  Verify there is no mainnet order path.
2.  Review risk/compliance/execution boundaries.
3.  Require out-of-sample evidence and operational soak tests.
4.  Keep live trading blocked unless governance explicitly changes outside this P0 scope.
