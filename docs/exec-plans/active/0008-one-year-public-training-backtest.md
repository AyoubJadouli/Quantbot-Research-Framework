# ExecPlan 0008 One-Year Public Training Backtest

Objective: download one year of public Binance 1m candles, train/validate research-only models, and backtest them on historical replay data.

Scope:
- public Binance kline data only;
- default to the current SOL/USDT research target, with CLI support for explicit symbols or top-USDT universe selection;
- one-year 1m timeframe by default;
- per-symbol datasets and models to avoid forcing large combined top-100 data into memory;
- chronological train/validation split through the existing baseline model workflow;
- ML replay backtest per symbol using the same approval/risk path as existing research backtests;
- consolidated run summary and artifact manifest.

Non-goals:
- no signed exchange endpoint;
- no account balance fetch;
- no mainnet order submission;
- no live trading;
- no halal approval;
- no profitability claim.

Safety constraints:
- output is research-only and overfit-prone;
- backtest uses paper broker only;
- unknown or unscreened assets still fail closed in the approval path;
- candles cannot prove queue-position or live fill quality.

Implementation milestones:
- [x] one-year research workflow;
- [x] CLI command;
- [x] tests;
- [x] one-year SOL/USDT download/train/validate/backtest;
- [x] verification evidence.

Evidence:
- Added CLI command: `quantbot research year-public`.
- Added workflow: `run_public_history_research`.
- Added progress reporting for paged public kline downloads.
- One-year SOL/USDT run:
  - command: `quantbot research year-public --symbols SOLUSDT --lookback-days 365 --limit-per-symbol 525600 --out labs/results/public_1y_research --replay-dir data/replays/public_1y --dataset-dir data/datasets/public_1y --model-dir labs/checkpoints/public_1y --backtest-dir labs/results/backtest_public_1y`
  - candle window: `2025-06-21T04:18:00+00:00` through `2026-06-21T04:17:00+00:00`
  - rows: `525600`
  - replay: `data/replays/public_1y/SOLUSDT_1m.jsonl.gz`
  - dataset: `data/datasets/public_1y/SOLUSDT/dataset.csv`
  - model: `labs/checkpoints/public_1y/SOLUSDT/model.joblib`
  - validation metrics: `auc=0.7217058241666667`, `brier=0.07638148043664805`, `precision=0.38461538461538464`, `recall=0.006565988181221274`, `f1=0.012911555842479019`, `rows=157680`
  - backtest: `total_return_bps=-1.711125900000221`, `max_drawdown_bps=4.269680899999795`, `orders=8`, `fills=8`, `buy_hold_return_bps=-4761.938652053234`
  - conclusion: validation ranking signal exists, but backtest net return is negative after costs; not deployable.
- Verification:
  - `.venv/bin/python -m pytest -o addopts='' tests/unit/test_public_market_workflow.py tests/e2e/test_cli_ui.py -q` passed: `6 passed`.
  - `make PYTHON=.venv/bin/python test` passed: `39 passed`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` passed: `architecture_check=PASS`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` passed: `secret_scan=PASS`, `pip-audit` found no known vulnerabilities.
