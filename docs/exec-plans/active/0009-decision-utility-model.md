# ExecPlan 0009 Decision Utility Model

Objective: create a richer universal pair model that uses mathematical indicators and selects model/threshold candidates with a custom loss based on the full paper decision pipeline.

Scope:
- add pair-normalized indicator features usable across symbols;
- keep the existing baseline model compatible;
- add a research-only decision-utility model trainer;
- score candidates through the existing backtest/approval/paper broker path;
- run small replay trials before the full one-year SOL/USDT backtest;
- record model metadata, candidate loss, and backtest evidence.

Non-goals:
- no live trading;
- no signed exchange endpoint;
- no order-path changes;
- no bypass of risk/compliance approval;
- no claim of a perfect or profitable model.

Safety constraints:
- custom objective is research-only and overfit-prone;
- best candidate must still pass the same paper backtest engine;
- unknown status, rejected orders, drawdown, and turnover are penalized;
- no model output can become a broker request directly.

Implementation milestones:
- [x] enhanced indicator feature set;
- [x] decision-pipeline utility loss and model trainer;
- [x] CLI command;
- [x] tests;
- [x] small-data iterative trials;
- [x] full one-year SOL/USDT train/validate/backtest;
- [x] verification evidence.

Evidence:
- Added enhanced pair-normalized indicators in `src/quantbot/data/features.py`.
- Added decision-utility trainer in `src/quantbot/ml/decision_utility.py`.
- Added vectorized ML inference in the backtest engine to avoid per-row model calls.
- Added CLI command: `quantbot train decision-utility`.
- Small-data iterations:
  - initial wide candidate set was too slow; removed slow random-forest family;
  - corrected no-trade handling so losing trades cannot beat abstention;
  - added high-threshold candidate to test capital-preserving abstention;
  - rebalanced loss weights so modest profitable candidates can beat no-trade.
- Final one-year SOL/USDT run:
  - command: `quantbot train decision-utility --dataset data/datasets/public_1y/SOLUSDT/dataset.csv --events data/replays/public_1y/SOLUSDT_1m.jsonl.gz --config config/research-sol.example.yaml --out labs/checkpoints/decision_utility_SOLUSDT_1y --trial-rows 10080 --max-train-rows 10000 --full-backtest`
  - selected candidate: `logistic_t55`
  - selected threshold: `0.55`
  - trial result: `total_return_bps=12.674679799999922`, `max_drawdown_bps=6.126914629694946`, `fills=26`
  - full one-year result: `total_return_bps=1.2000524999988826`, `max_drawdown_bps=18.248399911385825`, `fills=12`, `orders=12`, `unknown_status_count=0`, `rejected_order_count=0`
  - buy-and-hold benchmark: `-4761.938652053234 bps`
  - conclusion: tiny positive paper result, not a perfect model and not deployable evidence.
- Academic-style walk-forward split:
  - command: `quantbot train decision-utility-walk-forward --dataset data/datasets/public_1y/SOLUSDT/dataset.csv --events data/replays/public_1y/SOLUSDT_1m.jsonl.gz --config config/research-sol.example.yaml --out labs/checkpoints/decision_utility_SOLUSDT_walk_forward --train-months 7 --test-months 3 --embargo-minutes 60 --trial-rows 10080`
  - train window: `2025-08-20T19:17:00+00:00` to `2026-03-21T19:47:00+00:00`
  - test window: `2026-03-21T20:47:00+00:00` to `2026-06-21T04:17:00+00:00`
  - train rows: `306750`
  - test rows: `131491`
  - selected candidate: `hgb_depth3_t95`
  - final test result: `total_return_bps=0.0`, `max_drawdown_bps=0.0`, `orders=0`, `fills=0`
  - buy-and-hold benchmark on final 3 months: `-1834.0175302341067 bps`
  - diagnostic held-out candidates all lost money when allowed to trade: `hgb_depth3_t55=-4.2553 bps`, `hgb_depth3_t65=-2.8011 bps`, `hgb_depth3_t75=-4.6315 bps`, `logistic_t55=-2.1289 bps`.
  - conclusion: the validated last-3-month result supports no-trade, not active trading.
- Verification:
  - `make PYTHON=.venv/bin/python test` passed: `41 passed`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` passed: `architecture_check=PASS`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` passed: `secret_scan=PASS`, `pip-audit` found no known vulnerabilities.
