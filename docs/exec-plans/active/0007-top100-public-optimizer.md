# ExecPlan 0007 Top-100 Public Optimizer

Objective: create a research optimizer that searches strategy parameters across the current public top-USDT universe and rolling time windows, then saves a reusable optimizer model artifact.

Scope:
- select the current Binance public top USDT spot universe;
- default to mechanical pre-screened candidates only;
- fetch public kline data only from `data-api.binance.vision`;
- evaluate parameter candidates across rolling windows;
- write ranked candidate, window, and model artifacts;
- expose the workflow through CLI and UI artifact inventory.

Non-goals:
- no signed exchange endpoint;
- no account balance fetch;
- no order submission;
- no live trading;
- no automatic halal approval;
- no claim that the optimizer output is profitable.

Safety constraints:
- optimizer is research-only and fee-aware;
- output must be treated as overfit-prone;
- selected parameters still require strict paper backtesting before any promotion;
- missing public data is recorded as a symbol error rather than invented.

Implementation milestones:
- [x] optimizer module;
- [x] CLI command;
- [x] tests;
- [x] top-100 public optimizer run;
- [x] UI/README artifact surfacing;
- [x] verification evidence.

Evidence:
- Added `src/quantbot/research/optimizer.py`.
- Added CLI command: `quantbot research optimize-public`.
- Added tests in `tests/unit/test_public_optimizer.py`.
- Command smoke over two symbols:
  - `quantbot research optimize-public --symbols SOLUSDT,BTCUSDT --lookback-days 0.25 --limit-per-symbol 360 --window-candles 120 --step-candles 120 --out /private/tmp/quantbot-opt-smoke`
  - completed and wrote optimizer artifacts.
- Top-100 run:
  - command: `quantbot research optimize-public --top 100 --lookback-days 1 --limit-per-symbol 1440 --window-candles 360 --step-candles 180 --out labs/results/optimizer_public_top100`
  - artifacts:
    - `labs/results/optimizer_public_top100/summary.json`
    - `labs/results/optimizer_public_top100/optimizer_model.json`
    - `labs/results/optimizer_public_top100/optimizer_candidates.csv`
    - `labs/results/optimizer_public_top100/optimizer_windows.csv`
  - evaluated symbols: `93` mechanically pre-screened top-USDT pairs.
  - window rows: `3906`.
  - candidates: `6`.
  - best candidate: `small_hold_winner`.
  - best params: `momentum_threshold_bps=1`, `exit_momentum_bps=-100`, `max_relative_spread_bps=80`, `max_volatility_bps=800`, `min_dollar_volume=100`, `order_notional=10`.
  - best metrics: `median_return_bps=-1.028848811067684`, `mean_return_bps=-2.0204627319728177`, `min_return_bps=-28.96756152049429`, `max_return_bps=24.836530652507793`, `max_drawdown_bps=32.29396037971566`, `total_trades=2397`, `win_rate=0.2665832290362954`.
  - conclusion: optimizer found the least-bad candidate in the grid, not a robust profitable strategy.
- UI artifact inventory now includes:
  - `optimizer_top100_summary`
  - `optimizer_top100_model`
  - `optimizer_top100_candidates`
- README command list updated with the optimizer command.
- Verification:
  - `.venv/bin/python -m pytest -o addopts='' tests/unit/test_public_optimizer.py tests/e2e/test_cli_ui.py -q` passed: `4 passed`.
  - `make PYTHON=.venv/bin/python test` passed: `38 passed`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` passed: `architecture_check=PASS`.
  - `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` passed: `secret_scan=PASS`, `pip-audit` found no known vulnerabilities.
  - UI restarted on `http://127.0.0.1:8000`; `/api/artifacts` includes the optimizer top-100 artifacts.
