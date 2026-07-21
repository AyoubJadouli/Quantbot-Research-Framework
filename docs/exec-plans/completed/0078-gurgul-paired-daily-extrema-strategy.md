# ExecPlan 0078: Gurgul-Inspired Paired Daily Extrema Strategy

Status: completed; holdout gate failed; operational `NO_TRADE`

Date: 2026-07-14

## Objective

Reproduce the economically relevant part of Gurgul, Lessmann, and Härdle (2025): train separate
daily local-minimum and local-maximum classifiers, buy after an unopposed minimum forecast, and
sell after an unopposed maximum forecast. Compare 7-, 14-, and 21-day centered extrema and the
paper's five time-series model families under expanding chronological validation, then freeze one
profile for a later holdout. The result remains research-only and may select `NO_TRADE`.

## Paper Check

- Primary source: *Deep learning and NLP in cryptocurrency forecasting: Integrating financial,
  blockchain, and social media data*, International Journal of Forecasting 41 (2025), 1666-1695,
  DOI `10.1016/j.ijforecast.2025.02.007`.
- Frequency and target: daily midnight price; separate binary minimum and maximum targets within
  symmetric plus/minus 7, 14, or 21-day windows.
- Decision: forecast the next day's extrema; buy only when minimum probability clears the common
  threshold and maximum probability does not, and sell under the symmetric maximum rule.
- Evaluation: seven expanding rolling folds; Logit, XGBoost, MLP, LSTM, and TFT; class reweighting.
- Important paper assumptions not copied: zero transaction costs, very long BTC/ETH histories,
  and 137 multimodal financial, blockchain, GitHub, Google Trends, social, and text variables.

## Frozen Local Adaptation

- Assets: BTCUSDT and ETHUSDT only, matching the paper and the local official Binance Spot archive.
- Daily data: 2021-06-01 through the 2026-07-01 terminal open.
- Inputs: completed daily public OHLCV/activity fields and causal technical transformations only;
  14-day sequences match the paper's maximum lag count. No text/on-chain proxy is invented.
- Windows: 7, 14, and 21 calendar-day bars on the contiguous UTC daily grid.
- Models: L2 logistic, histogram gradient boosting as the installed XGBoost proxy, MLP, LSTM, and
  a gated LSTM/self-attention TFT-inspired proxy. Every minimum and maximum head is fitted
  separately for each symbol.
- Cross-validation tests: seven quarterly folds from 2023-10-01 through 2025-06-30, with expanding
  training, an inner trailing calibration quarter, and a full target-horizon purge.
- Final calibration: 2025-04-01 through 2025-06-30. Final holdout: 2025-07-01 through 2026-06-30.
- Execution: signal from completed day `t`, transact at day `t+1` open. Start in cash, never sell
  beyond held inventory, use independent 50/50 BTC/ETH sleeves, and liquidate held Spot inventory
  at the terminal open.
- Costs: 31 bps primary completed-cycle cost, applied as 15.5 bps per buy/sell side, with 21 and
  51-bps stress. No shorting, leverage, borrowing, authenticated client, broker request, or order.
- Threshold: one common minimum/maximum threshold per profile, calibrated without holdout data.
- Promotion gate: at least 14 completed cross-validation cycles, positive compounded and median
  fold return, at least four positive folds, and positive holdout return at both 21 and 31 bps.
  Regardless of research result, operational action remains `NO_TRADE` pending a separate
  safety/promotion process.

## Acceptance Criteria

- [x] Causal next-day labels, purged folds, conflict handling, inventory, fees, and next-open tests pass.
- [x] All 15 window/model profiles complete the same seven-fold expanding evaluation.
- [x] Exactly one profile and threshold are frozen before the holdout is evaluated.
- [x] Results include event metrics, trades, net return, buy-and-hold comparison, drawdown, fold
  stability, and cost stress.
- [x] Artifacts are auditable and explicitly `trade_authorized=false`, `deployment_ready=false`.
- [x] Experience memory and research report record both positive and negative evidence.

## Work Log

- [x] Verify the paper's target, decision rule, feature scope, cost assumption, and validation design.
- [x] Read required strategy, ML, data, risk, execution, and prior extrema experience documentation.
- [x] Freeze a feasible local adaptation before opening the final holdout.
- [x] Implement the paired daily-extrema campaign and tests.
- [x] Run smoke and full seven-fold comparisons.
- [x] Freeze the winner, evaluate holdout once, audit artifacts, and document the decision.

## Outcome

- All 15 profiles completed. The absolute-return/support contract froze the 14-day histogram
  gradient boosting profile, which had six positive folds, 23 cycles, and +7,393.03 bps
  compounded fold return, but only three positive excess-versus-hold folds and -1,859.61 bps
  median excess.
- Final April-June 2025 calibration froze threshold 0.80 before the holdout.
- The July 2025-June 2026 holdout lost 4,430.09 bps at 31 bps with one win and six losses, versus
  -4,120.16 bps for buy-and-hold. The 21/51-bps results were -4,410.26/-4,469.57 bps.
- Research gate failed. No broker, authenticated exchange client, order request, shorting,
  leverage, or borrowing path was introduced. Operational action remains `NO_TRADE`.
- The first numerical run exposed a checkpoint portability defect because sklearn wrapper
  objects were serialized as `__main__`. `_save_model` was corrected to persist an import-stable,
  fail-closed payload; a deterministic rerun produced byte-identical summaries, folds, and
  predictions. The corrected canonical root is
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/`.

## Verification Evidence

- Eight focused unit tests pass, including causal labels/features, horizon purging, conflict and
  inventory state, two-sided costs, next-open timing, finite deep outputs, and portable fail-closed
  sklearn checkpoints.
- Focused Ruff and strict mypy pass.
- Architecture and import-boundary checks, focused Bandit, and the repository secret scan pass.
- The full repository run has 680 passing tests and one unrelated existing UI failure because
  the optional `data/klines/public_2y_top_halal_5m` fixture is absent locally.
- All four final checkpoints reload in a clean process and reproduce the stored holdout
  probabilities to a maximum absolute difference below `1.12e-16`.
- Config hash `72dfee8247e5e8f374078be933b6ecf1e23e4603e3eb085d32032e7659e76f55`
  and 124-file source-manifest hash
  `61984aa46f0bd0c75d95f237599f9f37e698f29072bd96c947c97bf9ce3a647e` reconcile.
- Experience: `docs/experiences/gurgul-paired-daily-extrema-2026-07-14.md`.
- Research report: `docs/research/gurgul-paired-daily-extrema-2026-07-14.md`.
