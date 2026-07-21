# ExecPlan 0077: Local-Maxima Model And Window Comparison

Status: completed; all active profiles rejected; operational `NO_TRADE`

Date: 2026-07-14

## Objective

Train and compare the reproducible model families recommended in the supplied maxima-detection
review on the same causal Binance Spot 5-minute OHLCV contract used by the minima campaign.
Select the model/window only on a chronological validation period, then report event localization
and a Spot-safe sell-to-cash/re-entry diagnostic on a later holdout. The result may select
`NO_TRADE` and cannot authorize execution.

## Frozen Research Contract

- Assets: BTCUSDT, ETHUSDT, and SOLUSDT from the locally cached official public archive.
- Inputs: completed OHLCV and public kline activity fields only; all features are causal.
- Candidate windows: 30, 60, and 120 minutes on 5-minute bars.
- Target: the just-completed candle is a centered local high for the candidate window and is
  followed by at least a 40-bps pullback. Future values create labels only and never enter inputs.
- Spot-safe diagnostic: sell at the next 5-minute open, remain in cash, and re-enter at the first
  60-bps lower target, 50-bps higher adverse stop, or timeout. Charge 31 bps for the completed
  sell/re-entry cycle. When both levels occur in one candle, use the adverse stop first.
- Economic measurement: cycle advantage versus continuous holding is
  `sell_price / reentry_price - 1`, net of cost. No short, margin, borrowing, broker request, or
  live execution semantics are permitted.
- Chronology: training ends before validation; thresholds and the winning window are selected on
  validation only; the final holdout remains unopened until the comparison is frozen.
- Purge: samples whose label or paper-cycle horizon crosses a split boundary are excluded.

## Model Families

Use the same 14-family comparison as the minima campaign: logistic regression, weighted linear
SVM, random forest, histogram gradient boosting, Gaussian causal Bayes, MLP, 1D CNN, GRU, LSTM,
Transformer, GRU feature boosting, CNN-GRU, focal attention CNN-LSTM, and a maxima-oriented
piecewise-linear-regression candidate re-ranker.

## Acceptance Criteria

- [x] Maxima label, causal feature, split-purge, model-output, and Spot-safe policy tests pass.
- [x] Every listed model family trains under the same data/window/cost contract.
- [x] Validation selects exactly one model/window/threshold without reading holdout outcomes.
- [x] Summary includes PR-AUC, precision, recall, F1, localization, cycles, net advantage,
  maximum drawdown, and cost stress.
- [x] Artifacts record source/config hashes and remain `deployment_ready=false`.
- [x] Focused quality, architecture, and security checks pass.
- [x] A concise experience document records the result and next decision.

## Work Log

- [x] Read the supplied review and required strategy, ML, and experience documentation.
- [x] Freeze a Spot-long-only local-maxima and sell-to-cash/re-entry contract.
- [x] Generalize the leakage-safe minima campaign without changing its default behavior.
- [x] Add maxima-specific configuration, entry point, and tests.
- [x] Run smoke and full chronological comparisons.
- [x] Audit artifacts, record experience, and complete verification.

## Outcome

The validation-only window scout selected 120 minutes as least bad, but it lost 4,917.81 bps at
31 bps over 250 cycles. The least-loss model was the focal attention CNN-LSTM; it lost 2,387.74
bps on validation and 280.24 bps over 15 July holdout cycles. Histogram gradient boosting was
the best holdout event detector (PR-AUC 0.2881, precision 0.3684) but lost 1,650.41 bps over 45
cycles. No gate passed. Exact evidence is in
`docs/experiences/local-maxima-model-comparison-2026-07-14.md`.

## Verification

- 15 focused maxima/minima tests pass.
- Focused Ruff, strict mypy, Bandit, secret scan, architecture, and import-boundary checks pass.
- Independent artifact audit reconciles all hashes and loads all 14 model artifacts.
- Full suite: 672 pass; one unrelated UI test fails because the optional compact-candle fixture
  `data/klines/public_2y_top_halal_5m` is absent locally.
