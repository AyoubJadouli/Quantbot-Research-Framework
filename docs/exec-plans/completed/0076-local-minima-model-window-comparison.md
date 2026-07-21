# ExecPlan 0076: Local-Minima Model And Window Comparison

Status: completed; all active profiles rejected; operational `NO_TRADE`

Date: 2026-07-14

## Objective

Train and compare the reproducible model families recommended in the supplied minima-detection
review on one causal Binance Spot 5-minute OHLCV contract. Select the model/window only on a
chronological validation period, then report event localization and fixed-policy net outcomes on
a later holdout. The result remains research-only and may select `NO_TRADE`.

## Frozen Research Contract

- Assets: BTCUSDT, ETHUSDT, and SOLUSDT, matching the closest crypto-bottom literature and the
  locally available official public archive.
- Inputs: completed OHLCV and public kline activity fields only; all features are causal.
- Candidate windows: 30, 60, and 120 minutes on 5-minute bars.
- Target: the just-completed candle is a centered local low for the candidate window and is
  followed by the configured rebound. Future values create labels only and never enter inputs.
- Execution diagnostic: enter at the next 5-minute open and use one frozen target/stop/timeout
  policy. Charge 31 bps per completed round trip and resolve same-candle collisions stop-first.
- Chronology: training ends before validation; thresholds and the winning window are selected on
  validation only; the final holdout remains unopened until the comparison is frozen.
- Purge: samples whose label or execution horizon crosses a split boundary are excluded.
- Safety: public data and paper calculations only. No credentials, broker request, testnet order,
  or mainnet order path.

## Model Families

- Regularized logistic and weighted linear-SVM controls.
- Random forest and histogram gradient boosting (the installed, CPU-safe tree-boosting control).
- Gaussian causal Bayes and MLP controls.
- 1D CNN, GRU, LSTM, and Transformer sequence controls.
- GRU hidden features followed by gradient boosting, mirroring the reproducible part of the
  Dasanayake deep-feature/XGBoost design.
- Multi-task CNN-GRU with bottom-event and policy-net heads.
- Attention CNN-LSTM with focal event loss and a policy-net head.
- PLR-feature attention CNN-LSTM candidate re-ranker.

The paper-specific WGAN-GP generator, proprietary/unspecified DBN structure, MPCNet topology,
wavelet-leader systems, and heuristic action layers are not claimed as exact reproductions. Their
reproducible architectural contribution is covered by explicit controls or ablations above.

## Acceptance Criteria

- [x] Label, feature, split-purge, model-output, threshold, and paper-policy tests pass.
- [x] Every listed model family trains under the same data/window/cost contract.
- [x] Validation selects exactly one model/window/threshold without reading holdout outcomes.
- [x] Summary includes PR-AUC, precision, recall, F1, localization lag, trades, net return,
  average net bps, maximum drawdown, and cost stress.
- [x] Artifacts record source/config/dataset hashes and remain `deployment_ready=false`.
- [x] Focused quality, architecture, and security checks pass.
- [x] A concise experience document records positive or negative evidence and the next decision.

## Work Log

- [x] Read the supplied review and required strategy, ML, data, and experience documentation.
- [x] Audited related exact-extrema and sequence-model experiments to avoid repeating known
  leakage and endpoint-collapse failures.
- [x] Implement the controlled campaign and tests.
- [x] Run a smoke campaign and correct defects.
- [x] Freeze the full comparison, evaluate holdout once, and write artifacts.
- [x] Record results and complete verification.

## Outcome

The validation-only window scout selected 120 minutes as least bad, but it lost 5,044.30 bps at
31 bps over 235 trades. The least-loss model was the focal attention CNN-LSTM; it lost 1,601.36
bps on validation and 178.91 bps over nine July holdout trades. Logistic regression was the best
holdout detector (PR-AUC 0.3601, precision 0.7308) but lost 401.58 bps over 15 trades. No gate
passed. Exact evidence is recorded in
`docs/experiences/local-minima-model-comparison-2026-07-14.md`.

## Verification

- 13 focused campaign/archive tests pass.
- Focused Ruff, strict mypy, Bandit, secret scan, architecture, and import-boundary checks pass.
- Independent artifact audit reconciles all hashes and loads all 14 model artifacts.
- Full suite: 668 pass; one unrelated UI test fails because the optional compact-candle fixture is
  absent. Repository-wide Bandit separately stops on pre-existing unrelated findings.

