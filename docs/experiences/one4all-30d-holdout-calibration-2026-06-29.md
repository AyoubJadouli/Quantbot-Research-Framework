# One4All 30-Day Holdout Calibration

Status: active research, not promoted

Last updated: 2026-06-29

## Compact Summary

Built a dedicated 12m train / 3m calibration / latest-30d holdout runner for the single shared 10-pair One4All LSTM. The 30-day holdout was not used to choose thresholds. A local balanced sampler fixed a serious diagnostic issue where the reused training cap could select only positive market rows, but both the after-min outcome-head model and a more predictable sell30-outcome label variant failed the frozen holdout. No profile reached positive holdout return with at least 60 trades and wins greater than losses.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| After-min calibrated primary | 2026-05-24 to 2026-06-23 holdout | -784.88 bps | +362.31 bps equal-weight hold | 8 | 1 / 7 | Chosen only from 2026-02-22 to 2026-05-24 calibration; calibration profile was +539.24 bps over 57 fills |
| After-min high-coverage calibration best | Same holdout | -333.01 bps | +362.31 bps | 11 | 3 / 8 | Best holdout among top calibration profiles with calibration fills >=183; still too sparse and negative |
| After-min high-coverage reaching 60 holdout fills | Same holdout | -3389.87 bps | +362.31 bps | 60 | 24 / 36 | Meets 2/day count but fails wins and return |
| Sell30-outcome calibrated primary | Same holdout | -2135.32 bps | +362.31 bps | 34 | 12 / 22 | Barrier label was more direct, but calibration-selected profile did not generalize |
| Sell30-outcome best selected holdout | Same holdout | -249.78 bps | +362.31 bps | 4 | 1 / 3 | Sparse, negative, and below trade-count requirement |

## Evidence

- Runner: `scripts/run_one4all_30d_holdout_calibrated.py`
- ExecPlan: `docs/exec-plans/active/0027-one4all-30d-holdout-calibration.md`
- After-min summary: `labs/results/one4all_30d_holdout_calibrated_20260629/summary.json`
- After-min calibration sweep: `labs/results/one4all_30d_holdout_calibrated_20260629/calibration_profile_sweep.csv`
- After-min holdout selected profiles: `labs/results/one4all_30d_holdout_calibrated_20260629/holdout_profile_results.csv`
- After-min high-coverage holdout check: `labs/results/one4all_30d_holdout_calibrated_20260629/holdout_high_coverage_profile_results.csv`
- Sell30-outcome summary: `labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/summary.json`
- Sell30-outcome calibration sweep: `labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/calibration_profile_sweep.csv`
- Sell30-outcome holdout selected profiles: `labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/holdout_profile_results.csv`

## Parameters And Assumptions

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: `BNBUSDT`, `BTCUSDT`, `ETHUSDT`, `MEGAUSDT`, `REUSDT`, `SOLUSDT`, `TAOUSDT`, `WLDUSDT`, `XRPUSDT`, `ZECUSDT`
- Train: 2025-02-21 18:15 UTC to 2026-02-22 00:15 UTC.
- Calibration: 2026-02-22 00:15 UTC to 2026-05-24 07:45 UTC.
- Holdout: 2026-05-24 07:45 UTC to 2026-06-23 07:45 UTC, the latest 30 days available locally.
- Model: one shared 10-pair LSTM, hidden 128, 3 LSTM layers, FFN width 192, 4 FFN layers, 96-bar lookback, 4h trade window, 4 epochs.
- Promotion requirement: positive holdout return, at least 60 trades in 30 days, and wins greater than losses.
- Safety/compliance: paper simulator only; no broker-native request or Binance mainnet order path.

## What Worked

- The runner now enforces the requested split: 12m train, 3m calibration immediately before the latest 30d holdout.
- Thresholds and execution profiles are selected on calibration and applied frozen to holdout.
- A local balanced sampler fixed a major diagnostic flaw: the reused position cap can select only positive rows when positives exceed the cap. Smoke confirmed the corrected sampler produced about 58% market-good rows instead of 100%.
- The after-min model had decent calibration target metrics: market AUC 0.768, pair sell30 AUC 0.756, and tail AUC 0.738.

## What Failed

- The after-min target did not generalize. Holdout market AUC fell to 0.337, pair sell30 AUC to 0.362, and tail AUC to 0.393.
- Actual after-min precision among accepted candidates collapsed from 46.2% in calibration to 7.8% in holdout.
- The holdout candidate universe still had high +30 bps touch precision, 77.3% for after-min labels and 82.1% for sell30-outcome labels, but average first-touch net remained negative because timeout misses were large.
- Timeout-close misses averaged about -192.9 bps in the after-min holdout candidates. Binary +30 bps touch precision is not enough when the losing tail is this large.
- No calibration profile with at least 183 calibration fills was positive. In the after-min run, the best such profile was -165.06 bps over 202 fills. In the sell30-outcome run, the best such profile was -1087.93 bps over 193 fills.
- The sell30-outcome label made the target more direct but not more discriminative: pair sell30 AUC stayed near random, 0.517 on calibration and 0.500 on holdout.

## Decision

Do not promote either LSTM profile. The result supports `NO_TRADE` for these 5m LSTM entry/exit strategies under the 2+/day requirement. The core cause is not just insufficient threshold tuning: the extrema/after-min state is unstable across the last 30 days, and +30 bps touch labels do not control timeout-loss severity.

## Next Action

- Stop optimizing exact min/after-min thresholds for this branch.
- If continuing the LSTM line, train directly on executed-policy outcomes from candidate rows: target-before-timeout, expected net, loss quantiles, and timeout severity for every potential entry, not only true after-min rows.
- Treat the positive sparse 3m validation pockets as diagnostics only; use the slow regime-rotation family as the stronger current research baseline.
