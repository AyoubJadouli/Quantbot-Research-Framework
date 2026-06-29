# ExecPlan 0027: One4All 30-Day Holdout Calibration

Status: active, evidence recorded, not promoted

Date: 2026-06-29

## Goal

Test the current single shared 10-pair after-min outcome-head LSTM on the latest 30 days available in local 5m candles, while using only the immediately preceding 3 months for profile calibration. The holdout must not be used to choose thresholds, rank columns, targets, stops, or top-N coverage.

## Safety Constraints

- Research and paper backtest only.
- No Binance mainnet order path, credentials, or broker-native order requests.
- The script writes predictions, calibration sweeps, paper trades, and summaries only.
- Poor or uncertain results remain `NO_TRADE`/not promoted.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: exactly 10 public halal spot pairs present in the candle directory.
- Timeframe: 5m.
- Label horizon: next 4h.
- Holdout: latest 30 days available in local data.
- Calibration: 3 months immediately before holdout.
- Training: 12 months immediately before calibration.

## Checklist

- [x] Add a dedicated 30-day holdout calibration runner.
- [x] Compile/smoke-test the runner.
- [x] Run the full 12m train / 3m calibration / 30d holdout experiment.
- [x] Record calibration-selected and holdout-applied evidence.
- [x] Update experience memory and strategy ledger.

## Acceptance Criteria

- The model remains one single 10-pair One4All model.
- The 30-day period is not used for model/profile selection.
- The summary reports split dates, train/calibration/holdout row counts, calibration sweep results, frozen holdout profile results, trades/day, wins/losses, returns, and equal-weight hold comparison.
- Any promoted candidate must be positive after fees on holdout with at least 60 trades in 30 days and more wins than losses. Otherwise, the result is research-only and not promoted.

## Results

- Runner: `scripts/run_one4all_30d_holdout_calibrated.py`
- After-min full holdout summary: `labs/results/one4all_30d_holdout_calibrated_20260629/summary.json`
- After-min calibration sweep: `labs/results/one4all_30d_holdout_calibrated_20260629/calibration_profile_sweep.csv`
- After-min high-coverage holdout check: `labs/results/one4all_30d_holdout_calibrated_20260629/holdout_high_coverage_profile_results.csv`
- Sell30-outcome full holdout summary: `labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/summary.json`
- Sell30-outcome calibration sweep: `labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/calibration_profile_sweep.csv`
- Experience memory: `docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md`
- Compile check passed: `.venv/bin/python -m py_compile scripts/run_one4all_30d_holdout_calibrated.py`

The requested 30-day holdout was the latest 30 days available in local data, 2026-05-24 07:45 UTC to 2026-06-23 07:45 UTC. Calibration used 2026-02-22 00:15 UTC to 2026-05-24 07:45 UTC. Training used the preceding 12 months.

No profile met the promotion criterion. The after-min calibrated primary profile produced 8 holdout trades, 1 win / 7 losses, and -784.88 bps. The only high-coverage after-min profile reaching 60 holdout trades produced 24 wins / 36 losses and -3389.87 bps. The sell30-outcome label variant produced 34 holdout trades, 12 wins / 22 losses, and -2135.32 bps.

Root cause evidence: after-min accepted-candidate precision collapsed from 46.2% in calibration to 7.8% in holdout, and holdout pair sell30 AUC collapsed from 0.756 to 0.362. Direct sell30-outcome labels were more stable in raw candidate precision but near-random by AUC and still negative because timeout losses dominated +30 bps wins.
