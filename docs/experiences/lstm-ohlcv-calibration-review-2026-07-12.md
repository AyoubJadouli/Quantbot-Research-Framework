# LSTM OHLCV Calibration Review

Status: completed literature review and artifact audit; `NO_TRADE`

Last updated: 2026-07-12

## Compact Summary

Research supports cost-aware abstention and post-hoc calibration, but not guaranteed multiple
winning trades per day or LSTM superiority. The defensible design predicts fixed-policy net outcomes
and downside quantiles, then applies later-window probability and conformal residual calibration.
The closest 21-bps backtest remained negative: four LSTM diagnostic trades returned -20.61 bps; a
423-trade causal baseline returned -6,596.26 bps. Operational action stays `NO_TRADE`.

## Exact Evidence

- Report: `docs/research/lstm-ohlcv-calibration-strategy-review-2026-07-12.md`
- Plan: `docs/exec-plans/active/0075-lstm-ohlcv-calibration-evidence-review.md`
- Artifact: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/summary.json`
- LSTM diagnostic at 21 bps: four trades, two wins/two losses, 99.7939 ending USDT,
  -20.6121 compounded bps, 261.35-bps maximum drawdown, 75% maximum pair share.
- Higher-cadence baseline at 21 bps: 423 trades, 197 wins/226 losses, 34.0374 ending USDT,
  -6,596.2639 compounded bps.
- April selection: zero of 27 policies eligible at the predeclared 31-bps selection stress.

## What Was Learned

- Prediction ranking precision is not selected-trade precision and neither implies profit.
- Calibration must correct the exact policy-outcome random variable used by execution.
- Wrong predictions update a rolling, strictly past calibration buffer; rewriting consumed trades
  would be leakage.
- Frequency cannot repair sub-cost expectancy. Multiple daily trades need gross edge comfortably
  above 21 bps per cycle before spread and slippage.
- Retain LSTM only if it beats simpler baselines on untouched chronological folds.

## Next Decision

Reserve genuinely prospective data and pre-register the policy-conditioned comparison. Do not tune
the consumed April-June family. Remain research/paper-only and fail closed.
