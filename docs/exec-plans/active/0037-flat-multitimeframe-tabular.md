# ExecPlan 0037: Flattened Multi-Timeframe Tabular Model

Status: completed; flattened candidate rejected after negative calibration

Date: 2026-07-01

## Goal

Replace sequence-model assumptions with a CPU-friendly flattened tabular dataset. Each five-minute
decision row receives five completed lags from 1m, 5m, 15m, 1h, 1d, and 7d OHLCV plus machine-
learning-oriented indicator lags.

## Causality Rules

- Signal time is the end of a completed five-minute candle; entry remains the next 5m open.
- Higher-timeframe bars are visible only after their full bucket has ended.
- Price fields are bps relative to the decision close.
- Volume is bps relative to its own rolling median, never divided by price.
- Indicators are computed independently on completed bars within each timeframe.
- Training labels retain the four-hour split purge and conservative stop-first collision rule.

## Feature Schema

For each timeframe and each of five lags:

- OHLC distance from decision close;
- volume distance from its 20-bar median;
- one-bar return;
- RSI(14);
- ATR(14) in bps;
- EMA(9)-EMA(21) gap in bps;
- MACD histogram in bps;
- Bollinger z-score and width in bps;
- realized volatility(14) in bps;
- volume z-score(20).

This produces 420 market columns plus point-in-time symbol columns.

## Validity Boundary

April-June 2026 has already been inspected and remains calibration-only. Any fitted checkpoint must
set `deployment_ready=false` and cannot replace the safe `NO_TRADE` artifact without later
prospective evidence.

## Checklist

- [x] Define feature and alignment contract.
- [x] Implement flattened feature builder and invariant tests.
- [x] Download sufficient 1m warmup and experiment data.
- [x] Train 12 months and evaluate the exposed latest-three-month calibration window.
- [x] Save candidate, feature manifest, results, and experience memory.
- [x] Run focused, architecture, formatting, and security-relevant checks.

## Result

- Source rows: 2,885,760 one-minute candles across BTCUSDT, ETHUSDT, and SOLUSDT from
  2024-09-01 through 2026-06-30, with zero missing days.
- Mature decision rows: 142,801 per symbol after weekly indicator warmup.
- Model matrix: 315,216 training rows and 78,480 calibration rows with 420 market features plus
  three symbol columns.
- Viability discrimination: ROC AUC 0.6012 and average precision 0.5744.
- Best exposed calibration profile: threshold 0.623, TP cap 80 bps, SL cap 40 bps, horizon cap
  60 minutes.
- April-June result: -39.15 bps, 10 trades, 4 trades reaching at least 19 net bps, -3.82 average
  net bps, and 105.60 bps maximum drawdown.
- Monthly: April -79.95 bps, May 0 trades, June +41.13 bps.

## Decision

Reject the flattened candidate for active use. The representation modestly discriminates labels
but does not create fee-positive trade selection. Preserve it as a reproducible tabular baseline;
the next material change must address policy-conditioned targets and uncertainty, not add more
lagged columns.

## Evidence

- `labs/results/flat-multitimeframe-chronos/summary.json`
- `labs/results/flat-multitimeframe-chronos/data-manifest.json`
- `labs/results/flat-multitimeframe-chronos/feature-columns.json`
- `labs/results/flat-multitimeframe-chronos/winner-trades.csv`
- `labs/checkpoints/flat-multitimeframe-chronos-calibration.joblib`
- Verification: 22 focused/adjacent tests, Ruff, compilation, architecture, artifact-contract,
  secret, and diff checks passed. Optional Bandit, pip-audit, and import-linter were not installed.
