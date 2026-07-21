# ChronosEdge 40 Dynamic-Interval Experiment

Status: completed; active policy rejected

Last updated: 2026-07-01

## Compact Summary

ChronosEdge 40 trained a shared multi-head gradient-boosting model to predict fee-aware first-touch
policies with 15-minute to 4-hour horizons, dynamic TP/SL, and future maximum excursion. Complete
16-month public Spot data was used in a purged 12m/1m/3m chronology. No active validation threshold
was profitable, so the frozen model correctly selected `NO_TRADE`; the best-active diagnostic also
failed badly on the untouched test.

## Key Results

| Run | Period | Return | Trades | >=19 bps net wins | Notes |
|---|---:|---:|---:|---:|---|
| Frozen validation | 2026-03 | 0 bps | 0 | 0 | Threshold 1.0 after all active profiles lost |
| Frozen test | 2026-04 through 2026-06 | 0 bps | 0 | 0 | Capital preserved by `NO_TRADE` |
| Diagnostic active test | 2026-04 through 2026-06 | -1,250.80 bps | 69 | 19 | Threshold 0.675; 27.54% goal win rate |
| Equal-weight buy/hold | 2026-04 through 2026-06 | -1,697.52 bps | n/a | n/a | BTC/ETH/SOL comparison |

## Evidence

- Result summary: `labs/results/chronos-edge-40-12m-1m-3m/summary.json`
- Data manifest: `labs/results/chronos-edge-40-12m-1m-3m/data-manifest.json`
- Threshold frontier: `labs/results/chronos-edge-40-12m-1m-3m/validation-threshold-frontier.csv`
- Diagnostic trades: `labs/results/chronos-edge-40-12m-1m-3m/diagnostic-active-test-trades.csv`
- Model checkpoint: `labs/checkpoints/chronos-edge-40.joblib`
- Script: `scripts/run_chronos_edge_40.py`
- Strategy design: `docs/research/chronos-edge-40.md`

## Parameters And Assumptions

- Data: official Binance Spot 5-minute archives, BTCUSDT/ETHUSDT/SOLUSDT, 2025-03-01 through
  2026-06-30, 140,256 bars per symbol, zero missing days.
- Splits after four-hour purges: 315,216 train rows, 26,640 validation rows, 78,480 test rows.
- Dynamic horizons: 15, 30, 45, 60, 120, 180, and 240 minutes.
- TP grid: 40, 50, 60, 80, and 100 bps. SL grid: 20, 30, 40, 60, and 80 bps.
- Cost: 20 bps round trip. Same-candle TP/SL collision resolves as stop-first.
- Simulated entry: next candle open. Only one paper position may be open.
- Model: six deterministic HistGradientBoosting heads, seed 20260701, 180 iterations.

## What Worked

- Full data coverage, strict chronology, boundary purges, and reproducible artifacts completed.
- The validation gate rejected an unprofitable model and prevented test-period capital loss.
- The strategy adapter emits only `SignalProposal` and fails closed on model/schema/data mismatch.

## What Failed

- Viability ROC AUC was 0.5887 and average precision was 0.6200, insufficient for trade selection.
- Horizon/TP/SL accuracies were 21.80%, 36.43%, and 25.50%; future-max MAE was 42.17 bps.
- Best-active validation lost 368.08 bps over 45 trades. Its test diagnostic lost 1,250.80 bps,
  with -19.19 average net bps and only 19 of 69 trades reaching the stated net goal.
- Hindsight viability rates near 50% did not translate into causal predictability from candle data.

## Decision

Reject active ChronosEdge trading and retain threshold 1.0 (`NO_TRADE`). Do not describe the label
frequency as a win rate or the checkpoint as a profitable model.

## Next Action

- Before retesting, replace oracle-class imitation with calibrated expected utility and downside
  quantiles, and require stronger prospective microstructure inputs rather than adding model depth
  to the same weak candle features.
