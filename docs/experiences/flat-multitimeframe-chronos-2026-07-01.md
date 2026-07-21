# Flattened Multi-Timeframe Chronos

Status: completed; calibration candidate rejected

Last updated: 2026-07-01

## Compact Summary

A non-LSTM tabular model flattened five completed lags from six timeframes into 420 causal market
columns plus symbol identity. It used 2.89 million one-minute source candles and six months of
indicator warmup. The representation was valid and reproducible, but its best exposed April-June
profile remained negative, so the separate checkpoint is non-deployable.

## Key Results

| Run | Period | Return | Trades | >=19 bps wins | Average net | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| Flat MTF calibration | 2026-04 through 2026-06 | -39.15 bps | 10 | 4 | -3.82 bps | 105.60 bps |
| April slice | 2026-04 | -79.95 bps | 3 | 1 | -26.67 bps | 99.75 bps |
| May slice | 2026-05 | 0 bps | 0 | 0 | 0 bps | 0 bps |
| June slice | 2026-06 | +41.13 bps | 7 | 3 | +5.97 bps | 60 bps |

## Evidence

- Summary: `labs/results/flat-multitimeframe-chronos/summary.json`
- Feature schema: `labs/results/flat-multitimeframe-chronos/feature-columns.json`
- Data manifest: `labs/results/flat-multitimeframe-chronos/data-manifest.json`
- Trades: `labs/results/flat-multitimeframe-chronos/winner-trades.csv`
- Candidate: `labs/checkpoints/flat-multitimeframe-chronos-calibration.joblib`
- Builder: `src/quantbot/research/flat_multitimeframe.py`
- Trainer: `scripts/train_flat_multitimeframe_chronos.py`

## Parameters And Assumptions

- Source: official Binance Spot one-minute candles, 2024-09-01 through 2026-06-30.
- Symbols: BTCUSDT, ETHUSDT, SOLUSDT; 961,920 source minutes each; zero missing days.
- Decision cadence: completed 5m bars; entry at next 5m open.
- Timeframes: 1m, 5m, 15m, 1h, fixed UTC 24h, and fixed UTC 168h.
- Five completed lags per timeframe; 420 float32 market features and 3 symbol columns.
- Indicators: return, RSI14, ATR14, EMA9/21 gap, MACD histogram, Bollinger z/width, realized
  volatility14, and volume z20.
- Model: six HistGradientBoosting heads, 120 iterations; no LSTM or sequence tensor.
- Cost and labels: 20 bps round trip, next-open entry, stop-first same-bar collision.
- Calibration was already exposed and cannot be described as out-of-sample.

## What Worked

- Completed-bar as-of joins prevent partial 1h/day/week information from entering a 5m row.
- Direct causality tests proved that later minutes cannot alter an already completed 5m bar.
- Six months of warmup avoided synthetic defaults for slow weekly indicators.
- The feature manifest and checkpoint preserve the exact 423-column model contract.

## What Failed

- Viability ROC AUC was 0.6012 and average precision was 0.5744.
- The best profile still lost 39.15 bps and achieved the goal on only 4 of 10 trades.
- Four targets were offset by four stops and two timeouts.
- ETH lost 150 arithmetic bps; SOL gained 111.76; BTC generated no selected trades.
- Flattening many lags did not repair noisy oracle labels or incoherent independent policy heads.

## Decision

Retain the flattened feature framework as a baseline, but reject this checkpoint for active paper
selection. It remains explicitly `deployment_ready=false`.

## Next Action

- Reuse these features in a policy-conditioned competing-risk model that scores `(horizon, TP, SL)`
  jointly and optimizes a calibrated lower bound on fee-adjusted net utility.
- Perform grouped timeframe/indicator ablations before adding any more columns.
