# One4All After-Min First-Touch LSTM

Status: active research, not promoted

Last updated: 2026-06-28

## Compact Summary

Changed the single shared 10-pair One4All first-touch model so the entry label excludes the exact 4h low bar and instead targets after-min entries: `bars_since_low_4h >= 1`, near the recent low, and still able to sell for at least +30 bps net within the next 4h. This better matches the requested "after min signal" idea. It increased raw win dominance and trade count, but did not solve expectancy: no-stop exits still lose to timeout tails, and stop-aware exits still lose to stopout frequency.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| After-min no-stop target30 | Latest 3m validation, 12m train | -8985.09 bps | +914.80 bps equal-weight hold | 1232 | 902 / 330 | 73.21% win rate, 13.39 fills/day, but worst timeout -1452.39 bps |
| After-min stop120 target30 | Same 3m validation | -9735.07 bps | +914.80 bps equal-weight hold | 1549 | 1012 / 537 | 65.33% win rate, but 436 stop losses at -140 bps net |
| After-min top-confidence best sparse | Same 3m validation | -103.24 bps | +914.80 bps equal-weight hold | 29 | 19 / 10 | Best scanned row; predicted-peak target with stop120, too sparse and still negative |
| After-min top-confidence best >=182 fills | Same 3m validation | -2179.26 bps | +914.80 bps equal-weight hold | 223 | 127 / 96 | Meets 2+/day mechanically, but remains negative |

## Evidence

- Trainer/backtester: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- ExecPlan: `docs/exec-plans/active/0025-one4all-after-min-first-touch.md`
- Smoke summary: `labs/results/one4all_after_min_first_touch_smoke_20260628/summary.json`
- After-min no-stop summary: `labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628/summary.json`
- After-min no-stop trades: `labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628/validation_trades.csv`
- After-min stop120 summary: `labs/results/one4all_after_min_first_touch_12m3m_stop120_20260628/summary.json`
- After-min stop120 trades: `labs/results/one4all_after_min_first_touch_12m3m_stop120_20260628/validation_trades.csv`
- Top-confidence exit simulations: `labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628/after_min_top_confidence_exit_simulations.csv`
- Predecessor exact-min/after-min mixed run: `docs/experiences/one4all-first-touch-best-peak-lstm-2026-06-28.md`

## Parameters And Assumptions

- Dataset: `data/klines/public_2y_top_halal_5m`
- Split: latest 3 months validation, prior 12 months training.
- Timeframe: 5m candles.
- Symbols: `BNBUSDT`, `BTCUSDT`, `ETHUSDT`, `MEGAUSDT`, `REUSDT`, `SOLUSDT`, `TAOUSDT`, `WLDUSDT`, `XRPUSDT`, `ZECUSDT`.
- Model: one shared 10-pair LSTM, hidden 128, 3 LSTM layers, FFN width 192, 4 FFN layers, dropout 0.25, lookback 96 bars.
- Entry label: `after_min_candidate`, with `min_buy_after_trough_bars=1`, `max_buy_after_trough_bars=12`, and `max_dip_distance_bps=70`.
- Sell label: first-touch +30 bps net within the next 4h under the configured stop/no-stop path.
- Safety/compliance: paper simulator only; no broker-native request or Binance mainnet order path.

## Commands

```bash
.venv/bin/python scripts/train_one4all_first_touch_best_peak_lstm.py \
  --out labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --epochs 3 --batch-size 256 --max-train-sequences 36000 \
  --min-positive-fraction 0.55 --min-buy-after-trough-bars 1 \
  --max-buy-after-trough-bars 12 --target-net-bps 30 \
  --stop-loss-bps 10000 --max-execution-target-bps 180 \
  --execution-target-mode fixed30 --max-trades-per-day 24
```

```bash
.venv/bin/python scripts/train_one4all_first_touch_best_peak_lstm.py \
  --out labs/results/one4all_after_min_first_touch_12m3m_stop120_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --epochs 3 --batch-size 256 --max-train-sequences 36000 \
  --min-positive-fraction 0.55 --min-buy-after-trough-bars 1 \
  --max-buy-after-trough-bars 12 --target-net-bps 30 \
  --stop-loss-bps 120 --max-execution-target-bps 180 \
  --execution-target-mode fixed30 --max-trades-per-day 24
```

## What Worked

- The script now exposes `--min-buy-after-trough-bars` and defaults to after-min entries rather than exact-low entries.
- Validation artifacts include `after_min_candidate`, `bars_since_low_4h`, and `dist_to_low_4h_bps` for auditability.
- The no-stop after-min run produced wins greater than losses by a wide margin: 902 / 330.
- The no-stop after-min run increased fills to 1232, far above the 2/day target.

## What Failed

- The no-stop version still loses because rare timeout losses dominate many +30 bps wins.
- The stop-aware version still loses because the +30 bps target cannot pay for -140 bps net stop losses unless win rate is far higher.
- Accepted after-min precision was low at fixed gates: 27.42% for no-stop and 29.13% for stop120, meaning the model still accepts many rows whose actual selected pair is not in the configured after-min window.
- Top-confidence scans did not find a positive pocket; the best sparse row was -103.24 bps over 29 fills, and the best >=182-fill row was -2179.26 bps over 223 fills.
- Best-pair accuracy remained weak, around 25-26%, so the single model still does not reliably pick the best future-peak pair among viable choices.

## Decision

Keep the after-min formulation because it is closer to the intended trading event, but do not promote this model or thresholds. The remaining blocker is not exact-min timing; it is target/stop asymmetry and poor downside/replacement ranking.

## Next Action

- Train an after-min policy outcome model with direct expected net bps, timeout-loss quantile, and stop-before-target heads.
- Add a hard accept gate requiring calibrated after-min probability, not just predicted after-min probability from the shared head.
- Select thresholds on a calibration slice and validate unseen before trusting any high-confidence pocket.
