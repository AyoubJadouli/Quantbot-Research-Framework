# 13m One4All Validation And Guarded Rotation Live-Test Wiring

Status: active

Last updated: 2026-06-28

## Compact Summary

Trained a fresh One4All LSTM on the latest 13-month slice with 12 months for training and the latest 1 month held out for DL validation, then switched the current paper live-test agent to a guarded monthly rotation mode. The DL result is retained as research evidence only; the paper tester remains `PAPER LIVE TEST - NO ORDERS` and uses daily public candles plus fail-closed rotation guards.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| One4All 12m train / 1m validation LSTM | Train `2025-05-23T15:15Z` to validation start, validate `2026-05-23T21:15Z` to `2026-06-23T07:45Z` | Label frontier only | n/a | 312 selected rows at best one4all threshold | 71.15% label win precision | Research-only sequence model; not a promoted trade simulator result |
| Paper live agent wiring smoke | One public-data iteration on 2026-06-28 | n/a | n/a | n/a | n/a | `.venv/bin/python scripts/live_test_15m.py --config config/live-test-15m.yaml --iterations 1 --refresh-seconds 0` exited cleanly |

## Evidence

- Result summary: `labs/results/one4all_live_agent_13m12train_1val_20260628/summary.json`
- Validation predictions: `labs/results/one4all_live_agent_13m12train_1val_20260628/validation_predictions.csv`
- Threshold frontiers: `labs/results/one4all_live_agent_13m12train_1val_20260628/buy_threshold_frontier.csv`, `labs/results/one4all_live_agent_13m12train_1val_20260628/one4all_threshold_frontier.csv`
- Checkpoint: `labs/results/one4all_live_agent_13m12train_1val_20260628/models/one4all_minmax_lstm.pt`
- Live-test script: `scripts/live_test_15m.py`
- Active config: `config/live-test-15m.yaml`
- ExecPlan: `docs/exec-plans/active/0021-live-test-13m-one4all-rotation.md`

## Parameters And Assumptions

- Training command:

```bash
.venv/bin/python scripts/train_all4one_multipair_lstm_best_min.py \
  --candle-dir data/klines/public_2y_top_halal_5m \
  --out labs/results/one4all_live_agent_13m12train_1val_20260628 \
  --train-months 12 --validation-months 1 --calibration-months 0 \
  --architecture lstm --lookback-bars 48 --hidden-size 64 --lstm-layers 1 \
  --ffn-width 96 --ffn-layers 2 --dropout 0.20 --epochs 2 \
  --batch-size 256 --max-train-sequences 30000 --min-positive-fraction 0.35 \
  --buy-loss-multiplier 2.5 --focal-gamma 1.5 \
  --pair-max-loss-weight 0.6 --market-confidence-loss-weight 0.2
```

- Dataset: `data/klines/public_2y_top_halal_5m`
- Validation rows: 8,767; capped training rows: 30,000 from 105,192 available.
- Best one4all threshold: `is_min>=0.50`, `market_confidence>=0.85`, `predicted_pair_max>=0.85`, `max_pair_blacklist_probability<=1.0`.
- Main DL validation metrics: `buy_auc=0.8513`, `market_confidence_auc=0.8552`, `pair_max_mean_auc=0.8855`, `pair_blacklist_mean_auc=0.8654`, selected label precision `0.7115`.
- Live-test rotation config: daily candles, 180-bar history, 60-day formation, at least 42 daily bars, positive equal-weight market guard, positive selected-symbol formation guard, one paper entry per month, 30-day hold, 20 bps roundtrip fees.
- Safety assumption: paper testing only; no Binance mainnet order path or broker-native request is introduced.

## What Worked

- The compact 2-epoch LSTM completed quickly and produced all expected artifacts.
- The one4all heads show usable validation ranking signal, including blacklist ranking signal.
- The paper live tester now supports `strategy_mode: guarded_monthly_rotation` without loading the old 15m dip/peak sklearn checkpoint.
- The configured live tester ran one public-data iteration successfully under `.venv/bin/python`.

## What Failed

- A larger 6-epoch / 120k-sequence training run was too slow for the interactive CPU session and was interrupted during optimizer training.
- The DL result is label-frontier evidence, not trade-level validation; it must not be treated as a promoted live strategy.
- The active paper mode is still a simple guarded rotation adapter, not the full causal monthly meta-selector with long backfilled calibration history.

## Decision

Use the new artifacts as the current 13m One4All validation snapshot and keep the current testing live agent on guarded monthly rotation paper mode. This is acceptable for paper observation, but not for live trading promotion.

## Next Action

- Build a proper paper/live rotation policy artifact from the guarded meta-selector so the tester can use a frozen causally selected formation family rather than the simple fixed 60-day adapter.
- Add a small unit test around `_latest_rotation_predictions` and `_update_rotation_paper_state`.
- If DL is brought into paper signal selection, first convert saved validation predictions into trade-level simulation and calibrate thresholds causally.
