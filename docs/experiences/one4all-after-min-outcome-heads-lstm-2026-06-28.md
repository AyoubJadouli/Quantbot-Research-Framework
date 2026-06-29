# One4All After-Min Outcome-Heads LSTM

Status: active research, not promoted

Last updated: 2026-06-28

## Compact Summary

Added direct trade-outcome heads to the single shared 10-pair after-min One4All LSTM: expected first-touch net bps and downside-tail probability. This is the first after-min branch that found a materially positive validation-tuned pocket after fees, but the edge is still sparse. The best risk-strong profile made +1478.30 bps over 63 fills, while the best profile with at least 182 fills still lost -1197.52 bps. Outcome heads are useful, but they did not yet satisfy the 2+/day positive-expectancy requirement.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Outcome-head fixed gates, no-stop labels | Latest 3m validation, 12m train | -8713.17 bps | +914.80 bps equal-weight hold | 806 | 499 / 307 | Tail AUC 0.5893, expected-net MAE 48.82 bps; fixed gates still negative |
| Outcome-head best sparse sweep | Same 3m validation | +747.37 bps | +914.80 bps equal-weight hold | 48 | 29 / 19 | Ranked by predicted expected net, stop120, predicted-peak target |
| Outcome-head best >=182-fill sweep | Same 3m validation | -2631.64 bps | +914.80 bps equal-weight hold | 195 | 130 / 65 | High coverage remains negative because timeout losses dominate |
| Risk-strong fixed gates | Same 3m validation | -8228.30 bps | +914.80 bps equal-weight hold | 861 | 642 / 219 | Higher fixed win rate, but one large timeout tail; tail AUC degraded to 0.5582 |
| Risk-strong best sparse sweep | Same 3m validation | +1478.30 bps | +914.80 bps equal-weight hold | 63 | 33 / 30 | Best branch result; selected-pair score, stop120, predicted-peak target |
| Risk-strong best >=182-fill sweep | Same 3m validation | -1197.52 bps | +914.80 bps equal-weight hold | 225 | 111 / 114 | Least-bad 2+/day attempt, still negative |
| Stop120 risk-strong fixed gates | Same 3m validation | -8458.99 bps | +914.80 bps equal-weight hold | 841 | 502 / 339 | Stop-path labels improved some AUCs but not trade-level return |
| Stop120 risk-strong best sparse sweep | Same 3m validation | +449.46 bps | +914.80 bps equal-weight hold | 21 | 13 / 8 | Positive but worse and sparser than no-stop risk-strong |
| Stop120 risk-strong best >=182-fill sweep | Same 3m validation | -2294.69 bps | +914.80 bps equal-weight hold | 183 | 118 / 65 | High coverage still negative |

## Evidence

- Trainer/backtester: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- ExecPlan: `docs/exec-plans/active/0026-one4all-after-min-outcome-heads.md`
- Smoke summary: `labs/results/one4all_after_min_outcome_heads_smoke_20260628/summary.json`
- Outcome-head no-stop summary: `labs/results/one4all_after_min_outcome_heads_12m3m_nostop30_20260628/summary.json`
- Outcome-head no-stop sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_nostop30_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Risk-strong summary: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/summary.json`
- Risk-strong sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Stop120 risk-strong summary: `labs/results/one4all_after_min_outcome_heads_12m3m_stop120_riskstrong_20260628/summary.json`
- Stop120 risk-strong sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_stop120_riskstrong_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Predecessor: `docs/experiences/one4all-after-min-first-touch-lstm-2026-06-28.md`

## Parameters And Assumptions

- Dataset: `data/klines/public_2y_top_halal_5m`
- Split: latest 3 months validation, prior 12 months training.
- Timeframe: 5m candles.
- Symbols: `BNBUSDT`, `BTCUSDT`, `ETHUSDT`, `MEGAUSDT`, `REUSDT`, `SOLUSDT`, `TAOUSDT`, `WLDUSDT`, `XRPUSDT`, `ZECUSDT`.
- Model: one shared 10-pair LSTM, hidden 128, 3 LSTM layers, FFN width 192, 4 FFN layers, lookback 96 bars.
- Added heads: per-pair `expected_net_bps` regression and per-pair `tail_loss` probability.
- Entry label: after-min only, `bars_since_low_4h >= 1`, bounded by 12 bars after the 4h low.
- Sell horizon: next 4h.
- Tail threshold: 80 bps realized first-touch loss.
- Safety/compliance: paper simulator only; no broker-native request or Binance mainnet order path.

## What Worked

- Expected-net and tail-loss predictions were added to the single shared 10-pair model.
- Acceptance gates now support `--min-predicted-expected-net-bps` and `--max-tail-loss-probability`.
- The first no-stop outcome-head run found a positive validation-tuned sparse profile: +747.37 bps over 48 fills.
- The risk-strong run improved the best sparse profile to +1478.30 bps over 63 fills.
- The outcome heads identify a real precision pocket that the previous after-min model did not expose.

## What Failed

- Fixed gates remain deeply negative in every outcome-head run.
- The best >=182-fill profile is still negative in every run; the least bad is risk-strong at -1197.52 bps over 225 fills.
- Stronger risk weighting did not broaden the positive pocket beyond about 100 fills; the edge breaks between roughly 107 and 145 fills.
- Stop120 path training reduced tail ambiguity but produced weaker sparse and high-coverage profiles than no-stop risk-strong.
- Tail AUC remains modest, around 0.56-0.59, not enough to safely admit 2+/day candidates.
- Expected-net MAE remains around 49 bps, still too noisy for broad candidate sizing and filtering.

## Decision

Keep outcome heads as the best current One4All direction, but do not promote the model. The best validation-tuned sparse profile is useful research evidence; the 2+/day objective remains unmet under capital preservation. The next improvement should not be another loose threshold sweep. It should calibrate outcome-head probabilities on a trailing slice and/or train stronger loss-tail quantiles from executed-policy candidates.

## Next Action

- Freeze the risk-strong sparse profile as the current diagnostic champion and test it causally with calibration before validation.
- Add a loss-quantile head or distributional net-bps head so the model learns tail severity, not just tail probability.
- Build a calibration split for `selected_pair_score`, expected net, and tail probability, then validate unseen instead of using validation-tuned top-N profiles.
