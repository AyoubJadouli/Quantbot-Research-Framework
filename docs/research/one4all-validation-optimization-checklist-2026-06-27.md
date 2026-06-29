# One4All Validation Optimization Checklist - 2026-06-27

Purpose: track a research-only campaign to test the current strategy families, optimization settings, and fine-tuning recipes until the best validation candidate is identified under causal validation rules.

Policy: no live trading, no Binance mainnet order path, no broker-native requests from strategies, no promotion from retrospective validation tuning.

## Definition Of Done

- [ ] All baseline results are inventoried from existing artifacts.
- [x] A causal threshold protocol exists and writes reproducible artifacts.
- [x] At least one full causal calibration run is completed.
- [ ] The best candidate is compared against no-trade, equal-weight hold, frozen/fixed baselines, and cost stress where available.
- [x] Experience memory is updated with commands, artifacts, result metrics, lessons, and next decision.
- [ ] Any candidate marked "best" is labeled as research-only validation evidence.

## Metrics To Capture For Every Candidate

- [ ] Result directory.
- [ ] Command and parameters.
- [ ] Dataset/candle source and date range.
- [ ] Training, calibration, validation windows.
- [ ] Thresholds and whether they were causal or retrospective.
- [ ] Return bps.
- [ ] Return versus equal-weight hold.
- [ ] Fills and fills/day.
- [ ] Wins/losses and win rate.
- [ ] Average net bps per fill.
- [ ] Realized loss bps.
- [ ] Worst trade bps.
- [ ] Stop exits and timeout exits.
- [ ] Positive fold count.
- [ ] Max drawdown if available.
- [ ] Boundary-aware max entry gap if coverage is part of the objective.
- [ ] Cost-stress result if available.
- [ ] Promotion/rejection decision.

## Stage 0: Inventory

- [x] Read project strategy/research policy docs.
- [x] Read ML lifecycle and experience index.
- [x] Read current All4One / One4All experiment summaries.
- [x] Build a compact baseline table from existing `summary.json` and frontier artifacts.
- [x] Confirm which scripts can run with the project virtualenv.
- [x] Record missing dependencies or blocked runners.

Baseline artifacts to include:

- [ ] `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/summary.json`
- [ ] `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/summary.json`
- [ ] `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/summary.json`
- [ ] `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/weekly_threshold_refit_frontier.csv`
- [ ] `labs/results/one4all_staged_continuous_practical_v1_20260626/summary.json`
- [ ] `labs/results/one4all_single_train_bestparams_v1_20260626/summary.json`
- [ ] `labs/results/one4all_transformer_3l_v1_20260626/summary.json` if present
- [ ] `labs/results/one4all_transformer_compact_v1_20260626/summary.json` if present
- [ ] `labs/results/one4all_cnn_v1_20260626/summary.json` if present

## Stage 1: Causal Threshold Calibration

- [x] Create or identify a runner that tunes thresholds on prior fold(s) and applies them to the next unseen fold.
- [x] Smoke test with a tiny fold count or existing predictions.
- [x] Full run: base tree heads, weekly folds, tune week `N`, validate week `N+1`.
- [x] Full run: base tree heads, rolling prior 2-4 week calibration if supported.
- [x] Compare against fixed gate and retrospective frontier.
- [ ] Reject any result that used validation labels to choose its own thresholds.

Candidate threshold grids:

- [ ] Buy/min probability thresholds: 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85.
- [ ] High-MFE thresholds: 0.65, 0.70, 0.75, 0.80, 0.85.
- [ ] Stop-risk max thresholds: 0.60, 0.70, 0.75, 0.80, 0.85, 0.90.
- [ ] Minimum predicted net bps: 0, 20, 40, 60, 80.
- [ ] Max trades per day: 1, 2, 3.

## Stage 2: Strategy Family Matrix

- [ ] Frozen All4One baseline.
- [ ] SL acceptance filter.
- [ ] Weekly 2w tree heads.
- [ ] Weekly 2w augmented tree heads only under causal calibration.
- [ ] Weekly 2w shared multi-output MLP only under causal calibration.
- [ ] One4All LSTM single-train control.
- [ ] One4All staged continuous lifecycle.
- [ ] One4All CNN as conservative confirmation/veto.
- [ ] One4All Transformer compact control.
- [ ] Megamesh only as rejected/diagnostic unless exit design changes materially.

## Stage 3: Fine-Tuning Matrix

- [ ] Training windows: 2w, 4w, 12w, 12m where runner support exists.
- [ ] Validation blocks: 1w, 15d, 1m, 3m where runner support exists.
- [ ] Lookback bars: 72 and 144 before any larger expansion.
- [ ] Buy/minimum loss multiplier: current default, 2.5, 3.5.
- [ ] Focal gamma: current default, 1.5, 2.0.
- [ ] Pair-max loss weight: current default, 0.6.
- [ ] Market-confidence loss weight: current default, 0.2.
- [ ] Dropout: current default, 0.25, 0.30.
- [ ] Learning rate: current default, 0.0003 for recent-regime signal-heavy runs.
- [ ] Sequence cap: current default and one larger cap only if runtime is acceptable.

## Stage 4: Selection And Rejection Rules

- [ ] Prefer causal validation over validation-tuned return.
- [ ] Prefer positive fold stability over one large winning fold.
- [ ] Penalize loss sum and worst trade heavily.
- [ ] Penalize underperformance versus hold when the market is favorable.
- [ ] Penalize too few trades unless the candidate is explicitly a conservative high-confidence mode.
- [ ] Reject profiles that only work because of boundary-gap bugs, future-window selection, or validation-selected thresholds.
- [ ] Reject profiles whose apparent win rate comes from tiny targets that are not robust to fee/spread stress.

## Current Working Hypothesis

The best next chance is not a larger model. It is causal calibration for the One4All / All4One cascade thresholds, especially the weekly base-tree predictions where retrospective thresholding showed signal but fixed gates failed. If causal calibration remains negative, the campaign should stop broadening and focus on direct simulator-realized targets: expected net bps, stop-before-target probability, weak-timeout probability, and pair-correctness confidence.

## Run Log

### 2026-06-27

- [x] Created campaign checklist.
- [x] Confirmed system Python lacks research dependencies; project virtualenv is required.
- [x] Added `scripts/evaluate_one4all_validation_campaign.py`.
- [x] Started baseline inventory at `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1/baseline_inventory.csv`.
- [x] Ran smoke causal replay:
  `.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_smoke --buy-thresholds 0.75 --mfe-thresholds 0.75 --stop-thresholds 0.90 --min-predicted-net-bps-values 100 --min-calibration-fills 1`.
- [x] Smoke result over folds 2-13: +1690.73 bps compounded trade path, 59 fills, 35 / 24 wins/losses, 59.32% win rate, 2704.74 bps realized loss, 6 stops.
- [x] Ran focused one-fold causal calibration:
  `.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1 --buy-thresholds 0.70,0.75,0.80 --mfe-thresholds 0.70,0.75,0.80 --stop-thresholds 0.70,0.80,0.90 --min-predicted-net-bps-values 80,100 --min-calibration-fills 2`.
- [x] Focused one-fold result over folds 2-13: +1394.51 bps compounded trade path, 68 fills, 39 / 29 wins/losses, 57.35% win rate, 3158.60 bps realized loss, 6 stops.
- [x] Ran focused two-fold causal calibration:
  `.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_2fold_v1 --calibration-folds 2 --buy-thresholds 0.70,0.75,0.80 --mfe-thresholds 0.70,0.75,0.80 --stop-thresholds 0.70,0.80,0.90 --min-predicted-net-bps-values 80,100 --min-calibration-fills 4`.
- [x] Focused two-fold result over folds 3-13: +955.49 bps compounded trade path, 65 fills, 38 / 27 wins/losses, 58.46% win rate, 3120.21 bps realized loss, 6 stops.
- [x] Verification: `.venv/bin/python -m py_compile scripts/evaluate_one4all_validation_campaign.py`.
- [ ] Next: improve the causal selector's scoring penalty for loss clusters and test 3-fold calibration plus cost stress.
- [x] Analyzed bad trade conditions for the focused causal run in `docs/research/one4all-bad-trade-conditions-2026-06-27.md`.
- [x] Tested risk blockers: high-volatility/deep-drawdown block, ADAUSDT exclusion, ADAUSDT caution thresholds, harsher stop-loss scoring, 2-fold calibration, combined ADAUSDT exclusion plus high-volatility/deep-drawdown block, and 30 bps fee stress.
- [x] Current best return condition: ADAUSDT exclusion, +1711.18 bps, 58 fills, 36 / 22 wins/losses, 62.07% win rate, 2396.75 bps realized loss, 5 stops.
- [x] Current best risk-adjusted condition: ADAUSDT exclusion plus `x_drawdown_rank <= 0.20` and `x_volatility_rank >= 0.80` blocker, +1692.14 bps, 58 fills, 36 / 22 wins/losses, 62.07% win rate, 2191.65 bps realized loss, 3 stops.
- [x] Cost stress: ADAUSDT exclusion at 30 bps roundtrip fee remained positive at +1001.59 bps with 57 fills and 57.89% win rate.
- [x] Reframed ADAUSDT from a hardcoded exclusion into a generic learned bad-pair problem.
- [x] Added One4All per-pair blacklist output head: `is_blacklisted_pair1_to_pair10`.
- [x] Added ten generic blacklist label cases covering stop-before-success, deep stop tails, weak peaks, raw peak fee failure, momentum breaks, high-volatility/deep-drawdown rank, market breadth crash, and volume reversal traps.
- [x] Added staged validator gate `--max-pair-blacklist-probability` so bad-pair probabilities can prevent proposals before paper simulation.
- [x] Verification: `python -m py_compile scripts/train_all4one_multipair_lstm_best_min.py scripts/train_one4all_staged_continuous.py`.
- [x] Ran 2-year One4All blacklist LSTM training:
  `.venv/bin/python scripts/train_all4one_multipair_lstm_best_min.py --candle-dir data/klines/public_2y_top_halal_5m --out labs/results/one4all_minmax_lstm_blacklist_2y_20260627 --train-months 21 --validation-months 3 --calibration-months 0 --architecture lstm --epochs 8 --max-train-sequences 120000 --min-positive-fraction 0.35`.
- [x] 2-year blacklist LSTM validation metrics: `buy_auc=0.6279`, `market_confidence_auc=0.6282`, `pair_max_mean_auc=0.7117`, `pair_blacklist_mean_auc=0.6934`.
- [x] 2-year best One4All frontier row: 26 selected rows, 57.69% label win precision, 86.67% selected true-buy symbol accuracy, `max_pair_blacklist_probability=0.80`; too sparse to promote without staged trade simulation.
- [x] Added frozen-prediction trade evaluator: `scripts/evaluate_one4all_blacklist_predictions.py`.
- [x] Trade-sim champion from first 2-year blacklist LSTM: `labs/results/one4all_blacklist_trade_sweep_2y_20260627/exit_t120_s220_exclude_eth_btc_xrp_v1`.
- [x] Champion settings: exclude `ETHUSDT,BTCUSDT,XRPUSDT`, target cap 120 bps, stop 220 bps, `is_min>=0.25`, `market_confidence>=0.70`, `predicted_pair_max>=0.80`, blacklist probability `<=0.80`, and `predicted_peak>=30`.
- [x] Champion result: +1364.25 bps, +449.45 bps versus equal-weight hold, 39 fills, 29 / 10 wins/losses, 74.36% win rate, 1371.11 bps realized loss, 4 stops, max entry gap 169.75h.
- [x] Cleaner but lower-return variant: additionally exclude `WLDUSDT`, +993.18 bps, +78.38 bps versus hold, 27 fills, 74.07% win rate, 651.11 bps realized loss, 1 stop.
- [x] Rejected signal-heavy 2-year LSTM despite better AUCs: best tested trade frontier was negative and no evaluated profile had positive return.
- [x] Ran fixed latest-3m validation comparison on the 5-year volume universe with training windows 6m, 12m, 24m, 36m, and max-available 60m.
- [x] Fixed-window winner: latest 6m training, +545.38 bps, +2691.96 bps versus equal-weight hold, 21 fills, 66.67% win rate, 733.82 bps realized loss, 2 stops.
- [x] Longer-history trade results under the same compact sweep: 12m +266.62 bps, 36m +210.39 bps, 60m -574.58 bps, 24m -655.34 bps.
- [x] Longer history improved AUCs but degraded trade conversion: 60m had the best `buy_auc=0.9500`, `pair_max_mean_auc=0.9788`, `pair_blacklist_mean_auc=0.9893`, but negative paper PnL.
- [x] Added causal history-window walk-forward runner: `scripts/run_one4all_history_window_walkforward.py`.
- [x] Verification: `.venv/bin/python -m py_compile scripts/run_one4all_history_window_walkforward.py`.
- [x] Ran causal history-window comparison:
  `.venv/bin/python scripts/run_one4all_history_window_walkforward.py --out labs/results/one4all_history_window_walkforward_20260627/screen_v1 --train-months 6,12,24,36,60 --validation-days 90 --step-days 30 --calibration-days 30 --epochs 4 --max-train-sequences 60000 --batch-size 256`.
- [x] Causal history-window best by selection score: 12m training, -156.52 bps aggregate validation return, +1609.94 bps versus equal-weight hold, 32 fills, 18 / 14 wins/losses, 56.25% win rate, 1616.06 bps realized loss, 3 stops, 1 / 3 positive-return folds, 2 / 3 positive-vs-hold folds.
- [x] 36m was second: -347.88 bps aggregate, +1418.58 bps versus hold, 48 fills, 47.92% win rate, 2270.77 bps realized loss, 4 stops, 2 / 3 positive-return folds, but it failed the latest fold at -551.48 bps.
- [x] 60m is blacklisted for this setup: -6043.67 bps aggregate, 31 stops, train positive rate collapsed to 1.0 in all folds, and validation buy AUC inverted around 0.106-0.124.
- [ ] Next risk blockers to test: add automatic model-health rejection for collapsed label balance, inverted calibration AUC, calibration losses, and calibration-to-validation transfer gaps; then rerun the top 12m/36m windows with stronger loss penalties and cost stress.
