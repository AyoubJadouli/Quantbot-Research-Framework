# ExecPlan 0023: One4All False-Min/False-Max LSTM Research

Status: implemented; awaiting review

Date: 2026-06-28

## Goal

Create and evaluate a research-only One4All LSTM experiment that uses all 10 pair OHLCV+indicator inputs, predicts per-pair 4h min and max labels plus the best min pair, then performs a staged second pass that adds first-pass predictions and learns per-pair false-min and false-max heads.

## Safety Constraints

- Research and paper backtest only. No Binance mainnet order path, credentials, or broker-native order requests.
- Any resulting strategy remains unpromoted unless it survives causal walk-forward validation after this experiment.
- Unknown data, insufficient rows, stale labels, or model mismatch must fail closed by producing no accepted paper candidates.
- Outputs are `validation_predictions.csv`, `accepted_candidates.csv`, `validation_trades.csv`, and summaries only.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: the 10 configured/public halal spot pairs present in the candle directory.
- Split: latest 3 months validation, prior 12 months training, 5m timeframe.
- Min/max label windows: 4h dip/min lookback and 4h future max window.
- Feature base: wide OHLCV+indicator features from `build_all4one_dataset`.

## Proposed Model

- Base pass: train a large LSTM with a deep FFN tail for 2 epochs on per-pair `is_min`, per-pair `is_max`, best min pair, market confidence, and expected peak heads.
- Staged pass: score the same dataset with the base model, append those probabilities to the feature matrix, label base false positives as `is_false_min_pair*` and `is_false_max_pair*`, then train a second LSTM/FFN model with false-min and false-max heads.
- Backtest pass: on the 3-month validation window, accept the predicted pair when min/max probabilities pass thresholds and false-min/false-max probabilities stay below thresholds, then run the existing paper trade simulator.

## Checklist

- [x] Add a standalone research script for staged false-min/false-max training.
- [x] Save base predictions and final predictions with all per-pair heads.
- [x] Write a paper backtest summary and trade CSV for the validation period.
- [x] Run compile/smoke checks.
- [x] Run the configured 12m train / 3m validation experiment if it completes in the session.
- [x] Update experience memory and the experience index.

## Results

- Script: `scripts/train_one4all_false_minmax_lstm.py`
- Smoke output: `labs/results/one4all_false_minmax_lstm_smoke_20260628/summary.json`
- Main output: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/summary.json`
- Split: train start `2025-03-23T18:15:00+00:00`, validation `2026-03-24T00:15:00+00:00` to `2026-06-23T07:45:00+00:00`.
- Fixed thresholds: 0 accepted candidates, 0 fills, 0.00 bps return versus +914.80 bps equal-weight hold.
- Main fixed-threshold validation metrics: `market_auc=0.5861`, `pair_min_mean_auc=0.6206`, `pair_max_mean_auc=0.4889`, `false_min_mean_auc=0.9078`, `false_max_mean_auc=0.8668`.
- Targeted validation sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/threshold_sweep_summary.json`.
- Best validation-tuned profile: `min0.85_max0.45_mkt0.85_fmin0.90_fmax0.75_score0.020`, 27 accepted candidates, 18 simulated fills, 11 wins / 7 losses, +494.33 bps, no stop-loss exits, -420.47 bps versus equal-weight hold.
- Permissive retrain output: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/summary.json`.
- Permissive retrain change: `min_predicted_net_bps=40`, `max_trades_per_day=12`, looser acceptance gates, `false_label_threshold=0.75`, and lighter false-head loss weights.
- Permissive fixed-threshold result: 8,012 accepted candidates, 443 simulated fills, 193 wins / 250 losses, -6487.99 bps, 56 stop-loss exits, -7402.79 bps versus equal-weight hold.
- Permissive targeted sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/permissive_threshold_sweep_summary.json`.
- Best higher-coverage permissive sweep profile: `min0.90_max0.30_mkt0.90_fmin0.95_fmax0.55_score0.020`, 110 accepted candidates, 48 simulated fills, 24 wins / 24 losses, -942.50 bps, 8 stop-loss exits.
- Precision frontier outputs: `labs/results/one4all_false_minmax_precision_frontier_strict_20260628.csv`, `labs/results/one4all_false_minmax_precision_frontier_permissive_20260628.csv`.
- Precision profile simulation output: `labs/results/one4all_false_minmax_precision_profile_simulation_summary_20260628.json`.
- Fine precision sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/precision_fine_sweep_summary.json`.
- Best max-precision fine profile: `fine_min0.94_max0.65_mkt0.94_fmin0.90_fmax0.75_score0.003`, 7 candidates, 7 fills, 7 wins / 0 losses, +758.15 bps, no stop-loss exits.
- Best return/precision compromise fine profile: `fine_min0.94_max0.65_mkt0.88_fmin0.90_fmax0.85_score0.006`, 21 candidates, 13 fills, 11 wins / 2 losses, +994.14 bps, no stop-loss exits, +79.34 bps versus equal-weight hold.
- Existing permissive-model 2/day coverage sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/coverage2_sweep_summary.json`.
- Existing permissive-model 2/day coverage sweep could not satisfy the approximate 182-fill full-validation target while staying positive; the best scanned high-coverage pocket reached 88 fills and +158.89 bps, below both target coverage and equal-weight hold.
- Added dataset-label shaping knobs to the trainer: `max_buy_after_trough_bars`, `max_dip_distance_bps`, `min_future_net_bps`, `max_success_drawdown_bps`, `stop_loss_bps`, and `max_target_net_bps`.
- Coverage-2 widened dataset output: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/summary.json`.
- Coverage-2 widened fixed-threshold result: 18,007 accepted candidates, 699 fills across 92 active trade days, 290 wins / 409 losses, -8592.92 bps, 190 stop-loss exits.
- Coverage-2 widened >=182-fill sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/coverage2_model_sweep_summary.json`.
- Best widened >=182-fill profile: `coverage2model_min0.95_max0.50_mkt0.80_fmin1.00_fmax1.00_score0.0020`, 1,552 candidates, 192 fills, 78 wins / 114 losses, -4178.63 bps, 59 stop-loss exits.
- Coverage-2 tight-stop dataset output: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/summary.json`.
- Coverage-2 tight-stop fixed-threshold result: 19,044 accepted candidates, 962 fills across 91 active trade days, 344 wins / 618 losses, -8849.99 bps, 463 stop-loss exits.
- Coverage-2 tight-stop >=182-fill sweep output: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/coverage2_tightstop_sweep_summary.json`.
- Best tight-stop >=182-fill profile: `tightstop_min0.88_max0.45_mkt0.88_fmin1.00_fmax1.00_score0.0005`, 1,528 candidates, 205 fills, 82 wins / 123 losses, -2910.04 bps, 103 stop-loss exits.
- Decision update: 2+ trades/day is mechanically achievable, but rejected under current labels/model because every coverage-satisfying profile found is strongly negative.
- Audit finding: the original staged false heads were not trained against actual simulator losers; they used `base_probability >= threshold AND actionable < 0.5`, and high-coverage sweeps often set false gates to `1.00`, bypassing the bad-trade detector.
- Trainer update: added `--false-label-mode bad-entry` to train second-stage false heads from base-confident predictions that would be bad entries under the configured forward stop/target criteria.
- Bad-entry false-label retrain output: `labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628/summary.json`.
- Bad-entry false-label retrain fixed result: 1,312 accepted candidates, 184 fills across 82 active trade days, 63 wins / 121 losses, -4100.19 bps, 34 stop-loss exits.
- Bad-entry false-label AUCs were high against their own label (`false_min_mean_auc=0.9018`, `false_max_mean_auc=0.9088`), but accepted target-before-stop precision was only 7.62%; this confirms the objective still does not select simulator winners at 2/day.
- Label/simulator mismatch diagnostic: `labs/results/one4all_false_minmax_lstm_label_mismatch_20260628/summary.json`.
- Root cause: labels use unordered future extrema and an easier `min_future_net_bps` threshold, while the simulator uses first-touch stop/target and the predicted target. In the bad-entry accepted universe, 86.48% of candidates had `future_peak_net_bps < target_net_bps`, so they could not hit the simulator target even if the loose max label looked acceptable.
- Experience memory: `docs/experiences/one4all-false-minmax-lstm-2026-06-28.md`.

## Acceptance Criteria

- Script accepts configurable train/validation months, 4h windows, model size, epochs, and thresholds.
- Summary records dataset split, symbols, architecture, metrics, thresholds, and artifacts.
- Backtest output uses existing paper simulation helpers and emits no order-capable code.
- Experience document records positive or negative result with exact artifact paths and next decision.
