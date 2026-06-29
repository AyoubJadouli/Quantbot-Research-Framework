# One4All False-Min/False-Max LSTM

Status: active

Last updated: 2026-06-28

## Compact Summary

Built a research-only staged One4All LSTM that consumes 10-pair 5m OHLCV+indicator windows, predicts per-pair 4h current-min and future-max heads, then appends first-pass probabilities to train false-min and false-max heads. The first fixed thresholds produced no trades; a validation-tuned targeted threshold sweep found a positive pocket, but it lagged equal-weight hold. A second permissive retrain generated far more trades but turned strongly negative at loose gates; precision-focused thresholding on that same model found a much better high-confidence pocket. A later dataset/model refinement hit the requested 2+ trades/day target mechanically, but precision and capital preservation collapsed, so the high-coverage variant is rejected. A follow-up audit found the original false heads were not trained against actual simulator losing trades; a corrected `bad-entry` false-label retrain still met 2/day but failed badly, showing the 2/day target needs a different objective rather than more permissive gates.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Fixed thresholds | Validation `2026-03-24T00:15Z` to `2026-06-23T07:45Z` | 0.00 bps | +914.80 bps equal-weight hold | 0 | 0 / 0 | Defaults were too strict; no accepted candidates |
| Targeted validation sweep best profile | Same 3m validation | +494.33 bps | +914.80 bps equal-weight hold | 18 | 11 / 7 | Validation-tuned; profile `min0.85_max0.45_mkt0.85_fmin0.90_fmax0.75_score0.020` |
| Permissive retrain fixed profile | Same 3m validation | -6487.99 bps | +914.80 bps equal-weight hold | 443 | 193 / 250 | More trades achieved, but expectancy collapsed; 56 stop-loss exits |
| Permissive retrain swept best profile | Same 3m validation | -942.50 bps | +914.80 bps equal-weight hold | 48 | 24 / 24 | Best higher-coverage sweep row remained negative; 8 stop-loss exits |
| Precision fine sweep max precision | Same 3m validation | +758.15 bps | +914.80 bps equal-weight hold | 7 | 7 / 0 | Validation-tuned; 100% win rate, no stop losses, profile `fine_min0.94_max0.65_mkt0.94_fmin0.90_fmax0.75_score0.003` |
| Precision fine sweep return/precision compromise | Same 3m validation | +994.14 bps | +914.80 bps equal-weight hold | 13 | 11 / 2 | Validation-tuned; 84.62% win rate, no stop losses, profile `fine_min0.94_max0.65_mkt0.88_fmin0.90_fmax0.85_score0.006` |
| Existing permissive model coverage sweep | Same 3m validation | +158.89 bps best scanned high-coverage pocket | +914.80 bps equal-weight hold | 88 | Not recorded in summary | Could not reach the requested 182 fills while staying positive |
| Coverage-2 widened dataset fixed profile | Same 3m validation | -8592.92 bps | +914.80 bps equal-weight hold | 699 | 290 / 409 | Meets 2+ trades/day, but rejected; 190 stop-loss exits |
| Coverage-2 widened dataset best >=182-fill profile | Same 3m validation | -4178.63 bps | +914.80 bps equal-weight hold | 192 | 78 / 114 | Best high-coverage sweep row; still strongly negative |
| Coverage-2 tight-stop dataset fixed profile | Same 3m validation | -8849.99 bps | +914.80 bps equal-weight hold | 962 | 344 / 618 | More trades, worse precision; 463 stop-loss exits |
| Coverage-2 tight-stop best >=182-fill profile | Same 3m validation | -2910.04 bps | +914.80 bps equal-weight hold | 205 | 82 / 123 | Best high-coverage tight-stop sweep row; still rejected |
| Bad-entry false-label retrain fixed profile | Same 3m validation | -4100.19 bps | +914.80 bps equal-weight hold | 184 | 63 / 121 | Meets 2+ trades/day after retraining false heads on base-confident bad-entry labels, but win rate worsened to 34.24% |
| Label/simulator mismatch diagnostic | Same 3m validation | Diagnostic only | N/A | N/A | N/A | In the bad-entry accepted universe, 86.48% of candidates had future peak below the simulator target; labels used unordered extrema but simulator used first-touch stop/target |

## Evidence

- Trainer: `scripts/train_one4all_false_minmax_lstm.py`
- ExecPlan: `docs/exec-plans/active/0023-one4all-false-minmax-lstm.md`
- Main summary: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/summary.json`
- Threshold sweep summary: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/threshold_sweep_summary.json`
- Final validation predictions: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/validation_predictions.csv`
- Base validation predictions: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/base_validation_predictions.csv`
- Candidate frontier: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/validation_candidate_threshold_frontier.csv`
- Simulated frontier: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/validation_threshold_sweep.csv`
- Best trades: `labs/results/one4all_false_minmax_lstm_12m3m_20260628/best_return_validation_trades.csv`
- Permissive retrain summary: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/summary.json`
- Permissive retrain threshold sweep summary: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/permissive_threshold_sweep_summary.json`
- Permissive retrain best higher-coverage trades: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/best_return_permissive_validation_trades.csv`
- Precision frontier, strict model: `labs/results/one4all_false_minmax_precision_frontier_strict_20260628.csv`
- Precision frontier, permissive model: `labs/results/one4all_false_minmax_precision_frontier_permissive_20260628.csv`
- Combined precision profile simulation summary: `labs/results/one4all_false_minmax_precision_profile_simulation_summary_20260628.json`
- Permissive fine precision sweep summary: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/precision_fine_sweep_summary.json`
- Max-precision trades: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/precision_fine_min0.94_max0.65_mkt0.94_fmin0.90_fmax0.75_score0.003_trades.csv`
- Return/precision compromise trades: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/precision_fine_min0.94_max0.65_mkt0.88_fmin0.90_fmax0.85_score0.006_trades.csv`
- Existing permissive model 2/day coverage candidate frontier: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/coverage2_candidate_frontier.csv`
- Existing permissive model 2/day coverage simulations: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/coverage2_simulations.csv`
- Existing permissive model 2/day coverage summary: `labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628/coverage2_sweep_summary.json`
- Coverage-2 widened dataset summary: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/summary.json`
- Coverage-2 widened dataset sweep summary: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/coverage2_model_sweep_summary.json`
- Coverage-2 widened dataset candidate frontier: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/coverage2_model_candidate_frontier.csv`
- Coverage-2 widened dataset simulations: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/coverage2_model_simulations.csv`
- Coverage-2 widened dataset best >=182-fill trades: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628/coverage2model_min0.95_max0.50_mkt0.80_fmin1.00_fmax1.00_score0.0020_trades.csv`
- Coverage-2 tight-stop dataset summary: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/summary.json`
- Coverage-2 tight-stop dataset sweep summary: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/coverage2_tightstop_sweep_summary.json`
- Coverage-2 tight-stop dataset candidate frontier: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/coverage2_tightstop_candidate_frontier.csv`
- Coverage-2 tight-stop dataset simulations: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/coverage2_tightstop_simulations.csv`
- Coverage-2 tight-stop dataset best >=182-fill trades: `labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628/tightstop_min0.88_max0.45_mkt0.88_fmin1.00_fmax1.00_score0.0005_trades.csv`
- Bad-entry false-label retrain summary: `labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628/summary.json`
- Bad-entry false-label retrain predictions: `labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628/validation_predictions.csv`
- Bad-entry false-label retrain accepted candidates: `labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628/accepted_candidates.csv`
- Bad-entry false-label retrain trades: `labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628/validation_trades.csv`
- Label/simulator mismatch diagnostic summary: `labs/results/one4all_false_minmax_lstm_label_mismatch_20260628/summary.json`
- Smoke summary: `labs/results/one4all_false_minmax_lstm_smoke_20260628/summary.json`

## Academic Context Checked

Search keyword families used: `triple barrier labeling`, `first touch stop loss take profit`, `MFE MAE trading labels`, `forecast-to-trade transaction costs`, `crypto high-frequency noise`, `backtest overfitting`, and `neural network calibration`.

- Triple-barrier labeling is the relevant academic framing: label construction should encode profit barrier, stop barrier, and time barrier, not just unordered future max/min. See Kang 2025, `Stock Price Prediction Using Triple Barrier Labeling and Raw OHLCV Data`: https://arxiv.org/abs/2504.02249.
- Crypto OHLCV sequence models can improve only if labels and model size are chosen carefully; see Bieganowski and Ślepaczuk 2024 on noisy crypto data and triple-barrier labeling: https://arxiv.org/abs/2411.12753.
- Recent BTC walk-forward evidence says the main obstacle is often converting forecasts into trades after costs, not merely predictability; see Bysik and Ślepaczuk 2026: https://arxiv.org/abs/2606.00060.
- High-frequency crypto contains large noisy components and external burst regimes, so a high trade-count target amplifies weak labels; see Wątorek et al. 2023: https://arxiv.org/abs/2306.17095.
- Neural network probabilities can be poorly calibrated, so threshold gates should be calibrated separately before trust; see Guo et al. 2017: https://arxiv.org/abs/1706.04599.
- Crypto backtests are prone to false positives and overfit strategy selection; see Gort et al. 2022/2023: https://arxiv.org/abs/2209.05559.

## Parameters And Assumptions

- Dataset: `data/klines/public_2y_top_halal_5m`
- Split: 12 months train before 3 months validation; 5m timeframe.
- Symbols: 10 public halal pairs from the candle directory.
- Windows: 4h current-min/dip lookback and 4h future-max/exit label window.
- Model: LSTM hidden 128, 3 LSTM layers, FFN width 192, 4 residual FFN blocks, lookback 96 bars, dropout 0.25.
- Training: base pass 2 epochs; staged false-head pass 1 epoch; max 30,000 capped train sequences.
- Safety/compliance: paper simulator only; no broker-native order path or mainnet capability.
- Training command:

```bash
.venv/bin/python scripts/train_one4all_false_minmax_lstm.py \
  --out labs/results/one4all_false_minmax_lstm_12m3m_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --base-epochs 2 --false-epochs 1 --batch-size 256 \
  --max-train-sequences 30000 --min-positive-fraction 0.40
```

- Permissive retraining command:

```bash
.venv/bin/python scripts/train_one4all_false_minmax_lstm.py \
  --out labs/results/one4all_false_minmax_lstm_12m3m_permissive_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --base-epochs 2 --false-epochs 1 --batch-size 256 \
  --max-train-sequences 30000 --min-positive-fraction 0.50 \
  --false-label-threshold 0.75 --pair-max-loss-weight 1.10 \
  --false-min-loss-weight 0.25 --false-max-loss-weight 0.20 \
  --market-loss-weight 0.30 --min-pair-min-probability 0.45 \
  --min-pair-max-probability 0.35 --min-market-confidence 0.25 \
  --max-false-min-probability 0.90 --max-false-max-probability 0.95 \
  --min-pair-score 0.001 --min-predicted-net-bps 40 \
  --max-trades-per-day 12 --seed 20260629
```

- Coverage-2 widened dataset command:

```bash
.venv/bin/python scripts/train_one4all_false_minmax_lstm.py \
  --out labs/results/one4all_false_minmax_lstm_12m3m_coverage2_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --base-epochs 2 --false-epochs 1 --batch-size 256 \
  --max-train-sequences 36000 --min-positive-fraction 0.55 \
  --max-buy-after-trough-bars 4 --max-dip-distance-bps 70 \
  --min-future-net-bps 25 --max-success-drawdown-bps 180 \
  --stop-loss-bps 180 --max-target-net-bps 180 \
  --min-predicted-net-bps 30 --max-trades-per-day 24 \
  --min-pair-min-probability 0.35 --min-pair-max-probability 0.25 \
  --min-market-confidence 0.20 --max-false-min-probability 0.95 \
  --max-false-max-probability 0.95 --min-pair-score 0.0005
```

- Coverage-2 tight-stop dataset command:

```bash
.venv/bin/python scripts/train_one4all_false_minmax_lstm.py \
  --out labs/results/one4all_false_minmax_lstm_12m3m_coverage2_tightstop_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --base-epochs 2 --false-epochs 1 --batch-size 256 \
  --max-train-sequences 36000 --min-positive-fraction 0.55 \
  --max-buy-after-trough-bars 4 --max-dip-distance-bps 70 \
  --min-future-net-bps 25 --max-success-drawdown-bps 80 \
  --stop-loss-bps 80 --max-target-net-bps 120 \
  --min-predicted-net-bps 30 --max-trades-per-day 24 \
  --min-pair-min-probability 0.35 --min-pair-max-probability 0.25 \
  --min-market-confidence 0.20 --max-false-min-probability 0.95 \
  --max-false-max-probability 0.95 --min-pair-score 0.0005
```

- Bad-entry false-label retraining command:

```bash
.venv/bin/python scripts/train_one4all_false_minmax_lstm.py \
  --out labs/results/one4all_false_minmax_lstm_12m3m_badentry_coverage2_20260628 \
  --train-months 12 --validation-months 3 --lookback-bars 96 \
  --hidden-size 128 --lstm-layers 3 --ffn-width 192 --ffn-layers 4 \
  --base-epochs 2 --false-epochs 2 --batch-size 256 \
  --max-train-sequences 36000 --min-positive-fraction 0.55 \
  --max-buy-after-trough-bars 4 --max-dip-distance-bps 70 \
  --min-future-net-bps 25 --max-success-drawdown-bps 120 \
  --stop-loss-bps 120 --max-target-net-bps 160 \
  --min-predicted-net-bps 30 --max-trades-per-day 24 \
  --false-label-mode bad-entry --false-label-threshold 0.55 \
  --pair-min-loss-weight 0.65 --pair-max-loss-weight 0.90 \
  --false-min-loss-weight 1.25 --false-max-loss-weight 1.25 \
  --market-loss-weight 0.30 --best-pair-loss-weight 0.40 \
  --peak-loss-weight 0.10 --min-pair-min-probability 0.45 \
  --min-pair-max-probability 0.35 --min-market-confidence 0.25 \
  --max-false-min-probability 0.55 --max-false-max-probability 0.55 \
  --min-pair-score 0.001 --seed 20260630
```

## What Worked

- The staged training completed quickly enough on CPU and wrote base/final predictions, checkpoints, accepted candidates, and trade artifacts.
- False-min and false-max heads showed strong validation label ranking AUCs in the fixed-threshold run: false-min mean AUC `0.9078`, false-max mean AUC `0.8668`.
- A validation-tuned profile found positive paper PnL with no stop-loss exits: +494.33 bps over 18 fills.
- The permissive retrain successfully increased frequency: fixed gates produced 443 fills over 91 active trade days.
- False-head ranking stayed strong in the permissive run: false-min mean AUC `0.9224`, false-max mean AUC `0.9265`.
- Precision frontiers found 100% predicted-pair actionable-label pockets in both strict and permissive models.
- The best fine precision profile produced 7/7 winning paper trades, +758.15 bps, and no stop-loss exits.
- A less strict fine profile produced 13 fills, 11 wins / 2 losses, +994.14 bps, no stop-loss exits, and beat equal-weight hold by +79.34 bps on this validation slice.
- The trainer now exposes dataset-label shaping knobs for coverage experiments: max bars after trough, max dip distance, minimum future net bps, success drawdown cap, stop-loss bps, and max target net bps.
- The widened coverage dataset achieved the requested trade frequency at fixed gates: 699 fills over 92 active trade days, or 7.60 fills/day.
- The tight-stop coverage dataset also achieved the requested trade frequency: 962 fills over 91 active trade days, or 10.57 fills/day.
- The trainer now supports `--false-label-mode bad-entry`, which trains false heads from base-confident predictions that would be bad entries under the configured forward stop/target criteria.
- The bad-entry retrain learned its own false labels by AUC (`false_min_mean_auc=0.9018`, `false_max_mean_auc=0.9088`) and still produced 184 fills, satisfying the approximate 2/day full-validation count.

## What Failed

- Fixed default thresholds accepted zero candidates.
- The positive swept profile underperformed equal-weight hold by -420.47 bps over the same validation window.
- Pair-max ranking was weak in the fixed run (`pair_max_mean_auc=0.4889`), so the max head needs redesign before causal promotion.
- The permissive fixed profile lost -6487.99 bps with 56 stop-loss exits.
- Even the best higher-coverage permissive sweep profile lost -942.50 bps over 48 fills; there was no near-flat high-coverage profile in the simulated subset.
- The new precision pockets are tiny and validation-tuned; they are not proof of a causal live or paper-live policy.
- Higher-fill profiles still admit stop losses and weaker expectancy unless very strict confidence gates are used.
- The existing permissive model could not reach the requested approximately 182 fills for 2/day over the full validation period while staying positive; the best scanned high-coverage pocket had 88 fills and +158.89 bps.
- The widened coverage dataset fixed profile met frequency but lost -8592.92 bps with 190 stop-loss exits.
- The widened coverage dataset best >=182-fill sweep row still lost -4178.63 bps over 192 fills, with 78 wins / 114 losses and 59 stop-loss exits.
- The tight-stop dataset worsened fixed-gate behavior: -8849.99 bps over 962 fills, with 463 stop-loss exits.
- The tight-stop best >=182-fill sweep row still lost -2910.04 bps over 205 fills, with 82 wins / 123 losses and 103 stop-loss exits.
- The 2+ trades/day objective conflicts with current model precision under the available 5m 10-pair dataset and paper simulator assumptions.
- Audit finding: the earlier false-min/false-max heads were trained on `base_probability >= threshold AND actionable < 0.5`, not on actual simulated losing trades. In high-coverage sweeps the false gates were also often set to `1.00`, effectively bypassing the bad-trade detector.
- In the widened run, higher false-min probability was associated with lower bad-label rate among accepted candidates, so the false-min head acted more like a quality signal than a blocker.
- The corrected bad-entry retrain still failed: 184 fills, 63 wins / 121 losses, -4100.19 bps, and only 7.62% accepted target-before-stop precision.
- In the bad-entry retrain, accepted candidate `stop_hit_risk_probability` had weak/inverted ranking against bad target-before-stop labels (`auc_bad=0.4022` in the diagnostic), while actual stop-hit risk remained the main separator of losing trades.
- Root-cause diagnostic: current labels use unordered future-window extrema. `future_peak_net_bps` is the maximum high in the 4h future window and `future_trough_gross_bps` is the minimum low in the same window; the label does not know whether the stop or target happened first.
- Second root cause: the label threshold is easier than the trade exit. Pair-max/good-entry labels use `min_future_net_bps` such as 25 bps, while the simulator target uses `max(predicted_peak_net_bps, min_predicted_net_bps, min_exit_net_bps)` capped by `max_target_net_bps`. In the bad-entry accepted universe, 86.48% of candidates had `future_peak_net_bps < target_net_bps`, so many accepted trades were mathematically unable to hit the selected target.
- Independent first-touch diagnostic over all accepted candidates found low true win rates even before capital-gating: bad-entry 34.76%, coverage2 42.81%, tight-stop 34.17%, permissive 42.31%. This matches the realized loss-heavy profile and confirms the cause is label/exit mismatch, not just trade scheduling.

## Decision

Keep the false-min/false-max staged idea as research evidence only. Reject loose permissive gates, reject the 2+ trades/day coverage variants, and reject the corrected bad-entry false-label retrain because they violate capital preservation. Retain the precision fine-sweep profiles as the best current candidate for a causal walk-forward retest. The max-precision profile is too sparse to promote, while the 13-fill compromise is the best validation-tuned balance found so far.

## Next Action

- Freeze the fine precision thresholds and test them causally across rolling validation folds.
- Rework the objective to predict simulator-level first-touch `is_win`, expected value, and stop-before-target directly at the same target/stop used by the simulator before attempting another high-coverage target. Threshold loosening, near-min label widening, and bad-entry false-head retraining have already failed because the labels are not the executed trade event.
