# All4One 5-Year Volume-Universe Retrain - 2026-06-26

## Summary

This is a research-only Binance Spot paper-trading experiment. It does not add or use a mainnet order path.

The experiment downloaded five years of 5-minute candles for the top mechanically pre-screened USDT spot pairs that existed at the 5-year start and ranked highest by actual summed daily quote volume. It then retrained the All4One outcome heads and a larger multi-pair LSTM cascade, validating separately on the last 6 months, 3 months, and 1 month.

The tuned validation pockets were positive in all three windows, but fixed thresholds did not generalize from 6m into 3m/1m. Treat this as a promising long-history research direction, not a promoted strategy.

## Data Universe

Selection method:

- Pull current USDT spot candidates.
- Apply the project mechanical halal pre-screen.
- Require existence at the start of the 5-year window.
- Rank by summed actual daily quote volume over the lookback.
- Select top 10.

Selected symbols:

| Rank | Symbol | 5y quote volume |
|---:|---|---:|
| 1 | BTCUSDT | 4,437,935,543,250 |
| 2 | ETHUSDT | 2,293,516,280,879 |
| 3 | SOLUSDT | 804,387,119,374 |
| 4 | XRPUSDT | 574,586,901,318 |
| 5 | BNBUSDT | 448,732,074,017 |
| 6 | DOGEUSDT | 440,316,677,900 |
| 7 | SHIBUSDT | 266,436,157,134 |
| 8 | ADAUSDT | 238,090,810,188 |
| 9 | AVAXUSDT | 181,558,334,489 |
| 10 | TRXUSDT | 151,744,870,695 |

Important compliance note: these pairs are `needs_scholar_review`. The selection is mechanical and not a halal ruling.

Coverage audit:

| Symbol | Rows | First candle UTC | Last candle UTC |
|---|---:|---|---|
| ADAUSDT | 525,794 | 2021-06-26 04:20 | 2026-06-26 04:15 |
| AVAXUSDT | 525,794 | 2021-06-26 04:20 | 2026-06-26 04:15 |
| BNBUSDT | 525,794 | 2021-06-26 04:35 | 2026-06-26 04:30 |
| BTCUSDT | 525,794 | 2021-06-26 03:55 | 2026-06-26 03:50 |
| DOGEUSDT | 525,794 | 2021-06-26 04:20 | 2026-06-26 04:15 |
| ETHUSDT | 525,794 | 2021-06-26 03:55 | 2026-06-26 03:50 |
| SHIBUSDT | 525,794 | 2021-06-26 04:20 | 2026-06-26 04:15 |
| SOLUSDT | 525,794 | 2021-06-26 03:55 | 2026-06-26 03:50 |
| TRXUSDT | 525,794 | 2021-06-26 04:30 | 2026-06-26 04:25 |
| XRPUSDT | 525,794 | 2021-06-26 03:55 | 2026-06-26 03:50 |

## Model Setup

Outcome heads:

- Inputs: OHLCV-derived All4One indicators.
- Targets: `high_mfe`, `stop_hit_risk`, `target_before_stop`, close-return, volatility, and excursion regressions.
- Model family: histogram gradient boosting classifiers/regressors.
- Purpose: predict high favorable excursion and stop-risk gates.

Multi-pair LSTM:

- Inputs: all 10-pair OHLCV+indicator wide inputs.
- Lookback: 144 bars, 12 hours.
- Architecture: input projection, 2-layer LSTM, pooled/last hidden concat, 5 residual FFN blocks.
- Heads: buy/minimum signal, best-symbol classification, predicted future peak.
- Loss: focal-weighted buy loss plus symbol and peak heads.
- Practical training change: deterministic balanced sequence caps were added because the uncapped 10-epoch CPU run was too slow.

## Validation Results

Best tuned cascade rows:

| Validation | Best profile | Return bps | Hold delta bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops | Max gap hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 months | `grid_b0.75_m0.65_s0.60` | +664.40 | +4426.44 | 33 | 20 / 13 | 60.61% | 1615.50 | 3 | 662.42 |
| 3 months | `grid_b0.70_m0.75_s0.70` | +274.05 | +2420.63 | 16 | 10 / 6 | 62.50% | 1403.82 | 5 | 813.75 |
| 1 month | `grid_b0.80_m0.80_s0.90` | +873.37 | +3277.86 | 19 | 12 / 7 | 63.16% | 1718.65 | 6 | 170.83 |

LSTM buy metrics:

| Validation | Train months | Epochs | Train cap | Buy AUC | Precision @0.75 | Best threshold | Best precision | Selected rows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 months | 54 | 8 | 180,000 | 0.9435 | 0.6298 | 0.80 | 0.6929 | 5,165 |
| 3 months | 57 | 5 | 100,000 | 0.9402 | 0.6371 | 0.80 | 0.7037 | 2,207 |
| 1 month | 59 | 4 | 100,000 | 0.9410 | 0.6242 | 0.85 | 0.7627 | 354 |

Fixed-threshold check using the 6-month best thresholds:

| Validation | Return bps | Fills | Wins / losses | Win rate | Comment |
|---|---:|---:|---:|---:|---|
| 6 months | +664.40 | 33 | 20 / 13 | 60.61% | Tuned on this validation grid |
| 3 months | -230.58 | 9 | 6 / 3 | 66.67% | Positive win rate but negative expectancy |
| 1 month | -582.84 | 5 | 2 / 3 | 40.00% | Failed |

## Interpretation

The larger LSTM learned the buy/minimum target much better than prior short-history attempts. The problem moved from "can the model detect candidate rows?" to "can thresholds and exits generalize without validation-window tuning?"

The separately tuned pockets are encouraging because all three validation windows beat equal-weight hold. The failure of the 6-month fixed threshold on 3m/1m is the main blocker. The next useful experiment is not simply "make it bigger"; it is a walk-forward calibration protocol where thresholds are tuned on a calibration slice and frozen for the next unseen slice.

The strategy also remains too sparse for a practical daily system. The best 6m and 3m profiles have very large max entry gaps, so any practical version needs a fallback/coverage layer trained on this 5-year universe.

## Recent-Regime Signal-Heavy Follow-Up

After the first 5-year matrix, a second pass tested the user's hypothesis: train on less history, lower the learning rate, and weight the buy/minimum signal more strongly.

Changes:

- Training history: last 12 months before validation instead of 57-59 months.
- Learning rate: `0.0003`.
- Buy/minimum loss: `buy_loss_multiplier=3.5`, `focal_gamma=2.0`.
- Balanced sequence cap: 90,000 rows with 50% positive/minimum rows.
- Dropout: `0.30`.

Comparison:

| Run | Return bps | Hold delta bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops | Max gap hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 57m train / 3m validation | +274.05 | +2420.63 | 16 | 10 / 6 | 62.50% | 1403.82 | 5 | 813.75 |
| 12m signal-heavy / 3m validation | +688.64 | +2835.22 | 24 | 16 / 8 | 66.67% | 1999.87 | 7 | 582.50 |
| 59m train / 1m validation | +873.37 | +3277.86 | 19 | 12 / 7 | 63.16% | 1718.65 | 6 | 170.83 |
| 12m signal-heavy / 1m validation | +378.05 | +2782.54 | 6 | 5 / 1 | 83.33% | 280.00 | 1 | 293.75 |

The recent-regime signal-heavy recipe improved the 3m validation result and gave a very clean 1m pocket. It also lowered global buy AUC compared with longer-history training, so the gain appears to come from better recent-regime selectivity rather than a universally stronger model. The 1m profile is too sparse to promote.

## Weekly 2-Week Continuous Retraining

A weekly walk-forward runner was added to test a stricter version of the idea: for each validation week in the latest 13 weeks, train fresh models using only the previous 2 weeks of past data, then backtest the next week.

Fixed-gate setup:

- Training cadence: 2 weeks train, 1 week validation, repeated for 13 folds.
- LSTM recipe: signal-heavy, lower learning rate, 144-bar lookback, 2 LSTM layers, 4 residual FFN blocks, 4 epochs.
- Fixed gate from the recent 3m signal-heavy run: `buy>=0.60`, `high_mfe>=0.75`, `stop_hit_risk<=0.80`.

Honest fixed-gate aggregate:

| Metric | Value |
|---|---:|
| Folds | 13 |
| Fills | 77 |
| Wins / losses | 38 / 39 |
| Win rate | 49.35% |
| Compounded trade-path return | -284.03 bps |
| Sum fold return | -258.69 bps |
| Sum return vs equal-weight hold | +2001.51 bps |
| Positive return folds | 5 / 13 |
| Positive vs hold folds | 10 / 13 |
| Realized loss | 4827.38 bps |
| Stop exits | 10 |

This first continuous-retraining gate was not profitable, although it beat equal-weight hold during a weak market period. The weekly folds show unstable pair selection and candidate quality.

A retrospective threshold grid was also run on the saved weekly predictions. This does not retrain models, but it does select thresholds after seeing the 13-week validation frontier, so it is a diagnostic only.

Best retrospective row:

| Gate | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops |
|---|---:|---:|---:|---:|---:|---:|
| `buy>=0.75`, `mfe>=0.75`, `stop<=0.90` | +1870.83 | 67 | 40 / 27 | 59.70% | 3093.20 | 7 |

Interpretation: weekly retraining is not enough by itself. The stricter retrospective gate says there is usable signal in the weekly predictions, but threshold calibration must be made causal: tune on prior week(s), then freeze for the next week.

## One4All Single Shared Model Naming

The single model that consumes all ten pair OHLCV+indicator histories together is now named **One4All**. The intended One4All head contract is:

- `pair2buy`: categorical pair-selection head across the ten configured symbols.
- `is_min`: binary actionable-minimum / dip-detection head.
- `is_max_pair1` ... `is_max_pair10`: one binary max/exit-condition head per pair.
- `market_confidence`: scalar quality/confidence head for whether the market context allows a trade.
- `expected_peak_net_bps`: auxiliary upside regression head.

The current script `scripts/train_all4one_multipair_lstm_best_min.py` has been renamed in metadata to `one4all_single_model_minmax` and exposes `One4AllMinMaxLstm` while keeping the old class name as an alias so existing runners continue to work. The trainer now emits all target heads. `is_min` and `market_confidence` currently share the any-valid-setup target, `pair2buy` uses the best-symbol target, `is_max_pair1` ... `is_max_pair10` use each pair's per-row max/success condition, and `expected_peak_net_bps` remains the auxiliary regression target.

## Shared Multi-Output Outcome Model

The separate tree outcome heads were replaced with one shared-trunk neural model because all heads use the same OHLCV+indicator input row. This tests whether shared representation learning is better than independent tree heads.

Setup:

- Input: same `SYMBOL_FEATURES_5M` row features as the tree heads.
- Architecture: residual MLP, width 768, 9 residual blocks, dropout 0.25.
- Outputs: `target_before_stop`, `stop_hit_risk`, `positive_close_return`, `high_mfe`, `high_future_volatility`.
- Training: 12 months before latest-3m validation, 25 epochs.
- Comparison: same latest-3m LSTM predictions as the recent 12m signal-heavy tree-head cascade.

Result:

| Outcome model | Return bps | Hold delta bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate tree heads | +688.64 | +2835.22 | 24 | 16 / 8 | 66.67% | 1999.87 | 7 |
| Shared multi-output MLP | +1255.18 | +3412.86 | 43 | 26 / 17 | 60.47% | 2909.53 | 7 |

The shared model improved ROI and trade count, but reduced win rate. Its raw target metrics were not stronger than the trees: `high_mfe` AUC was 0.6017 and `stop_hit_risk` AUC was 0.6253. The cascade improvement likely comes from a different ranking/score shape, not better standalone target classification.

Decision: keep the shared multi-output model as a max-ROI candidate, but do not treat it as a precision upgrade until it survives causal threshold calibration.

### 2-Week Continuous Retraining With Multi-Output Heads

The shared multi-output outcome model was also tested inside the 2-week weekly retraining harness. Each weekly fold trained fresh multi-output heads on only the previous 2 weeks, then validated the next week. Model checkpoint saving was disabled for this run to avoid filling the local disk; CSV results and summaries were preserved.

Gate used: `buy>=0.75`, `high_mfe>=0.75`, `stop_hit_risk<=0.90`.

| Weekly outcome model | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Tree heads, original fixed gate | -284.03 | 77 | 38 / 39 | 49.35% | 4827.38 | 10 | Clean fixed run |
| Tree heads, retrospective best grid | +1870.83 | 67 | 40 / 27 | 59.70% | 3093.20 | 7 | Not clean OOS |
| Multi-output MLP, fixed strict gate | -1748.35 | 63 | 26 / 37 | 41.27% | 4775.32 | 8 | Clean fixed run |

Result: the multi-output MLP is worse under the 2-week cadence. It likely needs more than two weeks of training data to stabilize its shared representation. For weekly 2w retraining, the separate tree heads remain the better outcome family.

### Augmented Tree Heads For 2-Week Continuous Retraining

The next test kept the same weekly 2w retraining structure and the separate tree-head outcome family, but added more input context to the tree heads. The goal was to improve the previous retrospective tree diagnostic row:

`buy>=0.75`, `high_mfe>=0.75`, `stop_hit_risk<=0.90`: +1870.83 bps, 67 fills, 40 / 27 wins/losses, 59.70% win rate.

Added tree-head features:

- Intraday time cycle: `x_time_sin`, `x_time_cos`
- Day-of-week cycle: `x_dow_sin`, `x_dow_cos`
- Raw price/volume scale context: `x_log_close`, `x_log_quote_volume`
- Candle close position inside the bar: `x_range_position`
- Symbol identity one-hot columns for the ten-pair universe

Clean weekly fixed-gate result using the same strict diagnostic gate:

| Outcome heads | Gate | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops | Positive folds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base tree heads | `buy>=0.60`, `mfe>=0.75`, `stop<=0.80` | -284.03 | 77 | 38 / 39 | 49.35% | 4827.38 | 10 | 5 / 13 |
| Base tree heads, retrospective | `buy>=0.75`, `mfe>=0.75`, `stop<=0.90` | +1870.83 | 67 | 40 / 27 | 59.70% | 3093.20 | 7 | Diagnostic only |
| Augmented tree heads | `buy>=0.75`, `mfe>=0.75`, `stop<=0.90` | -1105.84 | 98 | 51 / 47 | 52.04% | 6298.78 | 11 | 4 / 13 |
| Augmented tree heads, retrospective | `buy>=0.85`, `mfe>=0.80`, `stop<=0.75` | +849.97 | 45 | 27 / 18 | 60.00% | 2365.99 | 5 | Diagnostic only |

The augmented tree-head inputs did not improve the weekly strategy. The clean fixed-gate run overtraded, especially in the last three folds, and the best retrospective threshold row was still far below the base tree retrospective champion. The added symbol/time/scale context likely helped the trees specialize to very short local regimes, but with only 2 weeks of training data per fold that specialization did not generalize reliably to the next week.

Decision: do not replace the base tree heads with this augmented feature set for the 2w cadence. The next improvement should make threshold calibration causal, or add longer rolling training history for augmented heads, rather than adding more raw row context to a two-week tree window.

## Artifacts

- Data prep script: `scripts/prepare_all4one_5y_volume_universe.py`
- Data manifest: `labs/results/all4one_5y_volume/halal_top10_5y_volume_5m.json`
- Coverage audit: `labs/results/all4one_5y_volume/candle_coverage_audit.json`
- Validation matrix: `labs/results/all4one_5y_volume/validation_matrix_20260626.json`
- Recent 12m signal-heavy comparison: `labs/results/all4one_5y_volume/recent12m_signalheavy_comparison_20260626.json`
- Weekly 2w continuous retrain runner: `scripts/train_all4one_weekly_continuous_retrain.py`
- Weekly 2w continuous retrain summary: `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/summary.json`
- Weekly threshold diagnostic frontier: `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/weekly_threshold_refit_frontier.csv`
- Weekly result digest: `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/weekly_2w_result_digest.json`
- Shared multi-output outcome runner: `scripts/train_all4one_multioutput_outcome_mlp.py`
- Shared multi-output latest-3m summary: `labs/results/all4one_5y_volume/multioutput_outcome_mlp_recent12m_val3m_3x_v1_20260626/summary.json`
- Shared multi-output target metrics: `labs/results/all4one_5y_volume/multioutput_outcome_mlp_recent12m_val3m_3x_v1_20260626/target_metrics.csv`
- Weekly 2w multi-output summary: `labs/results/all4one_5y_volume/weekly_2w_multioutput_outcome_signalheavy_v3_20260626/summary.json`
- Weekly 2w multi-output vs tree comparison: `labs/results/all4one_5y_volume/weekly_2w_multioutput_vs_tree_comparison_20260626.json`
- Weekly 2w augmented-tree summary: `labs/results/all4one_5y_volume/weekly_2w_tree_augmented_strict_v2_20260626/summary.json`
- Weekly 2w augmented-tree retrospective frontier: `labs/results/all4one_5y_volume/weekly_2w_tree_augmented_strict_v2_20260626/weekly_augmented_threshold_refit_frontier.csv`
- 6m outcome heads: `labs/results/all4one_5y_volume/outcome_targets_val6m_big_v1_20260626/summary.json`
- 6m LSTM: `labs/results/all4one_5y_volume/multipair_lstm_val6m_big_capped_v2_20260626/summary.json`
- 6m cascade: `labs/results/all4one_5y_volume/cascade_val6m_big_capped_v2_20260626/summary.json`
- 3m outcome heads: `labs/results/all4one_5y_volume/outcome_targets_val3m_big_v1_20260626/summary.json`
- 3m LSTM: `labs/results/all4one_5y_volume/multipair_lstm_val3m_big_capped_v1_20260626/summary.json`
- 3m cascade: `labs/results/all4one_5y_volume/cascade_val3m_big_capped_v1_20260626/summary.json`
- 1m outcome heads: `labs/results/all4one_5y_volume/outcome_targets_val1m_big_v1_20260626/summary.json`
- 1m LSTM: `labs/results/all4one_5y_volume/multipair_lstm_val1m_big_capped_v1_20260626/summary.json`
- 1m cascade: `labs/results/all4one_5y_volume/cascade_val1m_big_capped_v1_20260626/summary.json`
- Recent 12m 3m cascade: `labs/results/all4one_5y_volume/cascade_recent12m_val3m_signalheavy_v1_20260626/summary.json`
- Recent 12m 1m cascade: `labs/results/all4one_5y_volume/cascade_recent12m_val1m_signalheavy_v1_20260626/summary.json`

## Next Steps

1. Add a walk-forward calibration runner for the 5-year cascade.
2. Include the 12m signal-heavy recipe in the walk-forward comparison.
3. Extend weekly retraining with causal threshold calibration: tune on week `N`, apply to week `N+1`.
4. Compare tree heads vs shared multi-output MLP under the same causal calibration protocol.
5. Add a daily/fallback coverage layer using this new 5-year universe.
6. Speed up the All4One feature builder by avoiding fragmented DataFrame inserts.
