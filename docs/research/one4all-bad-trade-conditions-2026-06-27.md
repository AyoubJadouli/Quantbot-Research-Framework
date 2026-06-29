# One4All Bad Trade Conditions - 2026-06-27

Scope: analysis of `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1/causal_validation_trades.csv`, joined back to saved weekly `cascade_scored_candidates.csv` rows from `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/`.

This is research-only paper-trading analysis. It does not add or imply any Binance mainnet order path.

## Result Being Explained

Focused one-fold causal threshold validation:

- Return: +1394.51 bps compounded trade path.
- Fills: 68.
- Wins/losses: 39 / 29.
- Win rate: 57.35%.
- Realized loss: 3158.60 bps.
- Stop losses: 6.
- Return versus equal-weight hold: +3308.19 bps.

The result is positive, but not clean enough to promote because a few loss clusters dominate the bad weeks.

## Main Cause

The bad result is not caused by many small random errors. It is caused by two failure modes:

1. Six full stop-loss trades created -1680 bps, more than half of all realized loss.
2. Twenty-three timeout losses added another -1478.60 bps, mostly when the predicted upside never arrived.

Target-hit trades were strong:

| Exit reason | Fills | Net bps sum | Average bps | Losses |
|---|---:|---:|---:|---:|
| `target_hit` | 20 | +3485.53 | +174.28 | 0 |
| `timeout_close` | 42 | -433.34 | -10.32 | 23 |
| `stop_loss` | 6 | -1680.00 | -280.00 | 6 |

The policy has useful winners, but the stop-loss tail is still too expensive.

## Bad Folds

The negative validation folds were:

| Fold | Fills | Wins/losses | Return sum | Realized loss | Stops | Worst |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10 | 5 / 5 | -97.59 | 317.73 | 0 | -127.07 |
| 8 | 8 | 4 / 4 | -194.06 | 606.60 | 1 | -280.00 |
| 9 | 2 | 1 / 1 | -19.12 | 108.58 | 0 | -108.58 |
| 13 | 8 | 3 / 5 | -419.13 | 1020.80 | 3 | -280.00 |

Fold 12 was positive but still dangerous: 13 fills, 7 losses, 745.74 bps realized loss, and 2 stops.

The causal selector often selected a threshold from a good prior fold and carried it into a different next-week regime. That is the transfer failure to fix.

## Symbol Contribution

| Symbol | Fills | Wins/losses | Net bps sum | Realized loss | Stops | Worst |
|---|---:|---:|---:|---:|---:|---:|
| ADAUSDT | 15 | 5 / 10 | -497.74 | 1208.05 | 2 | -280.00 |
| AVAXUSDT | 3 | 1 / 2 | -277.76 | 407.07 | 1 | -280.00 |
| ETHUSDT | 11 | 5 / 6 | +106.52 | 469.57 | 1 | -280.00 |
| SOLUSDT | 14 | 9 / 5 | +536.93 | 575.86 | 1 | -280.00 |
| DOGEUSDT | 12 | 8 / 4 | +551.96 | 330.52 | 1 | -280.00 |

ADAUSDT is the clearest bad contributor: frequent, loss-heavy, and responsible for the largest realized loss.

## Entry Conditions

Median entry conditions by outcome:

| Metric | Stop losses | Timeout losses | Target wins |
|---|---:|---:|---:|
| `buy_probability` | 0.7846 | 0.8296 | 0.8558 |
| `high_mfe_probability` | 0.7809 | 0.7681 | 0.8113 |
| `stop_hit_risk_probability` | 0.1970 | 0.1150 | 0.2753 |
| `target_net_bps` | 160.04 | 170.92 | 178.88 |
| `actual_future_peak_net_bps` | 27.72 | 22.76 | 270.63 |
| `actual_future_trough_gross_bps` | -380.10 | -113.95 | -54.60 |
| `ret_1h_bps` | -133.45 | -59.64 | -140.74 |
| `ret_4h_bps` | -176.67 | -45.74 | -170.99 |
| `x_drawdown_rank` | 0.15 | 0.20 | 0.40 |
| `x_volatility_rank` | 0.85 | 0.80 | 0.75 |

Interpretation:

- Bad trades are mostly entries where the model predicted a 160-170 bps target but the future peak was only about 23-28 bps.
- Stop losses had much deeper future troughs, around -380 bps median.
- The best pre-entry discriminator in this slice is not raw market weakness; winners also often occur in weak markets.
- The more useful warning shape is **deep drawdown rank plus high symbol volatility rank**.

## Stop-Risk Failure

The stop-risk head is not reliable inside the selected trade tail:

- Loss median `stop_hit_risk_probability`: 0.1150.
- Win median `stop_hit_risk_probability`: 0.1866.
- Target-hit median `stop_hit_risk_probability`: 0.2753.

Several full stops were assigned very low risk:

| Entry | Fold | Symbol | Stop-risk prob | High-MFE prob | Buy prob | Target | Actual peak | Actual trough |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2026-06-25 13:40 UTC | 13 | ADAUSDT | 0.0869 | 0.8439 | 0.9342 | 260.00 | 14.44 | -482.09 |
| 2026-06-24 14:00 UTC | 13 | ETHUSDT | 0.0806 | 0.8041 | 0.7788 | 116.33 | 61.82 | -553.54 |
| 2026-05-17 22:10 UTC | 8 | DOGEUSDT | 0.0249 | 0.7092 | 0.8742 | 139.62 | -14.56 | -431.24 |

This means the current threshold selector should not trust `stop_hit_risk_probability` as a monotonic safety signal without recalibration.

## Conditions To Test Next

Candidate blockers for the next causal run:

- Penalize or reject entries where `x_drawdown_rank <= 0.20` and `x_volatility_rank >= 0.80`.
- Add an ADAUSDT-specific caution profile, or require stricter `high_mfe_probability` and stronger predicted peak for ADAUSDT until it proves stable.
- Add a stop-risk calibration layer on selected candidates, because raw `stop_hit_risk_probability` is inverted/noisy in the accepted tail.
- Penalize threshold profiles by stop-loss count and worst-trade frequency, not just return and fill count.
- Add a fold-transfer penalty: if a threshold profile wins calibration with high realized loss, it should not be carried into the next fold without extra margin.

## Follow-Up Blocker Tests

The first blocker replay tested the focused causal threshold grid with the same saved weekly predictions:

| Variant | Return bps | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline focused causal | +1394.51 | 68 | 39 / 29 | 57.35% | 3158.60 | 6 | Previous reference |
| Block high-vol deep-drawdown | +1138.47 | 66 | 40 / 26 | 60.61% | 3098.68 | 6 | Better win rate, worse return |
| ADAUSDT excluded | +1711.18 | 58 | 36 / 22 | 62.07% | 2396.75 | 5 | Best return |
| ADAUSDT caution only | +1626.68 | 61 | 37 / 24 | 60.66% | 2721.75 | 6 | Helpful, weaker than exclusion |
| Stop/worst-trade score penalty | +1394.51 | 68 | 39 / 29 | 57.35% | 3158.60 | 6 | No threshold change |
| ADAUSDT excluded, 2-fold calibration | +1172.88 | 58 | 37 / 21 | 63.79% | 2358.83 | 4 | Higher win rate, lower return |
| ADAUSDT excluded plus high-vol/deep-drawdown block | +1692.14 | 58 | 36 / 22 | 62.07% | 2191.65 | 3 | Best risk-adjusted variant |
| ADAUSDT excluded, 30 bps roundtrip stress | +1001.59 | 57 | 33 / 24 | 57.89% | 2625.53 | 5 | Survives cost stress |

Interpretation:

- ADAUSDT was a real bad-condition cluster, not noise. Removing it improved return, win rate, and realized loss.
- The high-volatility/deep-drawdown blocker is too blunt alone, but useful after ADAUSDT exclusion because it reduced stops from 5 to 3 and realized loss from 2396.75 to 2191.65 bps while preserving almost all return.
- Harsher calibration scoring did not help by itself. The bad condition must be blocked or explicitly modeled; merely penalizing historical stops in the small calibration slice did not select a better profile.
- The best risk-adjusted current condition is: exclude ADAUSDT, and block entries with `x_drawdown_rank <= 0.20` plus `x_volatility_rank >= 0.80`.

## Decision

The bad trades are conditionally explainable, but the correct product lesson is not "hardcode ADAUSDT out." ADAUSDT was the observed cluster in this validation slice; the model should learn a generic per-pair bad-setup / blacklist probability so any configured pair can be rejected when it matches the same failure shape.

## Model Output Update

Implemented in `scripts/train_all4one_multipair_lstm_best_min.py` and wired into `scripts/train_one4all_staged_continuous.py`:

- New output head: `is_blacklisted_pair1_to_pair10`.
- New validation output columns: `predicted_pair_blacklist_probability`, `is_blacklisted_pairN_probability`, and symbol-named blacklist probabilities in the single trainer.
- New staged filter: `--max-pair-blacklist-probability`, default `0.60`, so a high min/max candidate can still be rejected before paper simulation.
- New training weight: `--blacklist-loss-weight`, default `0.35`.

The blacklist labels are future-informed training labels. At inference time, the model only uses the same pre-entry OHLCV, indicator, rank, and market-context features as the other heads.

## Ten Blacklist Label Cases

The blacklist target is per timestamp and per pair. A pair is labeled blacklisted when it is a dip candidate and any of these generic cases fire:

1. `stop_before_success`: forward trough reaches the configured stop area while future peak misses the modeled exit target.
2. `deep_stop_tail`: forward trough is at least 80 bps beyond the configured stop.
3. `no_target_deep_drawdown`: future peak misses the minimum success target and drawdown violates the success limit.
4. `weak_peak`: future peak reaches less than half of the required minimum net bps.
5. `raw_peak_fee_fail`: raw future peak after fees is below the success target.
6. `heavy_4h_momentum_break`: pair has a large 4h momentum breakdown at entry.
7. `sudden_1h_break`: pair has sharp 1h weakness with negative 4h context.
8. `high_vol_low_drawdown_rank`: pair is in the deepest drawdown rank bucket and highest volatility rank bucket.
9. `market_breadth_crash`: cross-pair breadth and 4h market return are both weak.
10. `volume_reversal_trap`: volume spike appears with weak candle location and negative 1h momentum.

Next validation should compare the staged walk-forward result with and without `--max-pair-blacklist-probability` and inspect `blacklist_labels.total_by_case` plus `pair_blacklist_mean_auc` before treating the head as reliable.
