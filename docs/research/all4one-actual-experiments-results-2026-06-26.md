# All4One Actual Experiments And Conclusions - 2026-06-26

This document records the actual research experiments run for the All4One / DL cascade family. All results are paper/research-only. No result here is a live-trading recommendation or a Binance mainnet order path.

## Executive Conclusion

The strongest current direction is still the All4One cross-pair idea with a multi-pair LSTM buy/pair selector plus separate outcome heads for high-MFE and stop-risk filtering. The best weekly 2-week continuous training evidence is not yet the highest retrospective result. The clean weekly fixed-gate runs remain weak, while retrospective grids show there is signal that needs causal calibration.

The current key benchmark is:

| Strategy | Validation style | Return bps | Fills | Wins / losses | Win rate | Conclusion |
|---|---|---:|---:|---:|---:|---|
| 5y 6m tuned cascade | Validation-tuned | +664.40 | 33 | 20 / 13 | 60.61% | Positive but threshold-tuned |
| 5y 3m tuned cascade | Validation-tuned | +274.05 | 16 | 10 / 6 | 62.50% | Positive but sparse |
| 5y 1m tuned cascade | Validation-tuned | +873.37 | 19 | 12 / 7 | 63.16% | Positive but short window |
| Recent-12m 3m signal-heavy | Validation-tuned | +688.64 | 24 | 16 / 8 | 66.67% | Best clean recent-regime block among tree heads |
| Recent-12m 1m signal-heavy | Validation-tuned | +378.05 | 6 | 5 / 1 | 83.33% | Too sparse to trust alone |
| Weekly 2w tree fixed gate | Causal weekly folds | -284.03 | 77 | 38 / 39 | 49.35% | Not profitable, but beats weak hold |
| Weekly 2w tree retrospective grid | Retrospective diagnostic | +1870.83 | 67 | 40 / 27 | 59.70% | Best weekly diagnostic, not clean OOS |
| Latest-3m shared multi-output MLP | Validation-tuned | +1255.18 | 43 | 26 / 17 | 60.47% | Higher ROI/fills, lower precision |
| Weekly 2w multi-output MLP | Causal weekly folds | -1748.35 | 63 | 26 / 37 | 41.27% | Failed under 2w training |
| Weekly 2w augmented tree fixed gate | Causal weekly folds | -1105.84 | 98 | 51 / 47 | 52.04% | Added data hurt stability |
| Weekly 2w augmented tree retrospective | Retrospective diagnostic | +849.97 | 45 | 27 / 18 | 60.00% | Better than fixed, worse than base tree diagnostic |
| One4All max-head-heavy label frontier | Latest 0.5m label validation | Label precision only | 125 selected | N/A | 71.20% label win precision | Best practical high-win One4All threshold |
| One4All pure-precision label frontier | Latest 0.5m label validation | Label precision only | 63 selected | N/A | 76.19% label win precision | Higher precision, weaker pair accuracy and recall |
| One4All single train best params | Latest 12m train / 3m validation | +1320.39 | 41 | 26 / 15 | 63.41% trade win rate | Best One4All result so far, validation-tuned |
| One4All 1D CNN | Latest 12m train / 3m validation | +550.28 | 8 | 6 / 2 | 75.00% trade win rate | Sparse high-win pocket, lower return |
| One4All Transformer 3L | Latest 12m train / 3m validation | -337.57 | 13 | 8 / 5 | 61.54% trade win rate | Better pair-max AUC, negative PnL |
| One4All Transformer compact 2L | Latest 12m train / 3m validation | +193.25 | 123 | 67 / 56 | 54.47% trade win rate | Best Transformer, worse than LSTM |
| One4All staged continuous practical | 90d walk-forward, 15d blocks | -1762.66 | 191 | 94 / 97 | 49.21% trade win rate | Label precision did not convert to trade PnL |
| One4All staged target-safe max labels | 90d walk-forward, 15d blocks | -2269.23 | 187 | 94 / 93 | 50.27% trade win rate | Slight win-rate gain, worse ROI/stops |
| One4All recent-1y + rolling-4m | 90d walk-forward, 15d blocks | -3176.44 | 190 | 90 / 100 | 47.37% trade win rate | Removing old pretrain worsened results |
| One4All staged retrospective gate | Retrospective threshold diagnostic | -230.52 | 26 | 14 / 12 | 53.85% trade win rate | Best win-rate grid row still negative |

## Data Pipeline

The five-year dataset uses public Binance Spot five-minute candles for the top ten mechanically screened USDT pairs that existed for the whole period and had the strongest actual daily quote volume:

`BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`, `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.

Coverage audit: each pair has 525,794 five-minute rows from 2021-06-26 to 2026-06-26.

Primary artifacts:

- `scripts/prepare_all4one_5y_volume_universe.py`
- `labs/results/all4one_5y_volume/halal_top10_5y_volume_5m.json`
- `labs/results/all4one_5y_volume/candle_coverage_audit.json`

The screening is mechanical and marked `needs_scholar_review`; it is not a halal ruling.

## Model Roles And Naming

The single shared model strategy is now named **One4All**. In this naming, One4All means one model sees all ten pair histories together and emits all trade-decision heads from the same shared sequence representation.

Target One4All output contract:

| Head | Shape | Role |
|---|---:|---|
| `pair2buy` | 10-way categorical | Selects which of the ten pairs should be bought if the setup is accepted. |
| `is_min` | Binary | Detects whether the current timestamp is an actionable cross-pair minimum/dip. |
| `is_max_pair1` ... `is_max_pair10` | 10 binary heads | Detects whether each pair is near or entering its modeled max/exit condition. |
| `market_confidence` | Scalar | Estimates whether the whole market context is good enough to allow any trade. |
| `expected_peak_net_bps` | Regression | Auxiliary ranking head for expected net upside after fees. |

Current implementation status: `scripts/train_all4one_multipair_lstm_best_min.py` now reports the strategy as `one4all_single_model_minmax` and the model class as `One4AllMinMaxLstm`. For compatibility with the existing weekly runner, the old import name remains an alias. The trainer now emits all target One4All heads. `is_min` is trained from the existing timestamp `buy_signal`; `pair2buy` is trained from the best-symbol label on positive rows; `is_max_pair1` ... `is_max_pair10` are trained from each pair's dip-candidate plus future net peak condition; `market_confidence` is currently trained from the same any-valid-setup label as `is_min`; and `expected_peak_net_bps` remains the auxiliary upside regression head.

The broader All4One DL cascade remains a three-part research system:

1. Multi-pair LSTM selector: consumes all ten-pair OHLCV+indicator history and predicts whether a tradable dip/minimum setup exists, which pair is best, and expected future peak.
2. High-MFE outcome head: estimates whether the selected pair has enough favorable excursion after entry.
3. Stop-risk outcome head: estimates whether the selected pair is likely to hit stop before success.

The strategy only accepts rows where the LSTM buy probability, outcome high-MFE probability, stop-risk probability, and predicted peak pass the gate. Backtests then simulate paper fills and exits using the research simulator.

## One4All Win-Precision Optimization

A compact One4All optimization sweep was run to maximize selected label win precision before doing a full paper-PnL integration. The training setup used the 5-year ten-pair universe, but only the latest 3 months of training and latest 0.5 months of validation for speed. The model used 72 bars of lookback, 2 LSTM layers, 3 FFN blocks, hidden size 64, FFN width 128, and a 20k balanced sequence cap.

The frontier gate combines:

- `is_min_probability`
- `market_confidence`
- predicted pair's `is_max_pairN_probability`

Best runs:

| Profile | Selected | Label win precision | Recall | Pair accuracy on selected true buys | Notes |
|---|---:|---:|---:|---:|---|
| Pure precision, max-heavy 5 epochs | 63 | 76.19% | 8.45% | 14.58% | Highest precision, too sparse and weak pair pick |
| Practical precision, max-heavy 3 epochs | 125 | 71.20% | 15.67% | 25.84% | Current best high-win One4All candidate |
| Coverage balance, max-heavy 4 epochs | 188 | 69.68% | 23.06% | 22.90% | More selected rows, slightly lower precision |

The max-head-heavy family was best. Increasing pair-max loss weight improved the max-head AUC to about 0.933-0.938. More epochs improved coverage but did not improve the best practical precision.

Decision: use the practical precision profile for the next paper backtest:

`pair_max_loss_weight=0.6`, `market_confidence_loss_weight=0.2`, `epochs=3`, `is_min>=0.85`, `market_confidence>=0.85`, `predicted_pair_max>=0.95`.

This is still only a label-frontier result. It must be connected to the paper simulator before it can be compared to ROI or win/loss trade results.

## One4All Staged Continuous Training Method

The requested continuous training lifecycle was implemented in `scripts/train_one4all_staged_continuous.py`.

Training schedule:

1. **Old-history pretrain:** train first on the full older history block ending two years before the latest candle. This is the broad representation stage and is allowed to train for more epochs because it is not tuned on the latest validation period.
2. **Recent one-year fine-tune:** continue training on the latest one year before the rolling validation starts. This adapts the model to the modern market regime without seeing validation blocks.
3. **Rolling 3-month refresh:** before every validation block, continue training on only the previous rolling 3 months.
4. **15-day validation:** after each refresh, freeze the model and backtest only the next unseen 15 days.
5. **Repeat:** move forward by 15 days, refresh on the latest previous 3 months, then validate the next 15 days.

First practical staged run:

- Output: `labs/results/one4all_staged_continuous_practical_v1_20260626/summary.json`
- Validation: latest 90 days, six 15-day folds.
- Pretrain: old-history block ending two years before the latest candle.
- Recent fine-tune: latest one year before fold 1.
- Rolling refresh: previous 90 days before each fold.
- Thresholds: `is_min>=0.85`, `market_confidence>=0.85`, predicted pair max `>=0.95`.
- Model cap: 20,000 balanced sequences per stage.

Result:

| Metric | Value |
|---|---:|
| Folds | 6 |
| Fills | 191 |
| Wins / losses | 94 / 97 |
| Trade win rate | 49.21% |
| Compounded trade-path return | -1762.66 bps |
| Sum fold return | -1838.61 bps |
| Sum hold bps | -1861.17 bps |
| Sum return vs hold | +22.57 bps |
| Positive return folds | 1 / 6 |
| Positive vs hold folds | 3 / 6 |
| Realized loss | 11254.87 bps |
| Stop exits | 18 |

Fold label precision was high, from 65.52% to 83.19%, and buy AUC stayed around 0.916-0.936. But trade win rate stayed weak because the selected pair/exit translation was poor and stop/timeout losses dominated.

A retrospective threshold grid on the staged predictions also failed to rescue the paper trade result. The best win-rate row was:

`is_min>=0.80`, `market_confidence>=0.90`, predicted pair max `>=0.98`: 26 fills, 14 / 12 wins/losses, 53.85% win rate, -230.52 bps.

Decision: the staged training lifecycle is correct and now implemented, but One4All v1 is not a promoted strategy. The next improvement should change the output target from label success to trade-realized outcome: expected trade PnL, stop probability before target, timeout weakness, and pair-correctness confidence.

Follow-up target-safe test:

The per-pair `is_max_pair*` labels were changed from `dip_candidate + enough future peak` to `dip_candidate + enough future peak + acceptable drawdown`. This made the labels closer to target-before-stop behavior.

| Version | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops |
|---|---:|---:|---:|---:|---:|---:|
| Practical max-label baseline | -1762.66 | 191 | 94 / 97 | 49.21% | 11254.87 | 18 |
| Target-safe max labels | -2269.23 | 187 | 94 / 93 | 50.27% | 11708.35 | 22 |

The target-safe labels slightly improved trade win rate but worsened ROI, realized loss, and stop count. This is rejected as an improvement. The next target must be direct simulator-realized trade outcome, not only a stricter binary label.

Recent-only training test:

The old-history pretrain was removed to test whether stale five-year representation learning was the cause of the losses. The model trained/fine-tuned from only the latest one year before validation, then refreshed on the previous rolling four months before each 15-day validation block.

| Version | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops |
|---|---:|---:|---:|---:|---:|---:|
| Old-history pretrain + rolling 3m | -1762.66 | 191 | 94 / 97 | 49.21% | 11254.87 | 18 |
| Recent 1y + rolling 4m | -3176.44 | 190 | 90 / 100 | 47.37% | 12336.96 | 23 |

Removing the old-history pretrain made the strategy worse. The failure is therefore unlikely to be caused mainly by stale 5y-to-2y pretraining. The larger issue remains target/output modeling and pair/exit translation.

## One4All Single-Training Control

A single-shot One4All control was run using the same current best max-head-heavy parameters, but without staged continuous updates:

- Train: latest 12 months.
- Validate: latest 3 months.
- Model: 72-bar lookback, 2 LSTM layers, 3 FFN blocks, hidden size 64, FFN width 128.
- Loss: `pair_max_loss_weight=0.60`, `market_confidence_loss_weight=0.20`, `buy_loss_multiplier=2.5`, `focal_gamma=1.5`.

Label result:

- Best label frontier: 687 selected rows, 79.33% label win precision.
- Buy AUC: 0.9145.
- Market-confidence AUC: 0.9146.
- Pair-max mean AUC: 0.9502.

Paper simulation:

| Gate | Return bps | Fills | Wins / losses | Win rate | Realized loss bps | Stops |
|---|---:|---:|---:|---:|---:|---:|
| `is_min>=0.80`, `market_conf>=0.40`, `pair_max>=0.98` | +1320.39 | 41 | 26 / 15 | 63.41% | 1589.15 | 3 |
| `is_min>=0.85`, `market_conf>=0.85`, `pair_max>=0.95` | +98.91 | 42 | 24 / 18 | 57.14% | 2396.64 | 5 |

This is the best One4All result so far, but it is validation-tuned and not yet a clean walk-forward result. It also shows that the staged continuous v1 underperformed the simpler one-shot setup; the issue may be update cadence, optimizer/checkpoint behavior, threshold transfer, or lack of causal calibration.

## One4All Transformer Architecture Test

A Transformer encoder variant was added to `scripts/train_all4one_multipair_lstm_best_min.py` behind `--architecture transformer`. It uses the same data, labels, losses, and output heads as the LSTM:

- Learned positional embeddings over the 72-bar lookback.
- Transformer encoder blocks with GELU feed-forward layers.
- Mean pooling plus last-token pooling.
- Same heads: `is_min`, `pair2buy`, `is_max_pair1` ... `is_max_pair10`, `market_confidence`, and `expected_peak_net_bps`.

Two Transformer variants were tested against the LSTM on the same latest 12m train / latest 3m validation split.

| Model | Label precision | Buy AUC | Pair-max AUC | Best paper return | Fills | Wins / losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM 2-layer | 79.33% | 0.9145 | 0.9502 | +1320.39 | 41 | 26 / 15 | 63.41% | 1589.15 | 3 |
| Transformer 3-layer | 70.68% | 0.9134 | 0.9535 | -337.57 | 13 | 8 / 5 | 61.54% | 733.38 | 2 |
| Transformer compact 2-layer | 71.93% | 0.9144 | 0.9560 | +193.25 | 123 | 67 / 56 | 54.47% | 7065.61 | 13 |

The Transformer improved pair-max AUC, especially in the compact 2-layer version, but it did not improve trade selection. The attention model appears to rank broad future max conditions well while losing the sharper local timing and candidate sparsity that made the LSTM's high-threshold gate profitable. The LSTM remains the better One4All architecture for this target and dataset.

## One4All 1D CNN Architecture Test

A causal dilated 1D CNN variant was added behind `--architecture cnn`. It uses the same One4All heads and losses as the LSTM and Transformer, but replaces recurrent/attention sequence modeling with local temporal convolutions:

- Four causal convolution layers.
- Kernel size 3.
- Dilation stack 1, 2, 4, 8.
- Mean pooling plus last-token pooling.

Result on the same latest 12m train / latest 3m validation split:

| Model | Best paper return | Fills | Wins / losses | Win rate | Realized loss | Stops | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| LSTM 2-layer | +1320.39 | 41 | 26 / 15 | 63.41% | 1589.15 | 3 | Best One4All return |
| 1D CNN | +550.28 | 8 | 6 / 2 | 75.00% | 198.35 | 0 | Sparse high-win pocket |
| 1D CNN broader pocket | +528.01 | 12 | 9 / 3 | 75.00% | 413.28 | 0 | Still sparse |

The CNN had weaker label metrics than the LSTM and Transformer: buy AUC 0.9046, market-confidence AUC 0.9025, pair-max mean AUC 0.9319, and selected true-buy pair accuracy 18.91%. However, it found a small validation pocket with very clean trade behavior and zero stops.

Decision: do not replace the LSTM with the CNN for max ROI. Keep the CNN as a possible conservative confirmation filter or ensemble veto, because it may detect local timing motifs that reduce stop exposure.

## Main Lessons

The long-history 5y LSTM learned stronger buy discrimination than the older short runs, but fixed thresholds from one validation window did not transfer cleanly to the next windows. The 6m best gate failed on 3m and 1m, so the positive 6m/3m/1m results are validation-tuned pockets, not a single robust policy.

The recent-12m signal-heavy recipe improved the latest-3m result. Lower learning rate, stronger positive/buy loss, focal loss, and balanced rare-positive sequence caps made the model more useful in the recent regime, although global AUC dropped versus the longer-history setup.

The weekly 2w retraining harness is the best realism test added so far. It showed that retraining fresh models every week on only the previous two weeks is not automatically enough. The base tree fixed gate was slightly negative, but the retrospective threshold frontier was strongly positive, which points to calibration as the missing piece.

The shared multi-output MLP improved latest-3m ROI when trained on a longer recent block, but failed badly when retrained on only two weeks per fold. It is too data-hungry for the current weekly 2w cadence.

Adding more data to the two-week tree heads did not help. Time-cycle, day-cycle, price-scale, volume-scale, candle-position, and symbol one-hot features made the clean weekly run worse and did not beat the simpler base tree retrospective frontier. The likely cause is short-window over-specialization.

## Current Decision

Do not switch the weekly 2w strategy to augmented tree heads or 2w-trained multi-output MLP heads. Keep the base tree heads as the safer weekly outcome family.

The next improvement should be:

1. Causal threshold calibration: tune thresholds on prior week(s), freeze them, then validate on the next unseen week.
2. Compare base tree heads, augmented tree heads, and multi-output MLP only under the same causal calibration protocol.
3. If augmented heads are retried, give them longer rolling training history than two weeks.
4. Preserve the recent-12m signal-heavy LSTM recipe as the current best recent-regime selector.

## Artifact Index

- Main 5y report: `docs/research/all4one-5y-volume-retrain-2026-06-26.md`
- Experience memory: `docs/experiences/strategy-research-results.md`
- Weekly 2w runner: `scripts/train_all4one_weekly_continuous_retrain.py`
- One4All single-model trainer: `scripts/train_all4one_multipair_lstm_best_min.py`
- Multi-output MLP runner: `scripts/train_all4one_multioutput_outcome_mlp.py`
- 5y validation matrix: `labs/results/all4one_5y_volume/validation_matrix_20260626.json`
- Recent-12m comparison: `labs/results/all4one_5y_volume/recent12m_signalheavy_comparison_20260626.json`
- Weekly base tree summary: `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/summary.json`
- Weekly base tree retrospective frontier: `labs/results/all4one_5y_volume/weekly_2w_continuous_retrain_signalheavy_v1_20260626/weekly_threshold_refit_frontier.csv`
- Weekly multi-output summary: `labs/results/all4one_5y_volume/weekly_2w_multioutput_outcome_signalheavy_v3_20260626/summary.json`
- Weekly augmented tree summary: `labs/results/all4one_5y_volume/weekly_2w_tree_augmented_strict_v2_20260626/summary.json`
- Weekly augmented tree retrospective frontier: `labs/results/all4one_5y_volume/weekly_2w_tree_augmented_strict_v2_20260626/weekly_augmented_threshold_refit_frontier.csv`
- One4All win-precision optimization summary: `labs/results/one4all_minmax_optimization_20260626/summary.json`
- One4All staged continuous runner: `scripts/train_one4all_staged_continuous.py`
- One4All staged continuous practical summary: `labs/results/one4all_staged_continuous_practical_v1_20260626/summary.json`
- One4All staged continuous retrospective frontier: `labs/results/one4all_staged_continuous_practical_v1_20260626/retrospective_threshold_frontier.csv`
- One4All staged target-safe summary: `labs/results/one4all_staged_continuous_targetsafe_v1_20260626/summary.json`
- One4All staged target-safe note: `labs/results/one4all_staged_continuous_targetsafe_v1_20260626/experiment_note.json`
- One4All recent-1y rolling-4m summary: `labs/results/one4all_recent1y_roll4m_practical_v1_20260626/summary.json`
- One4All recent-1y rolling-4m note: `labs/results/one4all_recent1y_roll4m_practical_v1_20260626/experiment_note.json`
- One4All single-train best-params summary: `labs/results/one4all_single_train_bestparams_v1_20260626/summary.json`
- One4All single-train paper summary: `labs/results/one4all_single_train_bestparams_v1_20260626/paper_sim_summary.json`
- One4All single-train note: `labs/results/one4all_single_train_bestparams_v1_20260626/experiment_note.json`
- One4All Transformer 3-layer summary: `labs/results/one4all_transformer_single_train_v1_20260627/summary.json`
- One4All Transformer 3-layer paper summary: `labs/results/one4all_transformer_single_train_v1_20260627/paper_sim_summary.json`
- One4All Transformer compact summary: `labs/results/one4all_transformer_single_train_compact_v1_20260627/summary.json`
- One4All Transformer compact paper summary: `labs/results/one4all_transformer_single_train_compact_v1_20260627/paper_sim_summary.json`
- One4All CNN summary: `labs/results/one4all_cnn_single_train_v1_20260627/summary.json`
- One4All CNN paper summary: `labs/results/one4all_cnn_single_train_v1_20260627/paper_sim_summary.json`
- One4All CNN note: `labs/results/one4all_cnn_single_train_v1_20260627/experiment_note.json`
