# ExecPlan 0017 One4All Validation Optimization Campaign

Objective: run a bounded, reproducible, research-only campaign to compare the available All4One / One4All strategy families, optimization settings, and fine-tuning recipes, then identify the best validation candidate that survives causal threshold selection instead of retrospective validation tuning.

Status: active

Started: 2026-06-27

## Safety Boundary

- This is research and paper simulation only.
- No Binance mainnet order path, credential example, or broker-native order request may be added.
- Strategies may emit only research predictions or `SignalProposal`-style candidates.
- Unknown data quality, stale screening, unreconciled paper state, or missing artifacts fail closed.
- All results remain validation evidence, not a live-trading recommendation.

## Problem

The project has many positive validation pockets, but several failed once thresholds were frozen or evaluated in walk-forward form:

- The earlier All4One min-loss champion failed the first frozen walk-forward check.
- The weekly 2-week fixed gate was slightly negative, while its retrospective threshold grid was strongly positive.
- One4All single-train LSTM has the best current validation-tuned paper result, but staged continuous validation failed.
- Transformer and CNN variants found useful signals but did not beat the LSTM on return.

The next decision must therefore optimize under causal validation rules. The campaign should search broadly enough to cover current strategy families, but it must stop expanding the search when added complexity only creates more validation overfit.

## Campaign Shape

Use the checklist in `docs/research/one4all-validation-optimization-checklist-2026-06-27.md` as the operational tracker.

### Stage 0: Inventory And Baselines

Collect existing summaries and establish fixed comparison metrics:

- No-trade baseline.
- Equal-weight hold baseline.
- Frozen All4One champion.
- Weekly 2-week tree fixed gate.
- Weekly 2-week tree retrospective diagnostic.
- One4All staged continuous practical v1.
- One4All single-train best-params validation-tuned control.
- CNN and Transformer validation-tuned controls.

### Stage 1: Causal Threshold Calibration

Implement or run a protocol where thresholds are selected on prior data only, then frozen for the next unseen validation block.

Primary test:

- Weekly cascade with base tree heads.
- Tune thresholds on fold `N`.
- Apply thresholds to fold `N+1`.
- Repeat across available weekly folds.

Secondary tests only after primary is measurable:

- Tune on rolling two or four prior weeks.
- Compare base tree heads versus augmented tree heads under the same causal rule.
- Compare shared multi-output MLP only if training time remains practical and checkpoint size is controlled.

### Stage 2: One4All Strategy Matrix

Compare One4All model families under the same paper simulator and validation protocol:

- LSTM current best recipe.
- 1D CNN confirmation or veto role.
- Transformer compact control.
- Staged continuous lifecycle.
- Single-train 12-month / 3-month validation control.
- Recent-regime fine-tune variants.

### Stage 3: Optimization And Fine-Tuning Matrix

Only tune parameters using train/calibration slices:

- Thresholds: `is_min`, `market_confidence`, predicted pair max, high-MFE, stop-risk.
- Training windows: 2w, 4w, 12w, 12m where supported.
- Fine-tuning cadence: weekly, 15-day, monthly.
- Sequence lookback: 72 and 144 bars first; expand only if justified.
- Loss weights: buy/minimum, pair max, market confidence, focal gamma.
- Exit profiles: target, stop, timeout, max trades per day.

### Stage 4: Validation Selection

Select the best validation candidate using one utility:

`score = return_bps - loss_penalty - worst_trade_penalty - drawdown_penalty - hold_underperformance_penalty - low_trade_penalty - instability_penalty`

Required report fields:

- Net return bps.
- Return versus equal-weight hold.
- Fills and fills/day.
- Wins/losses and win rate.
- Average net bps per fill.
- Realized loss sum.
- Worst trade.
- Stop exits and timeout exits.
- Positive fold count.
- Boundary-aware max entry gap when coverage is part of the objective.
- Cost-stress result at higher fees/slippage when available.

## Promotion Gates

A validation candidate can become the research champion only if:

- Thresholds and model choices were frozen before each validation block.
- Aggregate return is positive after conservative costs.
- It beats no-trade and does not rely on equal-weight hold underperformance to look good.
- It has positive return in most folds or a clear reason for a sparse conservative mode.
- It reduces realized loss or worst-trade depth versus the relevant baseline.
- It has enough fills for the stated use case.
- It survives at least one cost-stress check.
- It records all artifacts, commands, parameters, and decisions in experience memory.

## Non-Goals

- No live trading.
- No margin, futures, shorting, lending, staking, or derivatives.
- No martingale, averaging down, blind grid, or gambling-like recovery logic.
- No claim of guaranteed profit or income.
- No strategy promotion from a single retrospective validation grid.

## Implementation Steps

1. Create the checklist file and mark baseline inventory started.
2. Add or reuse a causal threshold calibration runner for weekly predictions.
3. Run a smoke-sized calibration pass to verify outputs.
4. Run the full causal calibration pass for the base tree weekly cascade.
5. Compare against existing fixed-gate and retrospective diagnostics.
6. Extend the matrix only if the base causal protocol is positive or diagnostically informative.
7. Update `docs/experiences/strategy-research-results.md` and any new experience file after each run.

## Evidence Log

### 2026-06-27 Campaign Created

Planned artifacts:

- Checklist: `docs/research/one4all-validation-optimization-checklist-2026-06-27.md`
- Results root: `labs/results/one4all_validation_optimization_20260627/`
- Experience memory: `docs/experiences/strategy-research-results.md`

Initial read confirmed that the current blocker is causal calibration, not another retrospective validation sweep.

### 2026-06-27 Causal Threshold Evaluator And First Runs

Added:

- Runner: `scripts/evaluate_one4all_validation_campaign.py`
- Results root: `labs/results/one4all_validation_optimization_20260627/`

Runs:

```bash
.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_smoke --buy-thresholds 0.75 --mfe-thresholds 0.75 --stop-thresholds 0.90 --min-predicted-net-bps-values 100 --min-calibration-fills 1
```

Smoke result over folds 2-13:

- Return: +1690.73 bps compounded trade path.
- Fills: 59.
- Wins/losses: 35 / 24.
- Win rate: 59.32%.
- Realized loss: 2704.74 bps.
- Stops: 6.

```bash
.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1 --buy-thresholds 0.70,0.75,0.80 --mfe-thresholds 0.70,0.75,0.80 --stop-thresholds 0.70,0.80,0.90 --min-predicted-net-bps-values 80,100 --min-calibration-fills 2
```

Focused one-fold causal result over folds 2-13:

- Return: +1394.51 bps compounded trade path.
- Fills: 68.
- Wins/losses: 39 / 29.
- Win rate: 57.35%.
- Realized loss: 3158.60 bps.
- Stops: 6.
- Return versus equal-weight hold: +3308.19 bps.

```bash
.venv/bin/python scripts/evaluate_one4all_validation_campaign.py --out labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_2fold_v1 --calibration-folds 2 --buy-thresholds 0.70,0.75,0.80 --mfe-thresholds 0.70,0.75,0.80 --stop-thresholds 0.70,0.80,0.90 --min-predicted-net-bps-values 80,100 --min-calibration-fills 4
```

Focused two-fold causal result over folds 3-13:

- Return: +955.49 bps compounded trade path.
- Fills: 65.
- Wins/losses: 38 / 27.
- Win rate: 58.46%.
- Realized loss: 3120.21 bps.
- Stops: 6.
- Return versus equal-weight hold: +3298.58 bps.

Verification:

```bash
.venv/bin/python -m py_compile scripts/evaluate_one4all_validation_campaign.py
```

Interpretation: causal threshold selection is positive and beats the weak fixed weekly gate, but it has not yet beaten the simple strict retrospective-style gate replay over folds 2-13. The selector's score should penalize loss clusters and poor next-fold transfer more strongly before this can be treated as the validation optimum.

### 2026-06-27 Bad-Trade Blocker Tests

Bad-trade note:

- `docs/research/one4all-bad-trade-conditions-2026-06-27.md`

Variant results:

| Variant | Return bps | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|
| Focused causal baseline | +1394.51 | 68 | 39 / 29 | 57.35% | 3158.60 | 6 |
| High-volatility/deep-drawdown blocker | +1138.47 | 66 | 40 / 26 | 60.61% | 3098.68 | 6 |
| ADAUSDT excluded | +1711.18 | 58 | 36 / 22 | 62.07% | 2396.75 | 5 |
| ADAUSDT caution thresholds | +1626.68 | 61 | 37 / 24 | 60.66% | 2721.75 | 6 |
| ADAUSDT excluded plus blocker | +1692.14 | 58 | 36 / 22 | 62.07% | 2191.65 | 3 |
| ADAUSDT excluded, 30 bps fee stress | +1001.59 | 57 | 33 / 24 | 57.89% | 2625.53 | 5 |

Current best return condition: exclude ADAUSDT.

Current best risk-adjusted condition: exclude ADAUSDT and block `x_drawdown_rank <= 0.20` with `x_volatility_rank >= 0.80`.

Interpretation: ADAUSDT is a real bad-trade cluster in this validation slice, but the fix should not be a permanent symbol hardcode. The volatility/drawdown blocker is useful only after removing the cluster; alone it sacrifices too many winners. Harsher stop-loss scoring alone did not change the selected thresholds. Next work should learn a generic per-pair bad-setup signal and validate whether it can reject any symbol when the same pattern appears.

### 2026-06-27 Per-Pair Blacklist Output

Implemented:

- Added `is_blacklisted_pair1_to_pair10` to the One4All output schema.
- Added a per-pair blacklist head to the LSTM, Transformer, and CNN One4All models.
- Added ten generic blacklist label cases in `scripts/train_all4one_multipair_lstm_best_min.py`.
- Added `predicted_pair_blacklist_probability` and per-pair blacklist probability columns to validation predictions.
- Added `--blacklist-loss-weight` and staged walk-forward gate `--max-pair-blacklist-probability`.
- Updated `scripts/train_one4all_staged_continuous.py` so blacklisted pairs are blocked before paper simulation proposals.

Verification:

```bash
python -m py_compile scripts/train_all4one_multipair_lstm_best_min.py scripts/train_one4all_staged_continuous.py
```

Next evidence required: staged walk-forward comparison with the blacklist gate enabled and disabled, checking return, win rate, realized loss, stop count, `pair_blacklist_mean_auc`, and `blacklist_labels.total_by_case`.

### 2026-06-27 2-Year Blacklist LSTM Training Run

Command:

```bash
.venv/bin/python scripts/train_all4one_multipair_lstm_best_min.py --candle-dir data/klines/public_2y_top_halal_5m --out labs/results/one4all_minmax_lstm_blacklist_2y_20260627 --train-months 21 --validation-months 3 --calibration-months 0 --architecture lstm --epochs 8 --max-train-sequences 120000 --min-positive-fraction 0.35
```

Artifacts:

- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/summary.json`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/validation_predictions.csv`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/one4all_threshold_frontier.csv`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/models/one4all_minmax_lstm.pt`

### 2026-06-27 Causal History-Window Walk-Forward

Added:

- Runner: `scripts/run_one4all_history_window_walkforward.py`
- Results: `labs/results/one4all_history_window_walkforward_20260627/screen_v1`

Verification:

```bash
.venv/bin/python -m py_compile scripts/run_one4all_history_window_walkforward.py
```

Run:

```bash
.venv/bin/python scripts/run_one4all_history_window_walkforward.py --out labs/results/one4all_history_window_walkforward_20260627/screen_v1 --train-months 6,12,24,36,60 --validation-days 90 --step-days 30 --calibration-days 30 --epochs 4 --max-train-sequences 60000 --batch-size 256
```

Protocol:

- Train each model only before the calibration slice.
- Select trade thresholds only on the trailing 30-day calibration slice.
- Validate the frozen threshold choice on the next unseen 30-day fold.
- Repeat across three recent validation folds.
- All paper-trade returns and win rates include the configured 20 bps roundtrip fee through the simulator.

Aggregate results:

| Train window | Return bps sum | Vs hold bps sum | Fills | Win rate | Realized loss | Stops | Positive folds | Avg validation buy AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12m | -156.52 | +1609.94 | 32 | 56.25% | 1616.06 | 3 | 1 / 3 | 0.9270 |
| 36m | -347.88 | +1418.58 | 48 | 47.92% | 2270.77 | 4 | 2 / 3 | 0.9359 |
| 24m | -1313.71 | +452.75 | 47 | 46.81% | 2786.81 | 6 | 0 / 3 | 0.9336 |
| 6m | -1792.14 | -25.68 | 42 | 33.33% | 2735.62 | 6 | 0 / 3 | 0.9174 |
| 60m | -6043.67 | -4277.21 | 239 | 45.19% | 13911.35 | 31 | 0 / 3 | 0.1163 |

Interpretation:

- The fixed latest-3m winner, 6m, did not survive causal walk-forward.
- The current causal selector picks 12m as least-bad, not as a promotable strategy; aggregate return remains negative.
- 36m is a serious secondary candidate because it had two positive folds, but its latest fold failed hard at -551.48 bps and needs a regime/health gate.
- 60m should be automatically blacklisted in this setup: each fold had train positive rate 1.0 and inverted buy AUC around 0.11-0.13, producing heavy overtrading and 31 stops.

Next:

- Add model-health rejection before threshold selection: collapsed positive rate, inverted calibration buy AUC, high calibration realized loss, excessive stops, and calibration-to-validation transfer failure.
- Rerun the 12m and 36m windows with stronger loss penalties and a cost-stress check before calling either one optimal.

Validation metrics:

- `buy_auc=0.6279`
- `market_confidence_auc=0.6282`
- `pair_max_mean_auc=0.7117`
- `pair_blacklist_mean_auc=0.6934`
- Best One4All frontier row selected 26 rows with 57.69% label win precision and 86.67% selected true-buy symbol accuracy.

Decision: the blacklist head has measurable ranking signal, but the best frontier is too sparse. Do not promote this as a trading policy; next run must use staged trade simulation with and without the blacklist gate.

### 2026-06-27 Frozen Prediction Trade Sweep

Added:

- `scripts/evaluate_one4all_blacklist_predictions.py`

Best practical result so far:

- Artifact: `labs/results/one4all_blacklist_trade_sweep_2y_20260627/exit_t120_s220_exclude_eth_btc_xrp_v1`
- Model predictions: `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/validation_predictions.csv`
- Excluded symbols: `ETHUSDT,BTCUSDT,XRPUSDT`
- Entry gates: `is_min>=0.25`, `market_confidence>=0.70`, `predicted_pair_max>=0.80`, `predicted_pair_blacklist<=0.80`, `predicted_peak>=30`
- Exit shape: target cap 120 bps, stop 220 bps
- Result: +1364.25 bps, +449.45 bps versus equal-weight hold, 39 fills, 29 / 10 wins/losses, 74.36% win rate, 1371.11 bps realized loss, 4 stops, max entry gap 169.75h

Comparison notes:

- First LSTM without symbol exclusions: best +905.10 bps, -9.70 bps versus hold.
- Excluding WLD too: cleaner but lower return, +993.18 bps, +78.38 bps versus hold, 27 fills, 1 stop.
- Signal-heavy LSTM: better AUCs but rejected; no positive-return profile in the tested trade frontier.
- Sparse scan was interrupted because it was too slow and would only produce tiny diagnostic pockets; the current practical champion has enough fills to remain the working best.

Decision: current best practical One4All blacklist result is the first 2-year LSTM plus ETH/BTC/XRP exclusion and 120/220 exit. It is not yet promoted because the threshold and symbol league were selected on the same validation period; next evidence must be causal/staged.

### 2026-06-27 Fixed History-Window Comparison

Protocol:

- Dataset: `data/klines/public_5y_top_halal_volume_5m`
- Universe: `ADAUSDT`, `AVAXUSDT`, `BNBUSDT`, `BTCUSDT`, `DOGEUSDT`, `ETHUSDT`, `SHIBUSDT`, `SOLUSDT`, `TRXUSDT`, `XRPUSDT`
- Validation: fixed latest 3m window ending 2026-06-26
- Training windows: 6m, 12m, 24m, 36m, 60m/max available before validation
- Model settings: LSTM, 8 epochs, `max_train_sequences=120000`, `min_positive_fraction=0.35`
- Trade sweep: compact fixed grid, target cap 120 bps, stop 220 bps

Results:

| Train window | Return bps | Vs hold bps | Fills | Win rate | Realized loss | Stops | buy AUC | pair-max AUC | blacklist AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6m | +545.38 | +2691.96 | 21 | 66.67% | 733.82 | 2 | 0.9241 | 0.9546 | 0.9695 |
| 12m | +266.62 | +2413.20 | 31 | 51.61% | 665.18 | 1 | 0.9341 | 0.9658 | 0.9796 |
| 36m | +210.39 | +2356.97 | 24 | 62.50% | 821.13 | 1 | 0.9469 | 0.9771 | 0.9880 |
| 60m | -574.58 | +1572.00 | 58 | 51.72% | 3050.93 | 5 | 0.9500 | 0.9788 | 0.9893 |
| 24m | -655.34 | +1491.24 | 21 | 57.14% | 1767.75 | 7 | 0.9439 | 0.9746 | 0.9864 |

Decision: the latest 6m training window is the best trade-level result under this fixed validation protocol. Longer history improves label AUCs but degrades target/stop trade conversion, so AUC alone is not a sufficient selection criterion.
