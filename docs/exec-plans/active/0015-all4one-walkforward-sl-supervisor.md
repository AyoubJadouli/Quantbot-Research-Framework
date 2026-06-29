# ExecPlan 0015 All4One Walk-Forward And SL Supervisor

Objective: continue optimization of the current `all4one` champion by testing multiple research-only approaches under purged walk-forward validation, including a top-layer SL supervisor that reduces losses and increases usable trade count without adding any Binance mainnet order path.

Status: active

Started: 2026-06-23

## Context

The current champion is `all4one` enriched indicators with the min-loss execution profile:

- Validation return: +5948.23 bps.
- Final paper cash: 159.48 USDT from 100 USDT.
- Fills: 82.
- Wins/losses: 61 / 21.
- Win rate: 74.39%.
- Return versus equal-weight hold: +5033.43 bps.
- Realized loss sum: 3883.15 bps.
- Worst trade: -280.00 bps.

This is still validation-tuned. The next work must prove whether the edge survives when parameters are frozen before evaluation.

## Meaning Of SL

In this plan, SL means a top-layer **stop-loss / signal-loss supervisor**:

- It does not create new primary trades.
- It receives candidate entries from `all4one`.
- It either allows the trade, rejects it, chooses a stop/timeout profile, or recommends early paper exit.
- It is trained and evaluated only inside the research/paper pipeline.

## Research Basis

- Meta-labeling supports a secondary model that filters primary-model false positives and can separate side selection from bet sizing/filtering.
- Triple-barrier style labels are appropriate for entry outcome labels because each candidate trade has a profit target, stop barrier, and time barrier.
- Dynamic momentum research supports using multi-window trend and regime features instead of one fixed momentum/dip window.
- Crypto-specific research supports crypto-native features such as time-series momentum, attention/liquidity proxies, and cross-asset market context.
- Backtest-overfitting research requires purged walk-forward splits, multiple-testing discipline, and reporting results against hold/no-trade baselines.

Source notes are collected in `docs/research/all4one-next-optimization-plan.md`.

## Approaches To Test

### A. Frozen Champion Benchmark

Run the current min-loss profile without tuning on each walk-forward fold.

Purpose:
- Establish the honest baseline.
- Measure whether the current champion is real or validation-period fit.

Required outputs:
- Fold summary CSV.
- Per-fold trades.
- Aggregate return, hold return, no-trade return, win/loss count, loss sum, worst trade, max drawdown, fills/day.

### B. SL Supervisor: Trade Acceptance Filter

Train a top-layer binary classifier on candidate trades.

Label:
- 1 when the candidate reaches the configured net target before stop/timeout.
- 0 when it hits stop, times out below target, or loses after fees.

Inputs:
- All4One primary probabilities.
- Predicted peak return and timing.
- Symbol probability margin versus second-best symbol.
- Entry-time indicators and cross-sectional ranks.
- Recent model error statistics computed only from prior training/calibration periods.

Decision:
- Accept candidate only when expected net value clears threshold and calibrated loss probability is below threshold.

Goal:
- Reduce false positives while keeping enough trades.

### C. SL Supervisor: Dynamic Stop And Timeout Model

Train classifiers/regressors to select among bounded stop/timeout profiles.

Candidate actions:
- Stop bps: 120, 160, 200, 240, 280.
- Timeout bars: 36, 48, 72, 96 at 5m.
- Trailing activation: off, after +80 bps, after +120 bps.

Label:
- Best action by realized net bps on training-only candidate simulations, with penalties for loss depth and long exposure.

Decision:
- For an accepted trade, select the stop/timeout profile with highest calibrated expected utility.

Goal:
- More trades with smaller average loss and no worse worst-trade profile than the champion.

### D. Profit Survival / Early Exit Layer

Train an in-position model evaluated at each 5m bar after entry.

Label:
- Continue only if the remaining future path is likely to reach at least the minimum net target before adverse loss or timeout.

Inputs:
- Since-entry return.
- Max favorable excursion and max adverse excursion so far.
- Remaining time budget.
- Updated symbol and market-context features.
- Original All4One probabilities and predicted peak timing.

Decision:
- Hold, take profit now, or fail-closed paper exit.

Goal:
- Cut losing holds earlier without killing winners too early.

### E. Regime Router

Add a lightweight market-state gate before the SL supervisor.

Regimes:
- Market breadth up/down.
- High/low cross-pair volatility.
- Strong/weak liquidity.
- Trend continuation versus mean-reversion state.

Decision:
- Use regime-specific thresholds or reject regimes with historically bad fold performance.

Goal:
- Avoid periods where dip-buying has poor expectancy.

### F. Calibrated Ensemble Meta Layer

Train multiple simple top-layer models and calibrate probabilities on calibration folds.

Candidates:
- Logistic regression for interpretability.
- Random forest or gradient boosting for nonlinear interactions.
- Isotonic or sigmoid probability calibration where sample size allows.

Decision:
- Use ensemble only if calibration improves expected utility and fold stability.

Goal:
- Better calibrated trade probability, not just higher AUC.

## Validation Design

Use purged walk-forward validation, building on `src/quantbot/research/validation.py`.

Required:
- Chronological folds across the available 2-year 5m dataset.
- Purge at least the max label/holding horizon from training around each test fold.
- Embargo after each test fold.
- All thresholds, model choices, and action profiles selected inside each fold from train/calibration only.
- Final test fold must be untouched until the plan is ready.

Default fold proposal:
- Train: 9 months.
- Calibration: 1 month from the end of the training window.
- Test: 1 month.
- Step: 1 month.
- Horizon/purge: at least 96 bars at 5m.
- Embargo: at least 24 bars at 5m.

## Optimization Score

Optimize a single paper-research utility, not classifier precision:

`score = return_bps - loss_sum_penalty - worst_loss_penalty - drawdown_penalty - hold_underperformance_penalty - low_trade_penalty - instability_penalty`

The selected model must report:
- Net return.
- Return versus equal-weight hold.
- Return versus no-trade.
- Fills and fills/day.
- Wins/losses and win rate.
- Average net bps per fill.
- Realized loss sum.
- Worst trade.
- Max drawdown.
- Fold positive rate.
- Parameter stability.

## Promotion Gates

A candidate can replace the current champion only if:

- It beats the frozen champion on aggregate walk-forward return.
- It has positive return in most folds.
- It does not underperform equal-weight hold by more than the frozen champion.
- It reduces realized loss sum or worst-trade depth versus the champion.
- It keeps enough trades to be meaningful, targeting at least 40 validation fills across folds unless a lower-trade profile has clearly superior risk-adjusted return.
- It uses no future-leaking features or labels.
- It preserves project safety: research-only, no mainnet order path, no broker-native requests from strategies.

## Implementation Steps

1. Add a walk-forward runner for frozen All4One profiles.
2. Add candidate-trade export with entry features, All4One outputs, realized target/stop/timeout outcomes, MFE, MAE, and fold ids.
3. Add top-layer SL acceptance model.
4. Add dynamic stop/timeout selector.
5. Add in-position survival/early-exit layer.
6. Add regime router and calibrated ensemble only after the baseline top layer is measurable.
7. Write every run into `labs/results/all4one_walkforward_sl_supervisor/**`.
8. Update `docs/experiences/strategy-research-results.md` after every run.

## Non-Goals

- No live trading.
- No Binance mainnet order endpoint.
- No futures, margin, shorting, lending, staking, or derivatives.
- No claim of guaranteed profit.
- No accepting a result because it is the best in one validation window.

## Acceptance Evidence To Record

- Commands run.
- Config hash and dataset hash.
- Fold-level summary.
- Full trial ledger.
- Selected model card.
- Calibration metrics.
- Hold/no-trade comparison.
- Plots of buy/sell dots for representative folds.
- Updated experience document.

## Evidence Log

### 2026-06-23 Frozen Champion 3-Fold Test

Command:

```bash
.venv/bin/python scripts/test_all4one_walkforward_sl_supervisor.py --folds 3 --skip-plots
```

Artifacts:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/summary.json`
- Fold summary: `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/fold_summary.csv`
- Trades: `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/all_trades.csv`

Aggregate result:

- Folds: 3.
- Positive return folds: 0.
- Positive versus hold folds: 0.
- Fills: 252.
- Wins/losses: 119 / 133.
- Win rate: 47.22%.
- Compounded return: -4258.84 bps.
- Final compounded paper cash: 57.41 USDT from 100 USDT.
- Equal-weight hold: +1192.77 bps.
- Return versus hold: -5451.61 bps.
- Realized loss sum: 25266.89 bps.
- Worst trade: -280.00 bps.

Fold results:

| Fold | Validation window | Return | Hold | Fills | Wins/Losses |
|---:|---|---:|---:|---:|---:|
| 1 | 2026-03-24 to 2026-04-23 | -1801.74 bps | +105.13 bps | 86 | 40 / 46 |
| 2 | 2026-04-23 to 2026-05-23 | -335.24 bps | +787.43 bps | 63 | 31 / 32 |
| 3 | 2026-05-23 to 2026-06-23 | -2754.19 bps | +267.81 bps | 103 | 48 / 55 |

Decision: the validation-tuned champion does not survive this first frozen walk-forward test. The next SL work should start as a strict loss/acceptance filter and candidate-export pipeline, not as a promoted strategy.

### 2026-06-24 SL Acceptance V1

Command:

```bash
.venv/bin/python scripts/train_all4one_sl_acceptance.py --model-kind logistic
.venv/bin/python scripts/train_all4one_sl_acceptance.py --model-kind hgb --out labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_hgb_v1
```

Artifacts:

- Logistic summary: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/summary.json`
- Candidate trades: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/candidate_trades.csv`
- Fold results: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/sl_acceptance_fold_results.csv`
- Accepted trades: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/accepted_trades.csv`
- HGB summary: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_hgb_v1/summary.json`

Logistic result over comparable folds 2 and 3:

- Baseline fills: 166.
- Filtered fills: 65.
- Baseline wins/losses: 79 / 87.
- Filtered wins/losses: 31 / 34.
- Baseline return sum: -3089.43 bps.
- Filtered return sum: -1937.98 bps.
- Improvement: +1151.45 bps.
- Baseline realized loss: 17457.25 bps.
- Filtered realized loss: 7992.89 bps.
- Improved folds: 1 / 2.
- Positive filtered folds: 0 / 2.

HGB result over comparable folds 2 and 3:

- Filtered return sum: -4049.50 bps.
- Improvement versus baseline: -960.07 bps.
- Improved folds: 0 / 2.

Decision: the logistic SL filter reduces damage and loss bps, but it still does not produce a positive strategy and is not promoted. The nonlinear HGB filter is worse. Next work should export broader non-executed candidates and allow backfilling after rejected entries, because filtering only already-executed frozen trades leaves too little opportunity.

### 2026-06-24 TCN Deep Sequence Acceptance

Architecture document:

- `docs/research/all4one-dl-architecture.md`

Commands:

```bash
.venv/bin/python scripts/train_all4one_tcn_acceptance.py --epochs 35 --lookback 24
.venv/bin/python scripts/train_all4one_tcn_acceptance.py --epochs 35 --lookback 12 --out labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12
.venv/bin/python scripts/train_all4one_tcn_acceptance.py --epochs 35 --lookback 48 --out labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback48
.venv/bin/python scripts/train_all4one_tcn_acceptance.py --epochs 60 --lookback 24 --hidden-channels 48 --out labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_h48_e60
```

Best first DL run:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/summary.json`
- Fold results: `labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/tcn_acceptance_fold_results.csv`
- Sequence candidates: `labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/sequence_candidate_trades.csv`
- Model artifacts: `labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/models`

Result over comparable folds 2 and 3:

- Baseline return sum: -3228.23 bps.
- TCN-filtered return sum: -1612.25 bps.
- Improvement: +1615.98 bps.
- Baseline fills: 165.
- Filtered fills: 83.
- Baseline losses: 87.
- Filtered losses: 46.
- Baseline realized loss: 17457.25 bps.
- Filtered realized loss: 8868.94 bps.
- Positive filtered folds: 0 / 2.

Decision: the TCN has better loss-reduction signal than the first logistic/HGB SL filters, especially with a 1h lookback, but it is still negative and not promotable.

### 2026-06-24 CNN+LSTM Turn-Focused Cross-Win Test

Commands:

```bash
.venv/bin/python scripts/test_all4one_walkforward_sl_supervisor.py --folds 3 --skip-plots --model-max-iter 80 --min-buy-after-trough-bars 0 --max-buy-after-trough-bars 1 --sell-before-peak-bars 1 --out labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus
.venv/bin/python scripts/train_all4one_cnn_lstm_acceptance.py --frozen-dir labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus --lookback 24 --epochs 45 --conv-channels 48 --lstm-hidden 32
```

Turn-focused baseline:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus/summary.json`
- Folds: 3.
- Positive return folds: 1.
- Fills: 176.
- Wins/losses: 89 / 87.
- Compounded return: -3198.34 bps.
- Return versus equal-weight hold: -4391.12 bps.

Initial hybrid all-symbol CNN+LSTM:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_v1/summary.json`
- Fold results: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_v1/cnn_lstm_fold_results.csv`
- Input: all symbols x sequence features, static All4One context, predicted-symbol identity, time-position channel.
- Architecture: dilated 1D CNN front end plus unidirectional LSTM and binary acceptance head.
- Baseline return sum over comparable folds: -2231.90 bps.
- Filtered return sum: -719.97 bps.
- Improvement: +1511.93 bps.
- Baseline losses: 56.
- Filtered losses: 26.
- Positive filtered folds: 0 / 2.

Lookback sweep:

- Sweep CSV: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_lookback_sweep.csv`
- Sweep JSON: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_lookback_sweep.json`
- Best summary: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/summary.json`
- Best lookback: 9 bars / 45 minutes.
- Input channels: 468.
- Baseline return sum over comparable folds: -2231.90 bps.
- Filtered return sum: +93.86 bps.
- Improvement: +2325.76 bps.
- Filtered fills: 64.
- Filtered wins/losses: 36 / 28.
- Filtered realized loss: 5559.35 bps.
- Positive filtered folds: 1 / 2.
- Improved folds: 2 / 2.

Decision: the larger all-symbol CNN+LSTM input and turn-focused labels can create a small positive result when the lookback is tuned to 45 minutes, but the result is still fragile and not promotable. Keep as the current best rescue/filtering candidate; next test must broaden candidate generation and allow backfilling after rejected entries.

### 2026-06-24 Fixed 45m Parameter Verification

Default trainer command after pinning 45m:

```bash
.venv/bin/python scripts/train_all4one_cnn_lstm_acceptance.py
```

Pinned defaults:

- Lookback: 9 bars / 45 minutes.
- Epochs: 45.
- Conv channels: 48.
- LSTM hidden: 32.
- Dropout: 0.20.
- Learning rate: 0.0012.
- Output: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/summary.json`

Parameter artifacts:

- Parameter sweep CSV: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_45m_parameter_sweep.csv`
- Parameter sweep JSON: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_45m_parameter_sweep.json`

Verification result:

- The no-argument trainer reproduced the fixed 45m result: +93.86 bps filtered return, +2325.76 bps improvement, 64 fills, 36 / 28 wins/losses, 1 / 2 positive folds.
- `min_fills` values 5, 20, 40, and 70 produced the same accepted set, so the threshold is not sensitive to that knob in this run.
- The 60-epoch variant had the best single-seed result at +476.76 bps, but alternate seeds returned -1887.88 bps and -503.93 bps. It remains exploratory, not the fixed default.
- Smaller/larger capacity, dropout 0.10/0.30, and learning rates 0.0006/0.0020 underperformed.

Decision: fix 45m as the default lookback and keep the medium 45-epoch parameters as the reproducible research default. Do not promote; the next necessary work remains broader timestamp-level candidate export with backfilling.

### 2026-06-24 Fixed 45m Notebooks And Visual Audit

Notebook artifacts:

- Full pipeline notebook: `labs/notebooks/all4one_cnn_lstm_45m_research_pipeline.ipynb`
- Visual audit notebook: `labs/notebooks/all4one_cnn_lstm_45m_visual_audit.ipynb`
- Generated fold-3 ten-pair plot: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/notebook_visuals/all10_pairs_fold3_trade_dots.png`

Notebook flow:

- Defines all parameters at the top.
- Builds the 45m cross-pair tensor dataset from frozen turn-focused folds.
- Shows chronological validation fold selection.
- Trains and tests the fixed all-symbol CNN+LSTM acceptance model.
- Plots all ten halal pairs over the same selected period.
- Marks buy entries in blue, winning sells in green, and losing sells in red.

Fold-3 visual audit trade counts:

- BNBUSDT: 1 trade, -148.44 bps.
- BTCUSDT: 1 trade, +54.84 bps.
- MEGAUSDT: 7 trades, +444.92 bps.
- TAOUSDT: 12 trades, -259.60 bps.
- WLDUSDT: 13 trades, -206.93 bps.
- ZECUSDT: 16 trades, -290.44 bps.

### 2026-06-24 Two-Stage Failure Blocker

Objective: address low trade count by using a permissive first-stage buy model and a second-stage model trained on likely failures to block bad buys.

Implemented scripts:

- `scripts/train_all4one_two_stage_failure_filter.py`
- `scripts/train_all4one_cnn_failure_filter.py`
- `scripts/plot_all4one_trade_dots.py`

Tested structures:

- Logistic stage 1 plus logistic failure detector.
- Logistic stage 1 plus HGB failure detector.
- HGB stage 1 plus logistic/HGB failure detector.
- Fixed 45m CNN+LSTM stage 1 plus logistic/HGB failure detector.

Best result:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/summary.json`
- Accepted trades: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/accepted_trades.csv`
- Threshold frontier: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_threshold_frontier.csv`
- Stage 1: fixed 45m all-symbol CNN+LSTM.
- Stage 2: HGB failure blocker.
- Thresholds: CNN probability >= 0.55, failure probability <= 0.01.
- Fills: 60.
- Wins/losses: 34 / 26.
- Win rate: 56.67%.
- Return: +195.14 bps.
- Fold 2: +906.05 bps, 13 fills, 9 / 4 wins/losses.
- Fold 3: -651.85 bps, 47 fills, 25 / 22 wins/losses.

Frequency frontier:

- At 60 fills: +195.14 bps.
- At 64 fills: +63.42 bps.
- At 65 fills: -218.36 bps.
- At 70 fills: -404.13 bps.

Graphs:

- Fold 2: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold2_trade_dots.png`
- Fold 3: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold3_trade_dots.png`

Decision: the failure blocker can improve precision and validation return, but the current candidate set does not support higher frequency without adding low-quality trades. The best cascade is validation-tuned and still has one losing fold, so it is not promotable.

### 2026-06-24 20x Frequency Probe

Added `scripts/test_all4one_frequent_timestamp_strategy.py` to scan every 5m timestamp across the top-10 halal pairs and optimize high-frequency paper entries with past-only engineered features.

Best 20x-feasible profile:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/summary.json`
- Trades: `labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/selected_trades.csv`
- Top trials: `labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/top_trials.csv`
- Fills: 563, or 23.46x the 24-fill practical high-win-rate profile.
- Wins/losses: 351 / 212.
- Win rate: 62.34%.
- Return: -5995.10 bps.
- Average net: -16.16 bps per trade.

Decision: frequency alone is rejected. The best 20x profile is still negative after fees and stops, and broader permissive grids collapsed almost completely. Future work should only increase trade count behind average-net-bps, drawdown, and fold-stability gates.

### 2026-06-24 High-Win-Rate Frontier

Objective: maximize win rate, including a check against the historical 84-86% win-rate reference.

Artifacts:

- CNN+failure high-win-rate frontier: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_frontier.csv`
- Simple-model high-win-rate benchmark: `labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_benchmark/high_winrate_frontier_by_model.csv`
- Nominal 86%+ profile: `labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_86/summary.json`
- Practical high-win-rate profile: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/summary.json`

Nominal 86%+ result:

- Model: logistic L2 simple classifier.
- Threshold: 0.9995163789798851.
- Fills: 2.
- Wins/losses: 2 / 0.
- Win rate: 100%.
- Return: +526.76 bps.
- Decision: too sparse to trust.

Best practical high-win-rate result:

- Model: fixed 45m CNN+LSTM score plus HGB failure probability thresholding.
- Thresholds: CNN probability >= 0.984352399999, failure probability <= 0.997028746671.
- Fills: 24.
- Wins/losses: 17 / 7.
- Win rate: 70.83%.
- Return: +1203.85 bps.
- Final paper cash: 112.04 USDT from 100 USDT.
- Average net: +49.44 bps.
- Realized loss: 1632.02 bps.
- Worst trade: -280.00 bps.

Graphs:

- Nominal 86%+ fold 3: `labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_86/plots/all10_pairs_fold3_trade_dots.png`
- Practical high-win-rate fold 2: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold2_trade_dots.png`
- Practical high-win-rate fold 3: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold3_trade_dots.png`

Decision: do not claim an 86%+ strategy. The only profile above 86% has two trades. The best meaningful high-win-rate profile found so far is 70.83% over 24 trades and remains validation-tuned.
