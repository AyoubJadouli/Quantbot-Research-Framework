# Deep Learning Strategy Test Plan

Status: draft research plan

Access date: 2026-06-25

## Purpose

Test deep-learning strategy families systematically instead of repeatedly tuning one fragile All4One variant. All work is Binance Spot research / paper simulation only. No strategy may create broker-native requests or bypass risk/compliance gates.

## Academic Direction

Exact minima are a weak primary target because turning points are sparse and noisy. The strongest local evidence so far also agrees: buy/no-buy can become precise only at tiny coverage, while pair selection and stop risk dominate realized PnL.

Academic model families to use:

- CNN + LSTM hybrids: local patterns plus temporal memory, supported by DeepLOB-style market models and financial CNN/Transformer hybrids.
- TFT / attention multi-horizon models: useful for multi-horizon targets and feature selection.
- PatchTST / Autoformer / FEDformer / TimesNet: modern time-series backbones for long lookbacks, decomposition, periodicity, and frequency components.
- N-BEATS / residual FFN stacks: strong deep fully connected baselines for forecasting.
- Bayesian/dropout uncertainty: useful for abstention and position filtering.
- Portfolio/cross-asset models: natural fit for 10-pair wide OHLCV+indicator inputs.

## Best Timeframes To Test First

The prior experiments suggest these are the most plausible prediction windows:

| Timeframe | Why Test |
|---:|---|
| 45m | Prior CNN+LSTM acceptance filters had the best rescue results around 45m. |
| 1h | First TCN acceptance filter worked best with a short 1h lookback. |
| 4h | Existing All4One dip logic and indicators are centered on the trailing 4h low. |
| 6h | Current sell/peak window and many All4One labels use 6h. |
| 12h | Useful for volatility, regime, and delayed recovery targets. |
| 24h | Candidate broader context for regime filters, not first-entry timing. |

Initial priority: train 45m, 1h, 4h, and 6h versions before spending cycles on 12h/24h.

## Target Priority

Do not start with exact minimum prediction. Test targets in this order:

1. `stop_hit_risk`: strongest classifier so far; last-3m AUC 0.811.
2. `high_mfe`: strongest positive excursion target; useful for precision.
3. `target_before_stop`: direct triple-barrier target.
4. `future_realized_vol_bps`: strongest regression target; useful for risk sizing / abstention.
5. `best_symbol`: pair selector, only after a high-precision buy gate.
6. `future_peak_net_bps`: rank/target sizing, not primary direction.

## Execution Protocol

For each strategy:

1. Train on chronological history only.
2. Validate on last 3 months and at least two smaller rolling folds when feasible.
3. Report target metrics and paper-trade metrics separately.
4. Require precision frontiers, not only AUC.
5. Compare against no-trade and equal-weight hold.
6. Mark validation-tuned results explicitly.

Minimum report fields:

- Target AUC/AP or regression correlation/MAE.
- Threshold precision, recall, coverage.
- Paper fills, wins/losses, win rate, return bps, return vs hold.
- Realized loss bps, stop-loss count, worst trade.
- Positive fold count.

## 30 DL Strategy Matrix

| ID | Strategy | Model | Inputs | Primary Target | Lookbacks | Entry Rule | Exit / Risk | Acceptance Criteria |
|---:|---|---|---|---|---|---|---|---|
| 1 | Multi-pair focal best-min | LSTM + residual FFN | 10-pair OHLCV+indicators | buy + best_symbol + peak | 45m, 1h, 4h, 6h | min or +1 after 4h low | All4One sell helper | Beat v3 precision and paper PnL |
| 2 | Multi-pair focal stop-blocked | LSTM + residual FFN | 10-pair OHLCV+indicators | high_mfe + stop_hit_risk | 45m, 1h, 4h | high_mfe high and stop low | fixed stop/target | Positive return with >=20 fills |
| 3 | Triple-barrier direct | LSTM + FFN | 10-pair OHLCV+indicators | target_before_stop | 45m, 1h, 4h | threshold on target_before_stop | target/stop/time barrier | Precision >65%, positive PnL |
| 4 | Stop-risk abstention | LSTM + FFN | 10-pair OHLCV+indicators | stop_hit_risk | 45m, 1h, 4h, 6h | existing All4One candidate | block high stop risk | Improve baseline losses >30% |
| 5 | High-MFE selector | LSTM + FFN | 10-pair OHLCV+indicators | high_mfe | 45m, 1h, 4h, 6h | high MFE threshold | target/timeout | Precision-first, >=50 fills |
| 6 | Volatility abstention | LSTM + FFN | OHLCV+indicators | realized volatility | 4h, 6h, 12h | trade only low/medium risk | dynamic stop | Lower drawdown vs baseline |
| 7 | Pair-ranker only | LSTM encoder + pair softmax | 10-pair wide sequence | best_symbol | 45m, 1h, 4h | separate high-precision buy gate | existing exits | Symbol accuracy >50% on selected buys |
| 8 | Pair-ranker top-k | LSTM encoder | 10-pair wide sequence | top-k best pair | 45m, 1h, 4h | choose top-k then risk score | best filtered pair | Top-3 accuracy >75% |
| 9 | CNN-LSTM best-min | 1D CNN + LSTM | 10-pair sequence | buy + symbol | 45m, 1h | min/+1 entry | fixed target/stop | Better than pure LSTM |
| 10 | DeepLOB-style OHLCV | CNN blocks + LSTM | OHLCV channel grid | next target_before_stop | 45m, 1h | candidate threshold | target/stop/time | Positive folds >=2/3 |
| 11 | Temporal CNN | TCN | 10-pair OHLCV+indicators | high_mfe, stop risk | 45m, 1h, 4h | precision gate | fixed exits | Beat robust FFN+LSTM loss reducer |
| 12 | Dilated causal CNN | WaveNet-style TCN | 10-pair sequence | stop_hit_risk | 1h, 4h, 6h | block high risk | no new entries | Realized loss reduction >50% |
| 13 | TFT multi-horizon | Temporal Fusion Transformer | OHLCV+indicators + pair id | MFE, stop, volatility | 4h, 6h, 12h | interpretable gate | dynamic target/stop | Better precision at same coverage |
| 14 | PatchTST masked pretrain | Patch transformer | 10-pair sequence | self-supervised then high_mfe | 4h, 6h, 12h | threshold | fixed exits | Improves AUC/AP over LSTM |
| 15 | PatchTST direct triple barrier | Patch transformer | 10-pair sequence | target_before_stop | 4h, 6h | threshold | triple barrier | Positive paper result |
| 16 | Autoformer trend decomposition | Autoformer | returns/indicators | future peak/trough | 6h, 12h, 24h | trend-compatible dips | dynamic timeout | Better peak/trough corr |
| 17 | FEDformer frequency model | FEDformer | returns/volatility | realized volatility + MFE | 6h, 12h, 24h | regime gate | risk sizing | Improves volatility corr |
| 18 | TimesNet periodicity | TimesNet | multi-pair sequence | high_mfe + stop | 4h, 6h, 12h | periodic dip recovery | fixed exits | Beat LSTM precision frontier |
| 19 | N-BEATS residual FFN | N-BEATS style | per-pair indicators | future MFE/trough | 1h, 4h, 6h | pair-specific gate | target/stop | Strong regressor baseline |
| 20 | N-HITS / multiresolution FFN | N-HITS style | per-pair + market context | peak/trough/vol | 4h, 6h, 12h | rank symbols | dynamic stop | Better than HGB regressors |
| 21 | Cross-pair attention ranker | Transformer encoder | 10 pair tokens x history | best pair | 45m, 1h, 4h | choose pair by attention rank | risk heads | Symbol accuracy >50% selected |
| 22 | Graph neural pair model | GAT / graph transformer | pair correlations + indicators | best pair, stop risk | 4h, 6h | graph-ranked pair | risk block | Improves cross-pair generalization |
| 23 | Siamese per-pair scorer | shared LSTM per pair + rank head | per-pair sequences | pair utility | 45m, 1h, 4h | choose max utility | target/stop | Pair rank NDCG improvement |
| 24 | Contrastive pair pretrain | SimCLR/TS2Vec-style encoder | 10-pair sequences | representation then high_mfe | 1h, 4h | finetuned gate | fixed exits | Better AP vs supervised only |
| 25 | Bayesian dropout LSTM | MC-dropout LSTM | 10-pair sequence | buy + uncertainty | 45m, 1h, 4h | abstain on high uncertainty | no trade when uncertain | Higher precision at fixed fills |
| 26 | Deep ensemble LSTM | ensemble of small LSTMs | 10-pair sequence | high_mfe/stop | 45m, 1h, 4h | consensus gate | fixed exits | Stability across seeds |
| 27 | Cost-aware utility network | LSTM + differentiable utility head | OHLCV+indicators | expected net bps after fees | 45m, 1h, 4h | utility > threshold | paper simulator target | Positive expectancy per trade |
| 28 | Loss-tail focal model | LSTM + FFN | OHLCV+indicators | avoid worst-loss tail | 45m, 1h, 4h | accept if low tail loss | stop risk block | Worst losses reduced >50% |
| 29 | Two-stage buy then pair | buy LSTM + pair ranker | 10-pair sequence | buy first, symbol second | 45m, 1h, 4h | buy gate then pair rank | fixed exits | Better than joint multitask |
| 30 | Three-head cascade | stop-risk -> high-MFE -> pair | separate DL heads | OHLCV+indicators | 45m, 1h, 4h, 6h | pass all three gates | target/stop/time | Best paper PnL among DL tests |

## Test Order

1. Strategy 30: cascade using the already strong stop-risk and high-MFE targets plus the multi-pair LSTM pair head.
2. Strategy 29: two-stage buy then pair, because current joint training trades off buy precision and symbol accuracy.
3. Strategy 2: stop-blocked high-MFE gate, because the target evidence is strongest.
4. Strategy 21: cross-pair attention ranker if LSTM pair selection plateaus.
5. Strategy 25/26: uncertainty/ensemble abstention if precision remains too sparse.

## Immediate Next Experiment

Build a cascade:

- Head 1: `stop_hit_risk` blocker; reject if probability >= 0.80.
- Head 2: `high_mfe` selector; accept if probability >= 0.80 or >= 0.85.
- Head 3: multi-pair LSTM symbol ranker; choose best pair only after passing heads 1 and 2.
- Threshold grid: strict, balanced, and frequency modes.
- Output: paper trades for last 3m plus fold summary.

This directly addresses the current failure: single joint LSTM can find better pairs, but only an ultra-strict buy threshold produced positive PnL and it was too sparse.

