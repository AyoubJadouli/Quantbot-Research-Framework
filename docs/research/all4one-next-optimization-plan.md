# All4One Next Optimization Plan

Access date: 2026-06-23.

This document turns the current research state into a concrete optimization roadmap. It is paper/research-only and must not add a Binance mainnet order path.

## Current Champion

The current best approach is the All4One enriched-indicator model with the min-loss execution profile:

- Validation return: **+5948.23 bps**.
- Final paper cash: **159.48 USDT** from 100 USDT.
- Fills: **82**.
- Wins/losses: **61 / 21**.
- Win rate: **74.39%**.
- Average net per trade: **58.52 bps**.
- Return versus equal-weight hold: **+5033.43 bps**.
- Realized loss sum: **3883.15 bps**.
- Worst trade: **-280.00 bps**.

The weakness is clear: this profile was selected on the reported validation period. The next optimization must be walk-forward and fold-based.

## Academic Findings To Use

### Meta-Labeling And Secondary Filters

Meta-labeling is useful here because All4One already defines the trade side: spot long only at a cross-pair dip. The second layer should not predict a new direction; it should decide whether the candidate trade is worth taking, and optionally select sizing or execution rules.

Implementation decision:

- Keep All4One as the primary model.
- Add a top-layer SL supervisor that predicts false positives, likely stop hits, and expected net utility.
- Optimize end-to-end paper PnL and loss metrics, not buy-label precision alone.

### Triple-Barrier Outcomes

All candidate entries naturally have:

- Profit barrier: target net bps.
- Stop barrier: stop-loss bps.
- Time barrier: timeout/horizon.

Implementation decision:

- Export candidate-trade rows with triple-barrier outcomes for each stop/timeout profile.
- Train the top layer on whether profit target beats stop/timeout after fees.
- Include max favorable excursion and max adverse excursion labels for stop selection.

### Backtest Overfitting Controls

Research on overfitting and selection bias warns that repeatedly tuning historical backtests inflates apparent performance. The next phase must separate tuning from evaluation.

Implementation decision:

- Use purged walk-forward folds.
- Put every trial in a ledger.
- Penalize many failed trials when interpreting the selected result.
- Report no-trade and equal-weight hold baselines.
- Do not promote a profile chosen only because it wins the last 3-month validation window.

### Dynamic Momentum And Crypto-Specific Features

Crypto return research supports time-series momentum and crypto-specific market features. Dynamic momentum research supports combining multiple lookback speeds at turning points.

Implementation decision:

- Keep multi-window returns, volatility, ATR, RSI, MACD/EMA, VWAP distance, ranks, and market breadth.
- Add regime labels based on market breadth, volatility, liquidity, and trend/mean-reversion state.
- Let thresholds or top-layer models vary by regime only when fold evidence supports it.

### Probability Calibration

All4One and the top layer use thresholds, so raw probabilities must be treated carefully. Boosting and tree models can have distorted probabilities.

Implementation decision:

- Evaluate sigmoid and isotonic calibration on calibration folds.
- Report Brier score/log-loss/calibration by fold.
- Only use calibrated probabilities for acceptance thresholds when they improve paper utility and stability.

## Approaches To Test

### 1. Frozen Champion

Run the current min-loss profile through purged walk-forward folds with no tuning.

Purpose:

- Establish honest baseline.
- Detect how much of the result is validation-period fit.

### 2. Acceptance SL Supervisor

Train a binary top layer to accept/reject All4One candidate entries.

Target:

- 1 if the candidate reaches target before stop/timeout after fees.
- 0 otherwise.

Features:

- All4One buy probability.
- Best-symbol probability and symbol-probability margin.
- Predicted net peak and peak offset.
- Entry-time indicators.
- Symbol ranks and market context.
- Training-only rolling model diagnostics.

### 3. Dynamic Stop/Timeout Selector

Train a model to select the best bounded stop/timeout profile for each accepted trade.

Candidate actions:

- Stop bps: 120, 160, 200, 240, 280.
- Timeout bars: 36, 48, 72, 96.
- Trailing stop activation: off, +80 bps, +120 bps.

Selection target:

- Maximize net bps with penalties for realized loss, worst adverse excursion, and too-long exposure.

### 4. In-Position Profit Survival Layer

At each 5m bar after entry, estimate whether the trade should continue.

Actions:

- Hold.
- Take paper profit now.
- Exit fail-closed because target probability decayed.

Goal:

- Reduce loss duration and late stop-outs.

### 5. Regime Router

Partition folds by market state and test whether regime-specific thresholds improve stability.

Regime candidates:

- Market breadth up/down.
- Cross-pair volatility high/low.
- Liquidity high/low.
- Trend continuation versus dip mean-reversion.

### 6. Calibrated Ensemble Meta Layer

Compare simple top-layer models:

- Logistic regression.
- Random forest.
- Gradient boosting.
- Calibrated versions where the calibration fold is large enough.

Only keep the ensemble if it improves fold-level paper utility, not just AUC.

## Walk-Forward Protocol

Use chronological purged folds over the 2-year 5m dataset:

- Train: 9 months.
- Calibration: final 1 month of train window.
- Test: 1 month.
- Step: 1 month.
- Purge: at least max label/holding horizon.
- Embargo: at least 24 bars.

Each fold must choose thresholds and top-layer parameters using train/calibration only. Test results are frozen.

## Objective Function

Use a paper-trading utility:

`return_bps - realized_loss_penalty - worst_loss_penalty - drawdown_penalty - hold_underperformance_penalty - low_trade_penalty - fold_instability_penalty`

Report:

- Net return.
- Return versus equal-weight hold.
- Return versus no-trade.
- Fills and fills/day.
- Wins/losses.
- Win rate.
- Average net bps.
- Realized loss sum.
- Worst trade.
- Max drawdown.
- Positive fold rate.
- Parameter stability.

## Current Best Next Step

The first implementation should be the frozen champion walk-forward runner plus candidate-trade export. Without that, adding more top-layer models would only create more ways to overfit.

After that, implement the acceptance SL supervisor. Only then test dynamic stops, profit survival, regime routing, and calibrated ensembles.

## First Frozen Test Result

On 2026-06-23, a first frozen walk-forward benchmark was run using the min-loss champion execution settings and fixed thresholds:

- Command: `.venv/bin/python scripts/test_all4one_walkforward_sl_supervisor.py --folds 3 --skip-plots`
- Summary: `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/summary.json`
- Fold summary: `labs/results/all4one_walkforward_sl_supervisor/frozen_champion/fold_summary.csv`

Result:

- Folds: **3**.
- Positive return folds: **0**.
- Positive versus hold folds: **0**.
- Fills: **252**.
- Wins/losses: **119 / 133**.
- Win rate: **47.22%**.
- Compounded return: **-4258.84 bps**.
- Equal-weight hold: **+1192.77 bps**.
- Return versus hold: **-5451.61 bps**.
- Realized loss sum: **25266.89 bps**.
- Worst trade: **-280.00 bps**.

Interpretation: the previous champion appears validation-tuned and does not survive the first frozen walk-forward check. The SL supervisor should now be treated as a rescue/filtering experiment. It must prove that it can remove false positives and reduce loss bps before any strategy can be promoted.

## First SL Acceptance Result

On 2026-06-24, a first top-layer SL acceptance filter was trained on prior frozen benchmark folds and tested on later folds. Fold 1 is skipped because no prior training fold exists, so the comparable result covers folds 2 and 3.

Logistic SL filter:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/summary.json`
- Candidate trades: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/candidate_trades.csv`
- Fold results: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/sl_acceptance_fold_results.csv`
- Baseline return sum: **-3089.43 bps**.
- Filtered return sum: **-1937.98 bps**.
- Improvement: **+1151.45 bps**.
- Baseline fills: **166**.
- Filtered fills: **65**.
- Baseline losses: **87**.
- Filtered losses: **34**.
- Baseline realized loss: **17457.25 bps**.
- Filtered realized loss: **7992.89 bps**.
- Positive filtered folds: **0 / 2**.

Gradient-boosted SL filter:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_hgb_v1/summary.json`
- Filtered return sum: **-4049.50 bps**.
- Improvement versus baseline: **-960.07 bps**.
- Positive filtered folds: **0 / 2**.

Interpretation: the logistic filter has some loss-reduction signal, but it is still not profitable and cannot be promoted. The next iteration should export all eligible timestamp-level candidates, not just trades executed by the frozen benchmark, so rejected trades can be replaced by later opportunities in the same fold.

## Sources

- Liu and Tsyvinski, "Risks and Returns of Cryptocurrency", NBER Working Paper 24877, 2018: https://www.nber.org/papers/w24877
- Carr and Lopez de Prado, "Determining Optimal Trading Rules without Backtesting", arXiv:1408.1159, 2014: https://arxiv.org/abs/1408.1159
- Bailey and Lopez de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", Journal of Portfolio Management, 2014: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551
- Levy and Lopes, "Trend-Following Strategies via Dynamic Momentum Learning", arXiv:2106.08420, 2021: https://arxiv.org/abs/2106.08420
- Niculescu-Mizil and Caruana, "Obtaining Calibrated Probabilities from Boosting", arXiv:1207.1403, 2012: https://arxiv.org/abs/1207.1403
- Meta-labeling overview and references to Lopez de Prado, Joubert, and Meyer/Barziy/Joubert: https://en.wikipedia.org/wiki/Meta-Labeling
