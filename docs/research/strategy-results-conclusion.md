# Strategy Results And Conclusion

Access date: 2026-06-23.

This document consolidates the research and paper-trading strategy results produced so far. It is intentionally conclusion-oriented: the goal is to show what was tried, what failed, what improved, and which approach is currently the best candidate.

All numbers are paper/research results. They are not live trading evidence, not a profit guarantee, and not permission to add a Binance mainnet order path. The project remains research-only and capital-preserving.

Update on 2026-06-24: the All4One enriched min-loss profile failed the first frozen 3-fold walk-forward check, and the first SL acceptance filter reduced losses but remained negative. The validation champion is now best understood as a useful research signal, not a promotable strategy.

Deep-learning update on 2026-06-24: the first TCN sequence filter improved comparable folds by **+1615.98 bps** versus its frozen sequence baseline, but still returned **-1612.25 bps** with **0 / 2** positive filtered folds.

Hybrid input update on 2026-06-24: a larger all-symbol 1D-CNN + LSTM model with buy labels restricted to the 4h minimum or one bar after it, and sell labels one bar before the future peak, improved comparable focused folds by **+2325.76 bps** in the fixed 45m-lookback run and returned **+93.86 bps** with **1 / 2** positive filtered folds. A 60-epoch variant reached **+476.76 bps** in one seed, but seed checks were unstable, so the default remains 45m / 45 epochs / 48 conv channels / 32 LSTM hidden / 0.20 dropout / 0.0012 learning rate. This is the best CNN+LSTM filter result so far, but it is not promoted because the evidence is still only two comparable folds and the candidate generator still cannot backfill rejected opportunities.

Two-stage failure-blocker update on 2026-06-24: using the fixed 45m CNN+LSTM as a permissive first-stage score and an HGB second-stage failure detector improved the validation-tuned result to **+195.14 bps** with **60 fills** and **34 / 26** wins/losses. The result is more precise but not more frequent than the fixed CNN-only run. Forcing at least **65** fills dropped to **-218.36 bps**, and forcing **70** fills dropped to **-404.13 bps**, so the current candidate set does not support both higher frequency and higher precision.

High-win-rate update on 2026-06-24: direct win-rate maximization found a nominal **100%** win-rate profile, but it had only **2 fills** and is too sparse to trust. The best practical high-win-rate profile found so far is **70.83%** win rate with **24 fills**, **17 / 7** wins/losses, and **+1203.85 bps**. The current All4One candidate set does not support a meaningful **86%+** win-rate mode.

## Global Verdict

The best-performing approach so far is the **All4One enriched-indicator model with the min-loss execution profile**:

- Validation return: **+5948.23 bps**.
- Final paper cash: **159.48 USDT** from 100 USDT.
- Fills: **82**.
- Wins/losses: **61 / 21**.
- Win rate: **74.39%**.
- Average net per trade: **58.52 bps**.
- Return versus equal-weight hold: **+5033.43 bps**.
- Realized loss sum: **3883.15 bps**.
- Worst trade: **-280.00 bps**.

This is the best historical validation-period fit, but it is still validation-tuned. It should be treated as a research signal, not as a deployable strategy. A later frozen 3-fold walk-forward test returned **-4258.84 bps** compounded with **0 / 3** positive folds, so the validation result did not survive the first forward-style check.

The most robust pre-All4One result was the **cross-pair volume/perturbation optimizer over 1 year**:

- Return: **+679.19 bps**.
- Fills: **75**.
- Wins/losses: **63 / 12**.
- Win rate: **84.00%**.
- Positive fold rate: **100% across 4 folds**.
- Worst fold return: **+93.43 bps**.

That result is less profitable than All4One but has cleaner fold-level robustness. It remains a useful baseline.

## Standards Used

Strategies are judged by:

- Net return after the conservative roundtrip fee assumption.
- Performance versus no-trade and equal-weight hold where available.
- Win rate and loss count.
- Realized loss bps and worst loss depth where available.
- Number of fills, because a tiny number of trades can be misleading.
- Whether the result was found by validation-period tuning.
- Whether labels and features avoid future leakage.

The most important lesson so far: **classification precision alone is not enough**. Several models had good AUC or high buy-label precision but still lost money after symbol choice, exits, stops, fees, and timeouts.

## Pre-All4One Results

### Baseline Synthetic/Replay Backtests

| Strategy | Period/source | Return | Hold | Fills | Result |
|---|---:|---:|---:|---:|---|
| Rules baseline | Synthetic/offline | -1.36 bps | -218.81 bps | 10 | Near-flat, low evidence |
| ML baseline | Synthetic/offline | 0.00 bps | -218.81 bps | 0 | Abstained fully |
| SOL 2-day ML | Replay/paper | 0.00 bps | +676.91 bps | 0 | Abstained and missed hold |
| SOL 2-day exploratory | Replay/paper | +32.88 bps | +676.91 bps | 1 | Too few fills, underperformed hold |
| SOL 1-year public ML | Replay/paper | -1.71 bps | -4761.94 bps | 8 | Capital-preserving but no meaningful edge |

Conclusion: the early single-pair baselines were either flat, too sparse, or inferior to hold. They were useful infrastructure tests, not good strategies.

### Top-100 Public Optimizer

The top-100 public optimizer evaluated many candidate windows but selected a weak profile:

- Mean window return: **-2.02 bps**.
- Median window return: **-1.03 bps**.
- Max window return: **+24.84 bps**.
- Min window return: **-28.97 bps**.
- Win rate: **26.66%**.
- Total trades: **2397**.
- Robust score: **-165.76**.

Conclusion: broad symbol search did not solve the edge problem. More opportunities also meant more fee drag and more weak signals.

### Dynamic Trend Strategy

Best selected SOL dynamic-trend profile:

- Validation return: **-41.88 bps**.
- Buy-and-hold over same window: **-1834.02 bps**.
- Return versus hold: **+1792.14 bps**.
- Fills: **119**.
- Max drawdown: **87.51 bps**.

Conclusion: this protected capital relative to holding during a bad SOL period, but it still lost money. It is useful as a defensive/no-trade benchmark, not as the best profit strategy.

### Cross-Pair Hourly Target

Available replay result:

- Fills: **2**.
- Wins/losses: **2 / 0**.
- Return: **+20.00 bps**.
- Win rate: **100%**.

Top-10 100-day candle result:

- Fills: **31**.
- Wins/losses: **4 / 27**.
- Return: **-635.00 bps**.
- Win rate: **12.90%**.

Conclusion: the replay result was too sparse to trust, and the candle-based top-10 result failed.

### Cross-Pair Volume/Perturbation Rotation

Initial short validation:

- Fills: **30**.
- Wins/losses: **24 / 6**.
- Win rate: **80.00%**.
- Return: **+156.29 bps**.
- Average net per trade: **5.21 bps**.

Fixed-parameter 1-year result:

- Fills: **86**.
- Wins/losses: **65 / 21**.
- Win rate: **75.58%**.
- Return: **-176.28 bps**.
- Equal-weight hold: **+9457.22 bps**.
- Return versus hold: **-9633.50 bps**.

Optimized 1-year result:

- Fills: **75**.
- Wins/losses: **63 / 12**.
- Win rate: **84.00%**.
- Return: **+679.19 bps**.
- Positive fold rate: **100%**.
- Worst fold return: **+93.43 bps**.
- Max drawdown: **-420.00 bps**.

Conclusion: before All4One, this was the best research direction because it combined cross-pair selection with fold-level stability. Its return is modest, but it is less obviously overfit than the later validation-tuned All4One variants.

### 15m Dip-Peak Cross-Pair Model

The 15m strategy tried to buy near a 4h dip and sell within a 6h peak/8h timeout window:

- Validation AUC: **0.5602**.
- Peak-return MAE: **125.23 bps**.
- Fills: **19**.
- Wins/losses: **15 / 4**.
- Win rate: **78.95%**.
- Return: **+950.87 bps**.
- Equal-weight hold: **+1518.95 bps**.
- Return versus hold: **-568.08 bps**.

Conclusion: the trade quality looked promising, but it did not beat hold and had too few fills to be the best approach.

## All4One Results

All4One is the strongest and most developed strategy family so far. It uses one cross-pair 5m dataset over the top-10 mechanically pre-screened halal-candidate USDT pairs. It predicts whether any pair is worth buying, which pair is best, expected peak return, peak timing, and sell/continue behavior.

### Baseline All4One

- Feature count: **210** in the initial model family.
- Validation AUC: **0.9523**.
- Buy precision at selected threshold: **93.94%**.
- Fills: **27**.
- Wins/losses: **13 / 14**.
- Win rate: **48.15%**.
- Return: **-119.86 bps**.
- Equal-weight hold: **+914.80 bps**.
- Return versus hold: **-1034.66 bps**.

Conclusion: a good classifier did not translate into profitable trades. The first failure was execution quality, not just model AUC.

### Random And Local Execution Refinement

Random validation-period fine tune:

- Fills: **98**.
- Wins/losses: **55 / 43**.
- Win rate: **56.12%**.
- Return: **+2070.69 bps**.
- Return versus hold: **+1155.89 bps**.

Local refinement:

- Fills: **67**.
- Wins/losses: **45 / 22**.
- Win rate: **67.16%**.
- Return: **+3718.16 bps**.
- Return versus hold: **+2803.36 bps**.

Conclusion: All4One contained useful signal, but the profitable profile appeared only after validation-period execution tuning. This is promising but overfit-risky.

### Enriched Indicator Model

The feature set was expanded with past-only indicators: 6h/12h returns, downside volatility, ATR, wick structure, volume trend, RSI, MACD/EMA trend, Bollinger z, VWAP distance, ranks, and market context.

Untuned enriched model:

- Feature count: **440**.
- Validation AUC: **0.9535**.
- Buy precision: **84.21%**.
- Fills: **50**.
- Wins/losses: **33 / 17**.
- Win rate: **66.00%**.
- Return: **+1190.02 bps**.
- Return versus hold: **+275.22 bps**.

Previous execution settings applied unchanged:

- Fills: **148**.
- Wins/losses: **83 / 65**.
- Win rate: **56.08%**.
- Return: **+1504.80 bps**.
- Return versus hold: **+590.00 bps**.

Local validation refinement:

- Fills: **82**.
- Wins/losses: **59 / 23**.
- Win rate: **71.95%**.
- Return: **+5993.09 bps**.
- Return versus hold: **+5078.29 bps**.
- Average net per trade: **58.92 bps**.

Conclusion: the enriched features materially improved All4One. The local-refined enriched model became the highest-return validation result.

### Enriched Min-Loss Profile

The min-loss tuner penalized realized loss while preserving return:

- Fills: **82**.
- Wins/losses: **61 / 21**.
- Win rate: **74.39%**.
- Return: **+5948.23 bps**.
- Return versus hold: **+5033.43 bps**.
- Average net per trade: **58.52 bps**.
- Realized loss sum: **3883.15 bps**.
- Worst trade: **-280.00 bps**.

Selected settings:

- Max 4h dip distance: **30 bps**.
- Stop loss: **260 bps**.
- Minimum net exit: **80 bps**.
- Maximum target net: **260 bps**.
- Max trades per day: **4**.
- Minimum buy probability: **0.60**.
- Minimum symbol probability: **0.40**.
- Minimum predicted net peak: **240 bps**.
- Sell-continue threshold: **0.75**.

Conclusion: this is the best overall validation profile so far because it nearly matches the highest-return All4One profile while reducing losses and improving win rate.

### Buy-Precision Label Tuning

The buy-label precision tuner found high classifier precision but failed end-to-end:

- Best pure label-scan precision: **90.49%** with **2323** positive predictions.
- Full paper candidate 1: **198 fills**, **86 / 112** wins/losses, **-5334.84 bps**.
- Full paper candidate 2: **140 fills**, **68 / 72** wins/losses, **-2395.38 bps**.

Conclusion: maximizing buy-label precision made the full trading system worse. This confirmed that the objective must optimize trade PnL and losses, not classifier precision alone.

### Turn-Offset Labels

Turn-offset labels were added to avoid impossible labels at the exact minimum or maximum. The model can now buy some bars after the 4h trough and label the sell some bars before the future peak.

First offset winner:

- Buy **2 to 8 bars** after the 4h trough.
- Sell-label **2 bars** before peak.
- Fills: **14**.
- Wins/losses: **12 / 2**.
- Win rate: **85.71%**.
- Validation return: **+1536.16 bps**.
- Return versus hold: **+621.36 bps**.
- Total-period diagnostic: **+13141.37 bps**, but **-6475.19 bps versus hold**.

Loss-aware offset winner:

- Buy **1 to 10 bars** after the 4h trough.
- Sell-label **1 bar** before peak.
- Fills: **36**.
- Wins/losses: **29 / 7**.
- Win rate: **80.56%**.
- Validation return: **+1320.67 bps**.
- Return versus hold: **+405.87 bps**.
- Realized loss sum: **1634.98 bps**.
- Total-period diagnostic: **-465.72 bps**, **-20082.29 bps versus hold**.

Conclusion: turn-offset labels are more realistic and can improve validation loss balance, but they are not better than the enriched min-loss profile. The total-period diagnostics are weak.

## Ranked Conclusion

### 1. Best Historical Validation Profile

**All4One enriched min-loss** is the best historical validation-period fit, but it is no longer a promotable champion after the first frozen walk-forward test.

Why:

- Highest practical validation return after accounting for losses.
- Better win rate than the pure max-return All4One profile.
- Beats equal-weight hold in the validation window by a wide margin.
- Uses richer past-only features and an explicit loss-aware tuner.

Main weakness:

- It is validation-tuned and not yet proven by a fresh frozen walk-forward test.
- First frozen 3-fold walk-forward result failed: **-4258.84 bps** compounded, **0 / 3** positive folds, **119 / 133** wins/losses, and **-5451.61 bps** versus equal-weight hold.

### 1B. First SL Rescue Attempt

**SL acceptance logistic v1** filtered already-executed frozen benchmark trades using only prior-fold training.

Result over comparable folds 2 and 3:

- Baseline return sum: **-3089.43 bps**.
- Filtered return sum: **-1937.98 bps**.
- Improvement: **+1151.45 bps**.
- Baseline losses: **87**.
- Filtered losses: **34**.
- Baseline realized loss: **17457.25 bps**.
- Filtered realized loss: **7992.89 bps**.
- Positive filtered folds: **0 / 2**.

Conclusion: the first SL layer reduced damage but did not make the strategy profitable. It is not promoted.

### 2. Best Robust Baseline Before All4One

**Cross-pair volume/perturbation optimizer over 1 year** is the best pre-All4One baseline.

Why:

- Positive return across all 4 folds.
- High win rate.
- Lower conceptual complexity than All4One.

Main weakness:

- Return is much smaller than All4One.
- It still needs a fresh forward test and better cost/slippage modeling.

### 3. Useful But Not Current Best

**15m dip-peak cross-pair ML** is useful but not leading.

Why:

- Good trade win rate and positive return.
- Conceptually close to the dip/peak idea.

Main weakness:

- Underperformed hold and had only 19 fills.

### 4. Rejected Or Secondary

The following should not be treated as current best strategies:

- Single-pair SOL 2-day and 1-year ML profiles: too sparse or flat.
- Top-100 optimizer: weak robust score and low win rate.
- Dynamic trend: defensive versus hold in a bad period, but still negative absolute return.
- Buy-precision-only All4One: high label precision, bad end-to-end PnL.
- Turn-offset All4One variants: realistic labels, but weaker than enriched min-loss and poor total-period diagnostics.
- High-frequency timestamp All4One: met the 20x frequency target mechanically, but the best strict-lite profile still returned **-5995.10 bps** with **563 fills**, **351 / 212** wins/losses, **62.34%** win rate, and **-16.16 bps** average net per trade. Quick and focused permissive grids produced thousands of trades and near-total capital loss. This rejects forced frequency until a new candidate generator can prove positive expectancy after fees.

## Final Recommendation

The best validation-period approach made so far is:

**All4One enriched min-loss, but only as a research signal.**

Do not keep tuning the same validation window and call the result better. The next meaningful step is now:

- Export broader timestamp-level candidates, including candidates blocked by open-position timing.
- Re-run SL acceptance with backfilling after rejected entries.
- Compare against equal-weight hold, no-trade, and the cross-pair volume/perturbation optimizer.
- Report return, wins/losses, realized loss bps, max drawdown, and fold-by-fold stability.
- Do not optimize for more fills alone; any frequency target must include minimum average net bps and fold-level capital preservation gates.
- Keep the system paper-only unless a frozen strategy survives fresh validation with conservative costs.

Current status:

- **Research platform:** useful.
- **Best strategy candidate:** All4One enriched min-loss.
- **Live trading readiness:** no.
- **Confidence level:** promising historical validation, not proven.
