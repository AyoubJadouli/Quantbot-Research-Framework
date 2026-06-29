# All4One Strategy Experiments Full Report

Date: 2026-06-25

Status: research and paper validation only. Nothing in this report is approval for live trading, Binance mainnet order submission, or automated broker execution.

## Executive Summary

This document consolidates the full All4One research thread into one standalone report. It explains the data pipeline, strategy mechanics, model inputs and outputs, training methods, the role of each model, and the outcome of every major experiment family.

The best latest-3-month full-window validation ROI found so far is the ZEC+TAO All4One DL cascade with dynamic stop tightening and a 4h symbol momentum filter:

- Return: `+3220.56 bps`
- Equal-weight hold comparison: `+2305.76 bps`
- Fills: `94`
- Wins / losses: `62 / 32`
- Win rate: `65.96%`
- Stop exits: `21`
- Realized loss: `5298.12 bps`
- Main artifact: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`

The best latest-3-month hard rolling-24h coverage result depends on the objective:

- Max-return hard-24h profile: `+1744.08 bps`, `162` fills, `62.35%` win rate.
- Max-win-rate hard-24h profile after avoid scoring: `+1249.78 bps`, `160` fills, `73.13%` win rate, max entry gap `24h`.

The strongest conclusion is not that one model "solved" the problem. The strongest conclusion is that exact-minimum prediction is weak, while risk/excursion targets are much more learnable. The most useful model roles are:

- Predict whether a dip candidate has enough future upside.
- Predict whether the candidate is likely to hit a stop.
- Rank the best pair among all pairs.
- Dynamically tighten or skip trades with high adverse-excursion risk.
- Add fallback trades only when coverage requirements force action.

All results are validation-tuned and must be treated as research evidence, not a promoted production strategy.

## Safety And Scope

The project is a Binance Spot research and paper-trading MVP. Strategies emit research signals and paper trades only. No strategy creates broker-native live orders. No result in this report creates or justifies a Binance mainnet order path.

All PnL numbers use paper simulation. Fees are modeled where the pipeline supports them, usually through a `20 bps` roundtrip fee assumption. Returns are reported in basis points on simulated cash unless otherwise stated.

## Data Universe

The main dataset is local 5-minute OHLCV candles for 10 halal-screened Binance Spot pairs.

The long-window dataset used for the latest experiments covers:

- Start: `2024-06-23`
- End: `2026-06-23`
- Approximate total history: 2 years
- Training period for latest-3-month tests: about 21 months before validation
- Validation period: latest 3 months, approximately `2026-03-23` to `2026-06-23`
- Interval: `5m`
- Candle directory: `data/klines/public_2y_top_halal_5m`

Because the latest 3 months are reserved for validation, there are about 21 clean pre-validation months, not a full 24 months, for training.

## Data Pipeline

The pipeline starts with compact candle files and builds per-symbol feature frames.

The raw input per symbol is:

- `timestamp`
- `open`
- `high`
- `low`
- `close`
- `volume`

The feature builder adds OHLCV-derived indicators. These include price returns over several horizons, rolling volatility, rolling lows/highs, distance from local minimum, trend/momentum features, volume behavior, and cross-symbol context where needed.

The general flow is:

1. Load compact 5m candles from the local candle directory.
2. Sort by symbol and timestamp.
3. Add per-symbol indicators and forward-looking labels for research only.
4. Build long-format rows for single-symbol models.
5. Build wide multi-pair tensors for sequence models that need all 10 pairs at once.
6. Split chronologically into training and validation.
7. Train models only on pre-validation rows.
8. Export validation predictions.
9. Merge model outputs into paper strategy candidate rows.
10. Run paper simulation with target, timeout, stop-loss, and optional dynamic stop.

The most important rule is chronological separation. Validation rows are the latest 3 months and are not used to fit models.

## Core Trading Idea

The original idea was:

1. Watch multiple pairs at once.
2. Detect a local dip/minimum.
3. Choose the best pair among all pairs.
4. Buy at or just after the minimum.
5. Sell into a future rebound.
6. Avoid candidates likely to hit a stop before the rebound.

This evolved into the All4One cascade:

- All pairs are scored together.
- The strategy chooses one best predicted pair at a timestamp.
- Entry requires several model heads to agree.
- Exit is simulated through target hit, stop hit, or timeout close.
- Dynamic-stop and anti-loss models can tighten or skip risky trades.
- A fallback layer can add lower-target trades when the user requires at least one trade per rolling 24h.

## Common Paper Execution Logic

For a selected candidate:

1. Entry price is the close at the candidate timestamp.
2. Target price is entry price plus predicted or configured net target plus fees.
3. Stop price is entry price minus configured or dynamic stop bps.
4. Future bars are scanned until the horizon ends.
5. If low touches stop first, exit as `stop_loss`.
6. If high touches target first, exit as `target_hit`.
7. If neither triggers, exit at the close at timeout.

The typical primary cascade uses:

- Primary horizon: `6h`
- Primary target floor: `100 bps`
- Primary target cap: `260 bps`
- Primary stop ceiling: `260 bps`
- Roundtrip fee assumption: `20 bps`

The hard-24h fallback profiles use shorter horizons and smaller targets because forced daily coverage cannot wait only for high-conviction setups.

## Model Families And Roles

### 1. Baseline All4One Enriched Model

Purpose: produce a cross-pair buy signal and a candidate pair using enriched indicators.

Inputs:

- Per-symbol OHLCV indicators.
- Cross-pair candidate context.
- Dip/minimum-related features.

Outputs:

- Buy probability.
- Symbol/pair selection score.
- Predicted future peak / target proxy.

Training method:

- Classical ML models over engineered features.
- Chronological train/validation split.
- Threshold grids over buy probability, symbol probability, predicted bps, stop, and exit settings.

Best early validation result:

- All4One enriched min-loss:
  - Return: `+5948.23 bps`
  - Hold comparison: `+5033.43 bps`
  - Fills: `82`
  - Wins / losses: `61 / 21`

Tiny local refine:

- Best return candidate: `+6294.39 bps`
- Fills: `82`
- Wins / losses: `60 / 22`
- Status: in-sample validation refine, not promoted.

Important failure:

- Frozen 3-fold walk-forward test failed:
  - Return: `-4258.84 bps`
  - Win rate: `47.22%`
  - Fills: `252`
  - Status: old champion no longer credible as promoted strategy.

Lesson:

The old validation champion was overfit to the validation period. The idea still had signal, but needed frozen walk-forward checks, better risk labels, and loss control.

### 2. Buy-Precision-Only All4One

Purpose: test whether simply optimizing buy-label precision is enough.

Inputs:

- Same broad OHLCV+indicator feature set.

Outputs:

- Buy probability.

Result:

- Best full candidate: `-5334.84 bps`
- Fills: `198`
- Wins / losses: `86 / 112`
- Status: rejected.

Lesson:

Buy-label precision alone does not translate to PnL. Entry quality, selected pair, exit shape, stop risk, and fee drag matter together.

### 3. Turn-Offset Win/Loss Labels

Purpose: make labels more realistic by avoiding perfect-minimum assumptions.

Inputs:

- OHLCV+indicators.
- Candidate rows offset around local turns.

Outputs:

- Win/loss target after more realistic entry timing.

Result:

- Return: `+1320.67 bps`
- Hold comparison: `+405.87 bps`
- Fills: `36`
- Wins / losses: `29 / 7`
- Status: useful but sparse and weak total-period diagnostic.

Lesson:

More realistic labels improved behavior, but not enough to solve coverage or robustness.

### 4. SL Acceptance And Failure Filters

Purpose: rescue the failing frozen champion by accepting, rejecting, or blocking candidate trades.

Inputs:

- Candidate trade features.
- Model probabilities from the base strategy.
- Outcome information from historical candidate trades.

Outputs:

- Accept/reject probability.
- Failure probability.

Models tested:

- Logistic regression acceptance filter.
- Histogram gradient boosting acceptance filter.
- TCN sequence acceptance filter.
- CNN+LSTM acceptance filter.
- CNN+LSTM plus HGB failure blocker.

Results:

- Logistic SL acceptance:
  - Improved comparable folds by `+1151.45 bps`
  - Return still `-1937.98 bps`
  - Status: reduced damage, rejected.
- HGB SL acceptance:
  - Return `-4049.50 bps`
  - Status: rejected.
- TCN lookback 12:
  - Return `-1612.25 bps`
  - Improved baseline by `+1615.98 bps`
  - Status: rejected, still negative.
- CNN+LSTM turn-focus:
  - Return `+93.86 bps` over comparable folds
  - Fills: `64`
  - Wins / losses: `36 / 28`
  - Status: promising but fragile.
- CNN+LSTM plus failure blocker:
  - Return `+195.14 bps`
  - Fills: `60`
  - Wins / losses: `34 / 26`
  - Status: best rescue filter, still validation-tuned.

Lesson:

Filters can reduce damage, but a reject-only layer needs a backfill mechanism. Otherwise it avoids bad trades but also leaves missed opportunity and sparse execution.

### 5. Robust FFN+LSTM Models

Purpose: improve loss handling with larger sequence models and deeper feed-forward layers.

Architecture:

- Multi-pair or all-symbol sequence input.
- LSTM layers.
- Deep residual FFN layers.
- Weighted losses to emphasize losing examples and stop-loss examples.

Inputs:

- Sequence windows of OHLCV+indicator rows.
- Candidate/trade labels.

Outputs:

- Acceptance probability.
- Failure/loss probabilities.

Results:

- Robust FFN+LSTM:
  - Return: `-934.42 bps`
  - Improved baseline by `+1297.48 bps`
  - Fills: `78`
  - Wins / losses: `43 / 35`
- Stop-heavy weighted Robust FFN+LSTM:
  - Return: `-766.40 bps`
  - Improved baseline by `+1465.49 bps`
  - Fills: `53`
  - Wins / losses: `26 / 27`

Lesson:

Weighting the minimum/loss classes helped reduce realized losses, but still did not produce a promotable walk-forward strategy.

### 6. Academic-Informed Outcome Target Scan

Purpose: find targets that are more predictable than exact local minima.

Targets tested:

- `stop_hit_risk`
- `high_mfe`
- `target_before_stop`
- `future_realized_vol_bps`
- `positive_close_return`
- Future return / close direction variants.

Inputs:

- OHLCV+indicator rows.

Outputs:

- Classification probabilities for risk/excursion targets.
- Regression outputs for future volatility/trough/peak.

Results:

- Recent target scan:
  - `stop_hit_risk` ROC AUC: `0.7965`
  - `stop_hit_risk` average precision: `0.5720`
  - `future_realized_vol_bps` correlation: `0.8531`
- Latest-3-month scan:
  - `stop_hit_risk` ROC AUC: `0.8111`
  - `high_mfe` ROC AUC: `0.7507`
  - `future_realized_vol_bps` correlation: `0.7773`
  - `positive_close_return` ROC AUC: `0.5251`

Lesson:

Exact minimum and close-return direction are weak targets. Stop risk, high future excursion, and future realized volatility are more predictable and should be primary model heads.

### 7. Precision Frontier

Purpose: focus on precision rather than broad recall.

Findings:

- `high_mfe_probability >= 0.90`:
  - Precision: `85.99%`
  - Coverage: `1.42%`
- `high_mfe_probability >= 0.80`:
  - Precision: `82.57%`
  - Coverage: `5.70%`
- `stop_hit_risk_probability >= 0.90`:
  - Stop-risk precision: `78.98%`
  - Coverage: `1.34%`

Combined low-risk gate:

- `high_mfe_probability >= 0.60`
- `stop_hit_risk_probability <= 0.40`
- Accepted rows: `37`
- High-MFE precision: `62.16%`
- Target-before-stop precision: `59.46%`
- Stop-hit rate: `2.70%`

Lesson:

Precision exists, but it is sparse. A practical strategy needs a cascade: high-quality primary trades plus fallback logic for coverage.

### 8. Best-Pair Minimum / One-Bar-After-Minimum Strategy

Purpose: directly test the user idea that the best pair at the minimum or one bar after the minimum should win at least `0.4%` in the next window.

Inputs:

- 10-pair OHLCV+indicator context.
- Candidate minimum and one-bar-after-minimum rows.

Outputs:

- Buy probability.
- Best-symbol prediction.
- Predicted peak net bps.

Results:

- Medium thresholds:
  - Return: `-2718.83 bps`
  - Fills: `189`
  - Wins / losses: `91 / 98`
- Strict thresholds:
  - Return: `-1159.64 bps`
  - Fills: `86`
  - Wins / losses: `45 / 41`

Diagnosis:

- Buy-label precision was acceptable.
- Symbol accuracy was too weak in the classical model, around `0.101`.

Lesson:

The concept needs a stronger all-pair sequence model for pair selection.

### 9. Multi-Pair LSTM Best-Min Model

Purpose: use all 10 pairs over a long past period to choose the best pair around a local minimum.

Architecture:

- Input: wide tensor of all 10 pairs.
- Sequence length: long past lookback, for example 72 bars / 6h in early runs.
- Model: multi-layer LSTM followed by deep residual FFN.
- Heads:
  - Buy head.
  - Best-symbol head.
  - Future peak regression/head.

Inputs:

- For each timestamp, all 10 pairs' OHLCV+indicator features.
- Past sequence context.

Outputs:

- `buy_probability`
- `symbol_probability` / best-symbol logits
- `predicted_peak_net_bps`

Results:

- Smoke model:
  - Buy AUC: `0.5909`
  - Buy precision at `0.75`: `0.3468`
  - Symbol accuracy on true buys: `0.2893`
  - Symbol accuracy on selected true buys: `0.4728`
- Bigger LSTM:
  - Symbol accuracy on true buys: `0.3192`
  - Selected true-buy symbol accuracy: `0.4605`
  - Buy AUC fell to `0.5555`

Focal/weighted variants:

- Focal v1:
  - Buy precision `0.8443` at threshold `0.85`
  - Selected rows: `122`
- Focal precision v3:
  - Buy precision `0.7489` at threshold `0.80`
  - Selected rows: `474`

Paper overlay:

- Threshold `0.75`: `-3066.13 bps`
- Threshold `0.80`: `-2198.19 bps`
- Threshold `0.85`: `+311.23 bps`, but only `2` fills.

Lesson:

The sequence model improved pair selection, but high precision only appeared at tiny coverage. It is useful as one head in a cascade, not as a standalone strategy.

### 10. Three-Head All4One DL Cascade

Purpose: combine the strongest learnable targets:

- Multi-pair LSTM buy/pair ranker.
- `high_mfe` outcome model.
- `stop_hit_risk` outcome model.

Candidate entry rule:

- Buy probability must be high.
- High-MFE probability must be high.
- Stop-risk probability must be below a threshold.
- The selected symbol must be allowed by symbol/regime filters.

Initial sparse pocket:

- Gate: `buy >= 0.80`, `high_mfe >= 0.70`, `stop_hit_risk <= 0.70`
- Fills: `14`
- Wins / losses: `12 / 2`
- Win rate: `85.71%`
- Return: `+1319.77 bps`
- Stop exits: `0`
- Status: promising but sparse.

Latest long-window cascade:

- Gate: `buy >= 0.75`, `high_mfe >= 0.65`, `stop_hit_risk <= 0.70`
- Return: `+1698.84 bps`
- Hold comparison: `+784.04 bps`
- Fills: `120`
- Wins / losses: `75 / 45`
- Win rate: `62.50%`
- Realized loss: `8563.07 bps`
- Stop exits: `25`

Lesson:

The cascade is the first latest-3-month version that made broader positive validation PnL, but losses were still high.

### 11. Dynamic Stop LSTM

Purpose: specialize in defining a dynamic stop loss from loss situations.

Training candidates:

- Permissive dip and loss candidates.
- Many rows that include adverse-excursion behavior.

Architecture:

- Sequence model using OHLCV+indicator history.
- LSTM with heads for several stop levels and trough severity.

Inputs:

- Historical sequence of all or selected pair features.
- OHLCV+indicators.
- Candidate timestamp and symbol context.

Outputs:

- Probability of hitting adverse thresholds:
  - `stop_140_probability`
  - `stop_180_probability`
  - `stop_220_probability`
  - `stop_260_probability`
- Predicted future trough bps.
- Recommended dynamic stop loss bps.

Validation metrics:

- `stop_140_auc`: `0.7225`
- `stop_180_auc`: `0.7421`
- `stop_220_auc`: `0.7665`
- `stop_260_auc`: `0.7879`
- Trough correlation: `0.4175`

Use in strategy:

- Tighten mode: reduce stop ceiling when model recommends smaller stop.
- Skip mode: skip candidates with high stop-risk probability.

Results:

- Dynamic stop tighten:
  - Return: `+2371.25 bps`
  - Fills: `133`
  - Wins / losses: `79 / 54`
  - Stop exits: `41`
- Dynamic stop skip:
  - Return: `+1786.49 bps`
  - Fills: `55`
  - Wins / losses: `37 / 18`
  - Win rate: `67.27%`
  - Realized loss: `3359.57 bps`

Lesson:

Tighten mode improved return. Skip mode improved capital preservation and win rate but became sparser.

### 12. Symbol Specialization And Regime Filters

Purpose: reduce losses caused by weak symbols and bad regimes.

Symbol diagnostics:

- ZECUSDT carried most gains.
- TAOUSDT became useful after refinement.
- WLDUSDT and SOLUSDT often hurt the broad all-pair result.

ZEC only:

- Return: `+2635.89 bps`
- Fills: `91`
- Wins / losses: `59 / 32`
- Win rate: `64.84%`

ZEC+TAO refined:

- Return: `+3052.33 bps`
- Fills: `139`
- Wins / losses: `85 / 54`
- Win rate: `61.15%`

Best full-window validation pocket:

- Symbols: `ZECUSDT`, `TAOUSDT`
- Gate:
  - `buy_probability >= 0.75`
  - `high_mfe_probability >= 0.62`
  - `stop_hit_risk_probability <= 0.70`
  - `ret_4h_bps >= -150`
- Dynamic stop mode: tighten
- Return: `+3220.56 bps`
- Hold comparison: `+2305.76 bps`
- Fills: `94`
- Wins / losses: `62 / 32`
- Win rate: `65.96%`

Calendar diagnostic:

- Restricting entries after `2026-04-01` returned `+3692.31 bps`.
- This is not a fair champion because it is calendar/regime-tuned.

Lesson:

The cascade has strong symbol and regime dependence. ZEC+TAO with 4h momentum was the best fair full-window validation version, but it needs frozen walk-forward validation and symbol-holdout tests.

### 13. Anti-Loss LSTM

Purpose: create a richer model for loss situations after losses remained high.

Architecture:

- LSTM sequence model.
- Multiple heads for adverse outcome and future excursion.

Inputs:

- OHLCV+indicator sequences.
- All-pair or ZEC+TAO candidate contexts.

Outputs:

- `stop_140`
- `stop_180`
- `stop_220`
- `stop_260`
- `bad_timeout`
- `severe_loss`
- Future trough regression.
- Future peak regression.
- Exported `anti_loss_probability = max(stop_260, bad_timeout, severe_loss)`.

Results:

- ZEC+TAO-only training was too narrow:
  - Stop-260 AUC: `0.5818`
  - Anti-loss AUC: `0.5746`
- All-pair capped training was much better:
  - Stop-260 AUC: `0.8036`
  - Stop-220 AUC: `0.7828`
  - Trough correlation: `0.4215`
  - Peak correlation: `0.4016`

Strategy results:

- Anti-loss tighten:
  - Return: `+2358.75 bps`
  - Fills: `95`
  - Realized loss: `5646.80 bps`
- Anti-loss skip high quantile:
  - Return: `+1832.09 bps` to `+2211.20 bps`
  - Lower realized loss, but too much lost edge.
- Hybrid old dynamic-stop plus anti-loss skip:
  - Return: `+2870.21 bps`
  - Fills: `72`
  - Wins / losses: `49 / 23`
  - Win rate: `68.06%`

Lesson:

The richer anti-loss outputs are statistically useful, but naive vetoes remove too many winners. The next version should predict trade-level realized loss or loss quantiles, not only binary bad labels.

### 14. Megamesh

Purpose: implement a new strategy based on 50-minute cross-pair minimum and per-pair maximum detection.

Base idea:

1. Use all 10 pairs' OHLCV+indicator histories.
2. Detect a cross-pair minimum over a short window.
3. For each pair, train a maximum detector over the next window.
4. Use one model per pair plus one all-pair model.
5. Blend pair-specific and all-pair max probabilities.
6. Add dynamic stop handling.

Inputs:

- All 10 pairs as a wide multi-pair sequence.
- OHLCV+indicator features.
- Initial window: `50m`.
- Later tested windows: `2h`, `4h`.

Outputs:

- Cross-pair minimum signal.
- Per-pair max probability.
- All-pair max probability.
- Blended score per pair.

Results:

- Permissive 50m:
  - Fills: `1353`
  - Wins / losses: `551 / 802`
  - Return: `-9079.82 bps`
- Strict 50m:
  - Threshold: `0.95`
  - Fills: `51`
  - Wins / losses: `26 / 25`
  - Return: `-871.76 bps`
- 2h version:
  - Fills: `192`
  - Wins / losses: `65 / 127`
  - Return: `-2341.89 bps`
- 4h version:
  - Fills: `90`
  - Wins / losses: `33 / 57`
  - Return: `-1700.65 bps`

Diagnosis:

- Main failure was timeout/no-move churn, not only stops.
- Pair metrics showed some predictive signal, but the exit design did not convert it into PnL.

Lesson:

Megamesh v1 is rejected as standalone. Longer windows did not fix it. Megamesh confirmation also did not improve the best All4One cascade.

### 15. Daily / Rolling 24h Coverage

Purpose: satisfy the requirement that at least one trade per rolling 24h should be possible.

Problem:

The best high-quality cascade is profitable but sparse. It averages more than one fill per active day, but has long inactive gaps.

ZEC+TAO champion coverage:

- Active trade days: `56`
- Max entry gap: `193.83h`

Initial attempts:

- Loosening thresholds reduced gaps but often made the strategy negative.
- Calendar-day top-candidate selector reached many active days but still had max gap above 24h.
- Rolling deadline selectors with 6h exits could not satisfy hard 24h coverage.
- Shorter exits made hard 24h coverage possible but initially negative.

Primary-plus-fallback concept:

- Keep the high-quality champion as primary.
- If no primary trade appears before a coverage deadline, choose a fallback candidate.
- Fallback trades use different target, stop, and holding window.

First positive hard-24h profile:

- Return: `+1307.71 bps`
- Fills: `169`
- Active days: `91`
- Max gap: `24h`
- Win rate: `56.80%`

Lesson:

Hard 24h coverage is possible only with a separate fallback policy. The fallback policy must use smaller targets and shorter exits than the primary strategy.

### 16. Candidate Quality Ensemble

Purpose: use more models to rank fallback candidates and improve hard-24h selection.

Models:

- Histogram Gradient Boosting.
- Extra Trees.
- Random Forest.
- Logistic Regression.

Inputs:

- OHLCV+indicator candidate rows.
- Same chronological 21m training / latest 3m validation split.

Outputs:

- `quality_target_before_stop_probability`
- `quality_high_mfe_probability`
- `quality_safe_non_stop_probability`
- `quality_positive_close_return_probability`
- `quality_composite_probability`

Validation metrics:

- `safe_non_stop_auc`: `0.8140`
- `target_before_stop_auc`: `0.6802`
- `high_mfe_auc`: `0.7510`
- `positive_close_return_auc`: `0.5180`

Use in fallback:

- Fallback candidates are ranked by quality score.
- Avoid penalties can reduce the score.
- Primary trades still keep the higher-quality champion gate.

Results:

- Quality ranking improved hard-24h selection.
- Max-return hard-24h profile:
  - Return: `+1744.08 bps`
  - Fills: `162`
  - Wins / losses: `101 / 61`
  - Win rate: `62.35%`
  - Max gap: `24h`
  - Fallback target: `40 bps`
  - Fallback horizon: `1h`
  - Fallback stop: `90 bps`

Lesson:

Quality ensembles are useful for fallback ranking, especially because fallback trades are not the same as the primary cascade trades.

### 17. High-Win-Rate Fallback Target Compression

Purpose: increase win rate while preserving at least one trade per 24h.

Method:

- Keep hard rolling-24h coverage.
- Keep quality-only fallback ranking.
- Compress fallback target size.
- Test tiny fallback targets: `80`, `40`, `20`, `5 bps`.

Results:

- 40 bps fallback target:
  - Return: `+1744.08 bps`
  - Fills: `162`
  - Win rate: `62.35%`
- 20 bps fallback target:
  - Return: `+1037.77 bps`
  - Fills: `162`
  - Wins / losses: `109 / 53`
  - Win rate: `67.28%`
- 5 bps fallback target before avoid scoring:
  - Higher win rate but less attractive target economics.

Lesson:

Smaller targets raise win rate but reduce ROI. The 40 bps profile is better for balanced ROI. The 20 bps and 5 bps profiles are better for win-rate demonstration.

### 18. Avoid-Trade Ensemble

Purpose: identify and avoid wrong trades from past data.

Loss diagnosis of high-win hard-24h profile:

- Primary losses:
  - ZECUSDT stop losses: `14`
  - ZECUSDT negative timeout closes: `7`
  - TAOUSDT stop losses: `6`
- Fallback losses:
  - WLDUSDT stop losses: `7`
  - TAOUSDT stop losses: `4`
  - ZECUSDT stop losses: `4`
  - Weak timeout closes across WLD/TAO/ZEC.

Models:

- Histogram Gradient Boosting.
- Extra Trees.
- Random Forest.
- Logistic Regression.

Inputs:

- OHLCV+indicator candidate rows.
- Training rows from pre-validation history.
- Labels based on a configured fallback exit shape.

Outputs:

- `avoid_any_bad_probability`
- `avoid_stop_probability`
- `avoid_weak_timeout_probability`
- `good_trade_probability`
- `avoid_trade_probability`

Labels:

- `avoid_stop`: stop hit during the candidate horizon.
- `avoid_weak_timeout`: target not reached, stop not hit, and timeout close non-positive.
- `avoid_any_bad`: stop hit or weak timeout.
- `good_trade`: target before stop or non-stop positive close.

Fallback 1.75h / 20 bps / 100 bps avoid model:

- `avoid_stop_auc`: `0.7985`
- `avoid_weak_timeout_auc`: `0.8365`
- `avoid_any_bad_auc`: `0.6118`
- `good_trade_auc`: `0.6119`

Strategy improvements:

- High-win 20 bps fallback profile with avoid scoring:
  - Return: `+1268.17 bps`
  - Fills: `160`
  - Wins / losses: `109 / 51`
  - Win rate: `68.13%`
- Balanced 40 bps fallback profile with avoid scoring:
  - Return: `+1734.94 bps`
  - Fills: `160`
  - Wins / losses: `101 / 59`
  - Win rate: `63.13%`
- Ultra-small 5 bps fallback target with avoid scoring:
  - Return: `+1249.78 bps`
  - Fills: `160`
  - Wins / losses: `117 / 43`
  - Win rate: `73.13%`
  - Max gap: `24h`
  - Stop exits: `29`

Rejected avoid refinements:

- Symbol-focused WLD/TAO/ZEC avoid model:
  - Weak-timeout AUC: `0.8249`
  - Stop AUC fell to `0.6813`
  - Strategy result: `+511.13 bps`, `68.86%` win rate
- Exact-shape 1.25h / 5 bps / 100 bps avoid model:
  - Stop AUC: `0.8142`
  - Weak-timeout AUC: `0.8281`
  - Strategy result: `+1114.79 bps`, `72.67%` win rate
  - Hard veto cutoffs did not improve it.

Lesson:

The broader 1.75h / 20 bps avoid model ranks reusable candidate quality better than the ultra-tiny exact-shape avoid labels. The next output formulation should predict expected downside or calibrated loss quantiles, not just binary avoid classes.

### 19. All4One EV Policy v2 First Pass And Correction

Purpose: respond to the policy-engine diagnosis by testing expected-value ranking, candidate queue/backfill, separated primary/fallback lanes, and execution cost stress.

Core formula:

```text
EV =
P(target hit before stop) * expected_net_win_bps
- P(stop hit) * expected_stop_loss_bps
- P(bad timeout) * expected_timeout_loss_bps
- expected_fees_bps
- expected_spread_bps
- expected_slippage_bps
```

Ranking score:

```text
score = EV / (1 + tail_loss_penalty)
```

Implementation:

- Script: `scripts/test_all4one_ev_policy.py`
- Candidate source: latest-3-month cascade candidate table.
- Primary lane: ZEC/TAO, 4h momentum filter, proven cascade gates, 6h dynamic-tighten-style exit.
- Fallback lane: looser all-pair candidate family excluding blocked symbols, shorter horizon, fallback-specific target/stop.
- Backfill: when no primary candidate appears before the fallback deadline, rank fallback candidates by EV score rather than threshold score.
- Cost stress: rerun the selected profile with `0`, `5`, and `10 bps` extra slippage.

Initial first-pass results:

- Raw EV without proven gates:
  - Return: `-807.33 bps`
  - Fills: `87`
  - Win rate: `47.13%`
  - Lesson: uncalibrated EV cannot replace the cascade gates cold.
- Gated EV, 40 bps fallback target:
  - Return: `+247.06 bps`
  - Fills: `148`
  - Win rate: `63.51%`
  - +5 bps stress: `-331.36 bps`
  - Lesson: tiny/short targets are fragile.
- Gated EV, 80 bps fallback target:
  - Return: `+1105.60 bps`
  - Fills: `167`
  - Win rate: `55.09%`
  - +5 bps stress: `-292.68 bps`
- Gated EV, 100 bps fallback target:
  - Return: `+1447.73 bps`
  - Fills: `77`
  - Win rate: `58.44%`
  - +5 bps stress: `+746.66 bps`
- Best first-pass EV profile, 120 bps fallback target / 2h fallback horizon:
  - Return: `+1530.46 bps`
  - Fills: `74`
  - Wins / losses: `43 / 31`
  - Win rate: `58.11%`
  - Max entry gap: `23.75h`
  - Realized loss: `2920.22 bps`
  - +5 bps stress: `+906.74 bps`
  - +10 bps stress: `+262.06 bps`
  - Artifact: `labs/results/all4one_ev_policy_v2_target120_20260625/summary.json`

Correction:

A follow-up critique found two important issues in the first EV runner:

- The old coverage metric counted only gaps between entries and ignored validation-start to first-entry and last-entry to validation-end boundary gaps.
- The original queue selector used an oracle window: it could choose the best candidate that would appear later before a deadline, which is not causal.

The runner was updated with:

- `leading_gap_hours`
- `trailing_gap_hours`
- `max_entry_gap_hours_including_boundaries`
- `coverage_failed`
- `--selector-mode causal_bar|oracle_window`
- EV diagnostics for probability mass, EV correlation, lane attribution, exit attribution, and symbol attribution.

Corrected results:

- Corrected oracle-window hard-coverage target-120:
  - Return: `+243.99 bps`
  - Fills: `161`
  - Win rate: `49.69%`
  - Max boundary-aware gap: `24.0h`
  - Stop exits: `50`
  - Mean probability mass: `1.585`
  - `corr_ev_score_net_bps`: `-0.162`
  - Artifact: `labs/results/all4one_ev_policy_v2_target120_oracle_boundary_20260625/summary.json`
- Causal-bar target-120:
  - Return: `-992.28 bps`
  - Fills: `152`
  - Win rate: `49.34%`
  - Max boundary-aware gap: `29.92h`
  - Coverage failed: `true`
  - Mean probability mass: `1.564`
  - `corr_ev_score_net_bps`: `-0.071`
  - Artifact: `labs/results/all4one_ev_policy_v2_target120_causal_boundary_20260625/summary.json`
- Corrected oracle-window with fallback symbol league blocking `ETHUSDT`, `XRPUSDT`, and `SOLUSDT`:
  - Return: `+1175.27 bps`
  - Fills: `164`
  - Win rate: `51.83%`
  - Max boundary-aware gap: `24.0h`
  - Artifact: `labs/results/all4one_ev_policy_v2_target120_oracle_boundary_league1_20260625/summary.json`
- Causal-bar with the same blocked symbols:
  - Return: `-992.28 bps`
  - Coverage failed.

Updated lesson:

The EV policy design is still directionally useful, but the first apparent `+1530.46 bps` result should not be treated as a clean hard-24h result. With boundary-aware coverage and causal selection, the current hand-written EV formula is not viable. The probability components are not mutually exclusive, the probability mass is above 1.0, and EV score is negatively correlated with realized PnL. The next version should train calibrated policy-level outcome probabilities, expected-PnL, and downside quantile models instead of manually blending existing probabilities.

### 20. 80% Win-Rate Feasibility Tests

Purpose: test whether the current All4One EV/fallback family can be fine-tuned to an 80% win-rate target without changing the base strategy.

Searches run:

- Causal sparse EV with hard coverage relaxed (`max_gap=9999`), fallback target `40 bps`.
- Causal sparse EV with hard coverage relaxed, fallback target `120 bps`.
- Causal hard-24h EV with fallback target `40 bps`.
- Quality+avoid hard-24h micro-target fallback search with fallback targets `1`, `2`, `5`, and `10 bps`.
- Quality+avoid hard-24h micro-target search with fallback symbol league `ZECUSDT,TAOUSDT,WLDUSDT`.
- Quality+avoid hard-24h micro-target search with fallback symbol league `ZECUSDT,TAOUSDT`.

Results:

- Sparse causal EV, target 40:
  - Best return: `+2422.95 bps`
  - Fills: `86`
  - Win rate: `65.12%`
  - Max gap: `193.83h`
  - No `>=80%` frontier rows.
- Sparse causal EV, target 120:
  - Best return: `+2432.86 bps`
  - Fills: `87`
  - Win rate: `65.52%`
  - Max gap: `193.83h`
  - No `>=80%` frontier rows.
- Hard-24h causal EV, target 40:
  - Best row: `+76.75 bps`
  - Fills: `156`
  - Win rate: `58.97%`
  - Max gap: `29.92h`
  - Coverage failed.
  - No `>=80%` frontier rows.
- Hard-24h quality+avoid micro-target all-symbol search:
  - Profiles tested: `2592`
  - Viable hard-24h profiles: `1728`
  - Best return: `+1431.19 bps`, `162` fills, `72.22%` win rate.
  - Best win-rate viable row: `73.75%`, `160` fills, `+1113.15 bps`.
  - No `>=80%` rows at any fill threshold.
- Hard-24h quality+avoid micro-target ZEC/TAO/WLD fallback league:
  - Best return: `+1359.93 bps`, `167` fills, `73.05%` win rate.
  - Best win-rate viable row: `74.23%`, `163` fills, `+1114.55 bps`.
  - No `>=80%` rows.
- Hard-24h quality+avoid micro-target ZEC/TAO-only fallback league:
  - No hard-24h viable profiles.
  - No `>=80%` rows.

Artifacts:

- `labs/results/all4one_ev_policy_v2_hard80_sparse_causal_t40_20260625/summary.json`
- `labs/results/all4one_ev_policy_v2_hard80_sparse_causal_t120_20260625/summary.json`
- `labs/results/all4one_ev_policy_v2_hard80_hard24_causal_t40_20260625/summary.json`
- `labs/results/all4one_daily_fallback_avoid_microtarget_hard80_probe_20260625/summary.json`
- `labs/results/all4one_daily_fallback_avoid_microtarget_league_ztw_20260625/summary.json`
- `labs/results/all4one_daily_fallback_avoid_microtarget_league_zt_20260625/summary.json`

Lesson:

The current strategy family cannot be fine-tuned to a practical 80% win-rate profile by threshold search, target compression, EV scoring, or simple symbol leagues. Even with 1 bps fallback targets, the hard-24h frontier tops out around `74.23%`. This confirms that an 80% target should be treated as infeasible for the current policy family until new calibrated policy-outcome, downside-quantile, and replacement-opportunity models are trained.

## Current Strategy Mechanics

There are two practical current modes.

### Mode A: Best ROI Latest-3-Month Cascade

Use when maximizing full-window validation ROI without hard daily coverage.

Candidate universe:

- Latest 3-month validation rows.
- All pairs scored, but only `ZECUSDT` and `TAOUSDT` allowed after symbol filtering.

Entry gate:

- `buy_probability >= 0.75`
- `high_mfe_probability >= 0.62`
- `stop_hit_risk_probability <= 0.70`
- `ret_4h_bps >= -150`
- `predicted_peak_net_bps >= 100`

Exit:

- Primary horizon: `6h`
- Target floor: `100 bps`
- Target cap: `260 bps`
- Dynamic stop tighten with floor around `140 bps`
- Stop ceiling: `260 bps`

Result:

- Return: `+3220.56 bps`
- Fills: `94`
- Win rate: `65.96%`

Weakness:

- Symbol concentration.
- Long inactive gaps.
- Validation-tuned thresholds.

### Mode B: Hard Rolling-24h Primary + Fallback

Use when at least one trade per rolling 24h is required.

Primary candidate:

- Same idea as the high-quality ZEC+TAO cascade.
- Primary entries are preferred whenever available before the deadline.

Fallback candidate:

- Uses all candidate rows that pass loose fallback filters.
- Ranked by candidate quality ensemble and avoid-trade penalty.
- Uses a shorter horizon and smaller target.

Ultra-win-rate hard-24h profile:

- Fallback filters:
  - `buy_probability >= 0.15`
  - `high_mfe_probability >= 0.45`
  - `stop_hit_risk_probability <= 0.90`
  - `predicted_peak_net_bps >= 5`
- Fallback exit:
  - Horizon: `1.25h`
  - Target: `5 bps`
  - Stop: `100 bps`
- Scoring:
  - Candidate quality score.
  - Penalty from avoid-trade probability.

Result:

- Return: `+1249.78 bps`
- Fills: `160`
- Wins / losses: `117 / 43`
- Win rate: `73.13%`
- Max entry gap: `24h`

Weakness:

- Ultra-small fallback target may be fragile after slippage/spread.
- ROI is lower than the sparse champion.
- Some trades are forced by coverage, so avoid models cannot remove every bad candidate.

## Why Losses Still Happen

The main loss causes are:

- Full stop losses dominate realized loss.
- Some symbols have structurally worse behavior for this setup.
- Fallback trades are forced by coverage deadlines, reducing candidate quality.
- High-MFE and stop-risk probabilities are useful but not perfectly separated between winners and losers.
- Binary avoid labels do not fully capture trade-level opportunity cost.
- Tiny targets improve win rate but increase sensitivity to fees, spread, and execution assumptions.

The strongest diagnostic finding is that wrong trades are structured, not random. They cluster by symbol, stop-out behavior, and weak timeout behavior.

## Experiments Rejected Or Not Promoted

The following were tested and should not be promoted as-is:

- Buy-precision-only All4One.
- Frozen old All4One champion after failed walk-forward.
- First SL acceptance logistic/HGB filters.
- First TCN acceptance model.
- Robust FFN+LSTM and weighted variants, despite reducing losses.
- Best-pair minimum / one-bar-after-minimum standalone strategy.
- Multi-pair LSTM standalone paper overlay except tiny sparse threshold.
- Megamesh 50m standalone.
- Megamesh 2h and 4h standalone.
- Megamesh confirmation filter on the best cascade.
- ZEC+TAO-only anti-loss model.
- Naive anti-loss hard-veto replacement for the old dynamic stop.
- Symbol-focused avoid model.
- Exact-shape 5 bps avoid model.

## Most Important Lessons

1. Exact minimum prediction is not the best target.
2. Stop risk and future excursion are much more predictable.
3. Pair selection needs all-pair sequence context.
4. High precision exists but is sparse.
5. Dynamic stops help, but hard vetoes remove too many winners unless calibrated carefully.
6. The best ROI mode and the best hard-24h mode are different strategies.
7. Hard coverage requires a fallback policy with separate exit logic.
8. Tiny fallback targets raise win rate but reduce robustness to real execution costs.
9. Symbol and regime filters matter.
10. Every validation-tuned champion needs frozen walk-forward and symbol-holdout validation before promotion.

## Key Artifacts

- Best ROI cascade summary: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`
- Best ROI cascade trades: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/grid_b0.75_m0.62_s0.70_trades.csv`
- Hard-24h max-return summary: `labs/results/all4one_daily_fallback_optimizer_quality_tinytarget_refine_v1_20260625/summary.json`
- Hard-24h max-win-rate avoid summary: `labs/results/all4one_daily_fallback_avoid_ultrawin_t5_v1_20260625/summary.json`
- EV Policy v2 initial target-120 summary: `labs/results/all4one_ev_policy_v2_target120_20260625/summary.json`
- EV Policy v2 corrected oracle summary: `labs/results/all4one_ev_policy_v2_target120_oracle_boundary_20260625/summary.json`
- EV Policy v2 corrected causal summary: `labs/results/all4one_ev_policy_v2_target120_causal_boundary_20260625/summary.json`
- Candidate quality ensemble summary: `labs/results/all4one_candidate_quality_ensemble_train21m_last3m_v1_20260625/summary.json`
- Avoid-trade ensemble summary: `labs/results/all4one_avoid_trade_ensemble_fallback175_t20_s100_v1_20260625/summary.json`
- Exact-shape avoid rejected summary: `labs/results/all4one_avoid_trade_ensemble_fallback125_t5_s100_capped_v1_20260625/summary.json`
- Dynamic stop LSTM summary: `labs/results/all4one_dynamic_stop_lstm_train21m_last3m_fast_v1_20260625/summary.json`
- Anti-loss LSTM all-pair summary: `labs/results/all4one_anti_loss_lstm_allpairs_capped_fast_v2_20260625/summary.json`
- Megamesh strict summary: `labs/results/megamesh_train21m_last3m_strict_v1_20260625/summary.json`
- Consolidated experience memory: `docs/experiences/strategy-research-results.md`

## Recommended Next Work

The next highest-value work is not another binary avoid model. It should change the target formulation.

Recommended next model:

- Input: executed and near-executed policy candidates, including blocked alternatives.
- Outputs:
  - Expected downside in bps.
  - Loss quantile, for example 80th or 90th percentile adverse move.
  - Probability of stop before target.
  - Probability of weak timeout.
  - Expected replacement opportunity cost if skipped.
- Training:
  - Chronological train/calibration/validation split.
  - Calibrate probabilities on a separate calibration slice.
  - Evaluate through the full paper policy, not only AUC.

Recommended validation:

- Freeze the current best thresholds.
- Run walk-forward folds.
- Run symbol-holdout tests, especially excluding ZECUSDT.
- Compare against equal-weight hold, no-trade, and the older cross-pair volume/perturbation baseline.
- Report return, win rate, realized loss, stop exits, max drawdown, fills/day, active days, and max entry gap.

Until those pass, the current results should remain research-only.
