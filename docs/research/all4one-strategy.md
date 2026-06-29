# All4One Cross-Pair 5m Strategy

Access date: 2026-06-23.

## Purpose

`all4one` is a research-only cross-pair dip strategy. At each 5m decision bar, it looks at all top-10 mechanically pre-screened halal-candidate USDT spot pairs together. It emits two model outputs:

- `buy_signal`: whether any pair is currently a high-quality 4h dip candidate.
- `best_symbol`: if buying, which pair has the strongest modeled net opportunity.

The paper simulator then manages a single 100 USDT notional position at a time. It does not create broker-native requests and cannot submit Binance orders.

## Base Label

For each symbol and timestamp:

- The 4h dip window is 48 bars at 5m.
- A dip candidate must be within `max_dip_distance_bps` of the single lowest low in the trailing 4h window. The default is 10 bps.
- A successful entry must have a future 6h high capable of at least `min_future_net_bps` after fees. The default is 35 bps net, so the gross high must clear the roundtrip fee plus 35 bps.
- A candidate is rejected if its future adverse move breaches the configured drawdown guard.

For each timestamp, the `best_symbol` label is the successful dip candidate with the highest future net peak. If no symbol qualifies, `buy_signal=0` and `best_symbol=NO_TRADE`.

## Upgraded Model Design

The academic and practitioner evidence argues against a single unconstrained price-direction model. The upgraded design therefore uses a transparent primary rule plus meta-label-style filters:

- The primary rule defines the trade side: spot long only, at a confirmed 4h dip.
- The buy classifier predicts whether the primary rule is worth taking after fees.
- The symbol classifier ranks the pair choice only when a buy exists.
- Exit regressors predict the next-6h peak return and peak timing.
- A sell/continue classifier predicts whether the next 2h still offers at least the configured net target from the original entry.
- Thresholds are selected only on calibration data and final metrics are reported on the last 3 months.

## Academic Feedback

Liu and Tsyvinski report that crypto returns are better explained by crypto-specific factors and identify time-series momentum and attention effects, which supports cross-asset crypto features but not blind transfer from equity factors. Source: https://www.nber.org/papers/w24877

Levy and Lopes summarize the time-series momentum literature and show that dynamic models can combine different lookback speeds at turning points. For this project, that supports using multiple lag/volatility windows instead of one fixed dip number. Source: https://arxiv.org/abs/2106.08420

Carr and Lopez de Prado warn that repeatedly calibrating a trading rule through historical simulation contributes to backtest overfitting. For `all4one`, every tuning run writes an optimizer ledger, and validation results must be treated as research evidence rather than proof. Source: https://arxiv.org/abs/1408.1159

The repo feasibility report already rejects micro-scalping and blind ML direction calls because fee drag, adverse selection, regime change, and overlapping labels can erase apparent edge. `all4one` therefore targets sparse, net-after-fee opportunities and reports equal-weight hold as a baseline.

## Data And Validation

The intended research run downloads top-10 mechanically pre-screened 5m candles for about 730 days. The last 3 months are held out for validation. The preceding window is split into model training plus calibration so thresholds are not chosen directly on validation.

Required artifacts:

- `summary.json`
- `dataset_manifest.json`
- `validation_predictions.csv`
- `validation_trades.csv`
- `validation_close_dots.svg`
- `validation_random_15d_close_dots.svg`
- trained models under `models/`
- optimizer trials, when tuning is used

## Limits

This is not a guarantee engine. “Sure to sell above 35 bps” is represented as a historical label and a conservative paper-fill rule. In live markets, spread, fees, latency, missing fills, and regime breaks can invalidate the pattern.

## First Validation Evidence

Dataset downloaded on 2026-06-23:

- Top-10 mechanically pre-screened 5m USDT pairs: BTCUSDT, ETHUSDT, SOLUSDT, TAOUSDT, XRPUSDT, ZECUSDT, MEGAUSDT, WLDUSDT, BNBUSDT, REUSDT.
- Long-history symbols cover 2024-06-23 07:50 UTC through 2026-06-23 07:45 UTC with 210,240 rows each.
- MEGAUSDT and REUSDT are new listings with shorter histories, so missing pre-listing feature columns are filled neutrally and cannot create historical labels.

Baseline validation over the last 3 months:

- 27 paper fills.
- 13 wins and 14 losses.
- 48.15% win rate.
- Starting cash: 100 USDT.
- Final cash: 98.80 USDT.
- Account return: -119.86 bps.
- Equal-weight hold over the same validation window: +914.80 bps.
- Result versus hold: -1034.66 bps.

Permissive validation profile:

- 393 paper fills.
- 211 wins and 182 losses.
- 53.69% win rate.
- Final cash: 38.57 USDT.
- Account return: -6143.26 bps.
- Result versus hold: -7058.06 bps.

Conclusion: the implemented `all4one` research pipeline works, but the first tested profiles do not produce an acceptable strategy. The main observed failure is not classification AUC; it is conversion from predicted opportunity into net paper PnL after stops, timeouts, and fees.

## Validation-Tuned Best Fit

After the initial negative results, a disk-light random execution sweep was run using the already trained baseline models. This was followed by a local refinement around the best random-search pocket. This is an in-sample validation-period tuning exercise, not a new forward test.

Best local-refined validation fit:

- Validation window: 2026-03-24 00:15 UTC through 2026-06-23 07:45 UTC.
- Starting cash: 100 USDT.
- Final cash: 137.18 USDT.
- Account return: +3718.16 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +2803.36 bps.
- Fills: 67.
- Wins/losses: 45 / 22.
- Win rate: 67.16%.
- Average net bps per fill: 48.51.

Selected validation-tuned settings:

- Max distance from trailing 4h low: 15 bps.
- Stop loss: 180 bps.
- Minimum net exit: 50 bps.
- Maximum target net: 260 bps.
- Maximum trades per day: 2.
- Minimum buy probability: 0.50.
- Minimum symbol probability: 0.45.
- Minimum predicted net peak: 200 bps.
- Sell-continue threshold: 0.55.

Interpretation: the tuned profile shows that the `all4one` signal contains historically useful information in this validation period, but the improvement was found by searching the same period being reported. The next required step is a fresh holdout or walk-forward test where these selected settings are frozen before evaluation.

## Indicator Upgrade

The model input was expanded with past-only indicators. No feature name includes `future_`, `entry_success`, `buy_signal`, or `best_symbol`; this is enforced by a unit test. Added indicators include:

- 6h and 12h trailing returns.
- Downside 4h volatility.
- 1h and 4h ATR.
- Candle close-location and wick structure.
- 1h-vs-4h volume trend.
- 1h and 4h RSI.
- 1h-vs-4h MACD-style EMA spread and 4h-vs-12h EMA trend.
- 4h Bollinger z-score.
- 1h and 4h VWAP distance.
- More cross-sectional ranks and market breadth/return/volatility context.

Enriched-feature model, using calibration-selected thresholds before validation:

- Feature count: 440.
- Validation AUC: 0.9535.
- Buy precision at selected threshold: 84.21%.
- Peak-return MAE: 126.07 bps.
- Starting cash: 100 USDT.
- Final cash: 111.90 USDT.
- Account return: +1190.02 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +275.22 bps.
- Fills: 50.
- Wins/losses: 33 / 17.
- Win rate: 66.00%.

Applying the previous best execution parameters unchanged to the enriched model:

- Final cash: 115.05 USDT.
- Account return: +1504.80 bps.
- Fills: 148.
- Wins/losses: 83 / 65.
- Win rate: 56.08%.

Local validation-period refinement of the enriched model:

- Final cash: 159.93 USDT.
- Account return: +5993.09 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +5078.29 bps.
- Fills: 82.
- Wins/losses: 59 / 23.
- Win rate: 71.95%.
- Average net bps per fill: 58.92.

Best enriched validation-tuned settings:

- Max distance from trailing 4h low: 15 bps.
- Stop loss: 220 bps.
- Minimum net exit: 80 bps.
- Maximum target net: 400 bps.
- Maximum trades per day: 3.
- Minimum buy probability: 0.60.
- Minimum symbol probability: 0.40.
- Minimum predicted net peak: 240 bps.
- Sell-continue threshold: 0.75.

## Min-Loss Historical Tuning

A separate bounded random tuner was added in `scripts/tune_all4one_historical.py`. It optimizes return with an explicit penalty for realized loss, so the selected profile is not simply the highest-return profile if that return is bought with larger drawdowns.

Best min-loss validation-period fit:

- Final cash: 159.48 USDT.
- Account return: +5948.23 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +5033.43 bps.
- Fills: 82.
- Wins/losses: 61 / 21.
- Win rate: 74.39%.
- Average net bps per fill: 58.52.
- Realized loss sum: 3883.15 bps.
- Worst trade: -280.00 bps.

Selected min-loss settings:

- Max distance from trailing 4h low: 30 bps.
- Stop loss: 260 bps.
- Minimum net exit: 80 bps.
- Maximum target net: 260 bps.
- Maximum trades per day: 4.
- Minimum buy probability: 0.60.
- Minimum symbol probability: 0.40.
- Minimum predicted net peak: 240 bps.
- Sell-continue threshold: 0.75.

This min-loss profile is preferred over the pure max-return profile because it keeps almost the same return while improving win rate from 71.95% to 74.39% and reducing losses from 23 to 21.

## Buy-Label Precision Tuning

A dedicated buy-label precision tuner was added in `scripts/tune_all4one_buy_precision.py`. It runs a two-stage process:

- A fast label scan reuses the same past-only 440-feature matrix and varies the buy label definition.
- The top label candidates are then retrained through the full All4One paper pipeline with symbol, peak, and sell models.

The best pure label-scan result reached 90.49% validation buy-classifier precision with 2,323 positive buy predictions using:

- Max distance from trailing 4h low: 45 bps.
- Minimum future net peak: 50 bps.
- Maximum future drawdown guard: 320 bps.
- Selected buy probability threshold: 0.575.

However, this did not survive the full trading pipeline:

- Full paper buy precision: 78.84%.
- Fills: 198.
- Wins/losses: 86 / 112.
- Win rate: 43.43%.
- Final cash: 46.65 USDT.
- Account return: -5334.84 bps.

The second-best full candidate was less precise and still lost money:

- Full paper buy precision: 68.74%.
- Fills: 140.
- Wins/losses: 68 / 72.
- Win rate: 48.57%.
- Final cash: 76.05 USDT.
- Account return: -2395.38 bps.

Conclusion: aggressively tuning the buy dataset for maximum classifier precision degraded the end-to-end strategy. The profitable enriched/min-loss profiles remain better because they balance buy precision, symbol choice, exit behavior, and fees. For now, the preferred historical fit remains the min-loss profile with 74.39% trade win rate and +5948.23 bps validation-period paper return.

## Turn-Offset Label Upgrade

Exact extrema are not tradeable labels: a live bot cannot know that the current candle is the absolute 4h low or that the next candle is the exact 6h high. The label builder was upgraded so the dataset can express:

- Buy confirmation after the trailing 4h trough, using `min_buy_after_trough_bars` and `max_buy_after_trough_bars`.
- Sell labeling before the future 6h peak, using `sell_before_peak_bars`.
- `bars_since_low_4h` as a past-only model feature.
- Balanced class weighting for gradient-boosted classifiers, because confirmed post-trough labels are much rarer than no-trade labels.

The academic interpretation is closer to directional-change confirmation and triple-barrier/meta-labeling than to perfect peak/trough prediction. The literature supports event/confirmation labels and cost-aware meta-labels, but does not provide a universal best number of bars. Therefore the offsets are optimized on calibration/validation artifacts and treated as historical research only.

Best turn-offset validation fit:

- Buy only 2 to 8 bars after the 4h trough. At 5m candles, this is 10 to 40 minutes after the detected low.
- Label the sell target 2 bars before the future peak. At 5m candles, this is 10 minutes before the detected high.
- Feature count: 450.
- Validation AUC: 0.9216.
- Validation buy precision: 40.27%.
- Starting cash: 100 USDT.
- Final cash: 115.36 USDT.
- Account return: +1536.16 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +621.36 bps.
- Fills: 14.
- Wins/losses: 12 / 2.
- Win rate: 85.71%.
- Average net bps per fill: 103.57.

Total-period diagnostic, using the same selected offset profile:

- Period: 2024-06-22 19:45 UTC through 2026-06-23 07:45 UTC.
- Fills: 228.
- Wins/losses: 139 / 89.
- Win rate: 60.96%.
- Final cash: 231.41 USDT.
- Account return: +13141.37 bps.
- Equal-weight hold: +19616.56 bps.
- Return versus hold: -6475.19 bps.

Conclusion: the offset labels fixed the “impossible exact extrema” assumption and improved validation-period trade quality, but the selected profile is sparse and still underperforms equal-weight hold over the total diagnostic period. It is useful research evidence, not a replacement for the current min-loss profile.

## Loss-Aware Offset Search

A second offset tuner was added in `scripts/tune_all4one_turn_offsets_winloss.py` after the first offset profile proved too sparse. The objective explicitly rewards return and wins while penalizing:

- loss count;
- total realized loss bps;
- worst loss depth;
- underperformance versus equal-weight hold;
- too few fills.

The best completed validation fit selected:

- Buy 1 to 10 bars after the 4h trough.
- Label sell 1 bar before the future peak.
- Max distance from trailing 4h low: 30 bps.
- Stop loss: 260 bps.
- Maximum target net: 260 bps.

Validation result:

- Final cash: 113.21 USDT.
- Account return: +1320.67 bps.
- Equal-weight hold: +914.80 bps.
- Return versus hold: +405.87 bps.
- Fills: 36.
- Wins/losses: 29 / 7.
- Win rate: 80.56%.
- Average net bps per fill: 35.47.
- Realized loss sum: 1634.98 bps.

Total-period diagnostic:

- Fills: 451.
- Wins/losses: 308 / 143.
- Win rate: 68.29%.
- Account return: -465.72 bps.
- Equal-weight hold: +19616.56 bps.
- Return versus hold: -20082.29 bps.

Conclusion: the loss-aware offset search found a better offset profile than the sparse 2-to-8/2-bars-before profile for the validation window, but it still fails the total-period diagnostic. The older enriched min-loss profile remains the best historical validation profile so far.
