# ExecPlan 0014 All4One Cross-Pair 5m

Objective: implement and validate a research-only `all4one` strategy that uses one 5m, 10-symbol dataset to decide whether to buy and which symbol is the best current 4h dip candidate.

Scope:
- mechanically pre-screened top-volume USDT spot universe;
- compact Binance public 5m candle dataset covering about 24 months;
- one wide cross-pair dataset with all selected symbols present at each timestamp;
- buy classifier for `buy_signal`;
- symbol classifier for `best_symbol`;
- exit models for next-6h peak return, peak timing, and whether a profitable 2h continuation remains;
- 3-month chronological validation using a 100 USDT paper account and conservative 20 bps roundtrip fee.

Non-goals:
- no live trading;
- no mainnet order path;
- no futures, margin, shorting, lending, or derivatives;
- no fatwa or final halal approval;
- no guaranteed future profit or perfect-result claim.

Evidence:
- Started after request for a 5m all-pairs strategy called `all4one`.
- Added `docs/research/all4one-strategy.md` with academic feedback and the upgraded meta-label/ranking design.
- Implemented `src/quantbot/research/all4one.py` with one wide 10-symbol 5m dataset, buy classifier, symbol classifier, peak-return regressor, peak-offset regressor, sell/continue classifier, 100 USDT paper account, and close-price SVG buy/sell plots.
- Added CLI commands `quantbot research all4one` and `quantbot research all4one-optimize`.
- Added UI artifact registry entries for `all4one` summaries, trades, optimizer trials, and SVG plots.
- Downloaded top-10 mechanically pre-screened 5m candles for 730 days under `data/klines/public_2y_top_halal_5m`; long-history symbols have 210,240 rows from 2024-06-23 07:50 UTC to 2026-06-23 07:45 UTC, while MEGAUSDT and REUSDT are short-history new listings.
- Patched the public candle downloader so monthly archive downloads append only the missing REST tail instead of falling back to re-downloading an entire symbol.
- Baseline full-data validation, last 3 months ending 2026-06-23 07:45 UTC: 27 fills, 13 wins, 14 losses, 48.15% win rate, final cash 98.80 USDT from 100 USDT, -119.86 bps account return, equal-weight hold +914.80 bps, underperformed hold by -1034.66 bps.
- Bounded 8-trial optimizer with stricter gates produced no validation fills; this is recorded as abstention failure rather than accepted as a strategy win.
- Permissive profile validation: 393 fills, 53.69% win rate, final cash 38.57 USDT, -6143.26 bps account return, underperformed hold by -7058.06 bps. More trades worsened results after stops, fees, and timeouts.
- Random validation-period execution tuning found a positive historical pocket: 98 fills, 55 wins, 43 losses, 56.12% win rate, final cash 120.71 USDT, +2070.69 bps account return, +1155.89 bps versus equal-weight hold. Artifacts: `labs/results/all4one_5m_random_finetune/summary.json`.
- Local refinement around that pocket improved the validation-period best-fit to: 67 fills, 45 wins, 22 losses, 67.16% win rate, final cash 137.18 USDT, +3718.16 bps account return, +2803.36 bps versus equal-weight hold. Selected settings: max 4h dip distance 15 bps, 180 bps stop, 50 bps minimum net exit, 260 bps target cap, 2 trades/day, buy probability >= 0.50, symbol probability >= 0.45, predicted net peak >= 200 bps, sell-continue threshold 0.55.
- Added past-only indicators with a leakage guard test: 6h/12h returns, downside volatility, ATR, wick/close-location features, volume trend, RSI, MACD/EMA trend, Bollinger z, VWAP distance, more cross-sectional ranks, and market-context breadth/return/volatility features. Feature count increased from 210 to 440, and `tests/unit/test_all4one.py` asserts feature names do not include future labels.
- Enriched-feature model with calibration-selected thresholds improved the untuned validation result to: 50 fills, 33 wins, 17 losses, 66.00% win rate, final cash 111.90 USDT, +1190.02 bps account return, +275.22 bps versus equal-weight hold. Validation AUC improved to 0.9535 and peak-return MAE improved to 126.07 bps.
- Applying the previous local-refined execution settings unchanged to the enriched model stayed positive: 148 fills, 83 wins, 65 losses, 56.08% win rate, final cash 115.05 USDT, +1504.80 bps account return.
- Local validation-period refinement of the enriched model produced the current best historical fit: 82 fills, 59 wins, 23 losses, 71.95% win rate, final cash 159.93 USDT, +5993.09 bps account return, +5078.29 bps versus equal-weight hold. Selected settings: max 4h dip distance 15 bps, 220 bps stop, 80 bps minimum net exit, 400 bps target cap, 3 trades/day, buy probability >= 0.60, symbol probability >= 0.40, predicted net peak >= 240 bps, sell-continue threshold 0.75.
- Added reproducible disk-light tuner `scripts/tune_all4one_historical.py`, which optimizes return with an explicit realized-loss penalty and writes compact trial/trade artifacts.
- 1200-trial min-loss search selected a slightly lower-return but lower-loss profile: 82 fills, 61 wins, 21 losses, 74.39% win rate, final cash 159.48 USDT, +5948.23 bps account return, +5033.43 bps versus equal-weight hold, realized loss sum 3883.15 bps. Selected settings: max 4h dip distance 30 bps, 260 bps stop, 80 bps minimum net exit, 260 bps target cap, 4 trades/day, buy probability >= 0.60, symbol probability >= 0.40, predicted net peak >= 240 bps, sell-continue threshold 0.75.
- Added two-stage buy-label precision tuner `scripts/tune_all4one_buy_precision.py`. It scans label definitions on the shared past-only 440-feature matrix and then runs full paper simulations for top precision candidates. Artifacts: `labs/results/all4one_5m_buy_precision/summary.json`, `buy_precision_label_trials.csv`, and `buy_precision_full_trials.csv`.
- Buy-label precision scan found a high pure-classifier precision label: 90.49% validation precision, 2,323 positive predictions, max 4h dip distance 45 bps, minimum future net peak 50 bps, drawdown guard 320 bps, buy probability threshold 0.575.
- The high-precision label failed the full strategy: full paper precision 78.84%, 198 fills, 86 wins, 112 losses, 43.43% win rate, final cash 46.65 USDT, -5334.84 bps account return. The next full candidate also lost money: full paper precision 68.74%, 140 fills, 68 wins, 72 losses, final cash 76.05 USDT, -2395.38 bps account return.
- Implemented turn-offset labels so buys are labeled after the detected 4h trough and sell targets are labeled before the future 6h peak. Added `bars_since_low_4h` as a past-only feature and enabled balanced class weighting for gradient-boosted classifiers to address rare confirmed-entry labels. Script: `scripts/tune_all4one_turn_offsets.py`.
- Turn-offset sweep selected: buy 2 to 8 bars after the trailing 4h trough and label sell 2 bars before the future peak. Validation result: 14 fills, 12 wins, 2 losses, 85.71% win rate, final cash 115.36 USDT, +1536.16 bps account return, +621.36 bps versus equal-weight hold. Feature count increased to 450. Artifacts: `labs/results/all4one_5m_turn_offsets/summary.json`, `turn_offset_trials.csv`, selected models under `selected/models/`.
- Total-period diagnostic for the selected offset profile: 228 fills, 139 wins, 89 losses, 60.96% win rate, final cash 231.41 USDT, +13141.37 bps account return, but equal-weight hold returned +19616.56 bps, so the offset profile underperformed hold by -6475.19 bps over the total diagnostic period.
- Added loss-aware offset tuner `scripts/tune_all4one_turn_offsets_winloss.py`, which searches offset labels plus execution settings while penalizing loss count, realized loss bps, worst loss depth, hold underperformance, and too-few fills. Early-stopped completed trials selected buy 1 to 10 bars after the 4h trough and label sell 1 bar before the future peak. Validation: 36 fills, 29 wins, 7 losses, 80.56% win rate, final cash 113.21 USDT, +1320.67 bps return, +405.87 bps versus hold, realized loss sum 1634.98 bps.
- Total-period diagnostic for the loss-aware offset profile: 451 fills, 308 wins, 143 losses, 68.29% win rate, -465.72 bps account return, underperforming equal-weight hold by -20082.29 bps.
- Current verdict: `all4one` enriched indicators materially improved precision and historical validation PnL, but maximizing the buy-label classifier precision alone degraded end-to-end results. Turn-offset labels make the dataset more realistic and the loss-aware offset search improved validation loss balance, but offset profiles still do not beat hold over the total diagnostic period. The min-loss profile is still the preferred historical fit because it keeps nearly the same return as the max-return refined profile with fewer losses and lower realized loss, but it is still validation-tuned and must be tested on a fresh holdout/walk-forward period before any confidence upgrade.
- Added `docs/research/all4one-strategy.md` with academic feedback and the upgraded meta-label/ranking design.
- Implemented `src/quantbot/research/all4one.py` with one wide 10-symbol 5m dataset, buy classifier, symbol classifier, peak-return regressor, peak-offset regressor, sell/continue classifier, 100 USDT paper account, and close-price SVG buy/sell plots.
- Added CLI commands `quantbot research all4one` and `quantbot research all4one-optimize`.
- Added UI artifact registry entries for `all4one` summaries, trades, optimizer trials, and SVG plots.
- Downloaded top-10 mechanically pre-screened 5m candles for 730 days under `data/klines/public_2y_top_halal_5m`; long-history symbols have 210,240 rows from 2024-06-23 07:50 UTC to 2026-06-23 07:45 UTC, while MEGAUSDT and REUSDT are short-history new listings.
- Patched the public candle downloader so monthly archive downloads append only the missing REST tail instead of falling back to re-downloading an entire symbol.
- Baseline full-data validation, last 3 months ending 2026-06-23 07:45 UTC: 27 fills, 13 wins, 14 losses, 48.15% win rate, final cash 98.80 USDT from 100 USDT, -119.86 bps account return, equal-weight hold +914.80 bps, underperformed hold by -1034.66 bps.
- Bounded 8-trial optimizer with stricter gates produced no validation fills; this is recorded as abstention failure rather than accepted as a strategy win.
- Permissive profile validation: 393 fills, 53.69% win rate, final cash 38.57 USDT, -6143.26 bps account return, underperformed hold by -7058.06 bps. More trades worsened results after stops, fees, and timeouts.
- Current verdict: `all4one` implementation is complete for research, but the tested profiles are not acceptable for trading and should remain rejected/experimental until the label/execution design is improved.
