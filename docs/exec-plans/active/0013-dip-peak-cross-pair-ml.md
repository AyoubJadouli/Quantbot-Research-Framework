# ExecPlan 0013 Dip Peak Cross Pair ML

Objective: implement and validate a research-only cross-pair ML strategy that buys confirmed 24h dips and exits at a model-predicted 24h peak using 1h candles.

Scope:
- mechanically pre-screened top-volume USDT spot universe;
- compact Binance public 1h candle dataset covering about 27 months;
- 24-month training window followed by 3-month validation window;
- entry classifier for confirmed dips;
- exit regressors for next-24h peak return and peak-hour timing;
- cross-pair paper simulation that selects the best candidate pair per decision time.

Non-goals:
- no live trading;
- no mainnet order path;
- no futures, margin, shorting, lending, or derivatives;
- no fatwa or final halal approval;
- no future-profit guarantee.

Evidence:
- Started after the volume/perturbation optimizer did not match the requested two-model dip/peak design.
- Implemented `quantbot research dip-peak` and `quantbot research dip-peak-optimize`.
- Downloaded/refreshed top-10 mechanically pre-screened USDT spot 1h candles under `data/klines/public_27m_top_halal_1h`.
- Data span: 9 symbols cover 2024-03-22 10:00 UTC to 2026-06-22 04:00 UTC; REUSDT starts 2026-06-18 because it is newly listed.
- Default profile validation, 2026-03-22 to 2026-06-22: 22 fills, 54.55% win rate, -336.55 bps net after 20 bps roundtrip fee.
- Optimized profile selected trial 22: max 24h position 0.25, confirmed position 0.25, min success label 30 bps, max success drawdown 300 bps, 400 bps stop, 1 trade/day.
- Optimized validation result, 2026-03-22 to 2026-06-22: 51 fills, 62.75% win rate, +1841.36 bps net, +36.11 bps average per fill.
- Equal-weight hold over the same validation window: +2617.05 bps, so the optimized strategy underperformed hold by -775.69 bps.
- Artifacts: `labs/results/dip_peak_ml_27m/summary.json`, `labs/results/dip_peak_ml_27m_optimizer/summary.json`, `labs/results/dip_peak_ml_27m_optimizer/optimizer_trials.csv`, `labs/results/dip_peak_ml_27m_optimizer/selected/validation_trade_dots.svg`.
- Added a strict `min_exit_net_bps` rule so predicted-limit exits do not take profit below 0.3% net by default.
- Tuned longer horizons/timeouts over 96 trials: 24h, 36h, 48h, and 72h with 30/50 bps minimum net exit floors.
- Best long-exit validation result selected 36h, 30 bps minimum net exit, 400 bps stop, 1 trade/day: 62 fills, 56.45% win rate, +2098.31 bps net, +33.84 bps average per fill.
- Best long-exit result still underperformed equal-weight hold by -518.74 bps.
- Long-exit signal timing audit: entries remain near real dips, but exits are not close to true highs; only 13/62 exits were within 3h of the real next-36h peak and median missed upside was 270.28 bps.
- Long-exit artifacts: `labs/results/dip_peak_ml_27m_long_exit_optimizer/summary.json`, `labs/results/dip_peak_ml_27m_long_exit_optimizer/optimizer_trials.csv`, `labs/results/dip_peak_ml_27m_long_exit_optimizer/selected/signal_timing_audit_summary.json`.
- Removed older generated 1h candle/result artifacts and replaced the UI artifact registry with the 15m result paths.
- Implemented a separate 15m research strategy: 4h dip lookback, 6h peak-label window, 8h timeout, and tunable confirmation/dip/stop/target/trade-count parameters.
- Downloaded fresh top-10 mechanically pre-screened 15m candles under `data/klines/public_27m_top_halal_15m`; long-history symbols cover 2024-03-23 to 2026-06-22, while MEGAUSDT and REUSDT are new listings with shorter history.
- First bounded 15m optimizer run was stopped because trial ordering over-tested the strictest bucket; optimizer was patched to sample evenly across the full parameter grid.
- Fair 36-trial 15m optimizer selected: max 4h position 0.15, confirmed position 0.15, 2-bar confirmation, 120 bps stop, 50 bps minimum net exit, 3 trades/day.
- 15m validation result, 2026-03-23 to 2026-06-22: 19 fills, 78.95% win rate, +950.87 bps net, +50.05 bps average per fill.
- Equal-weight hold over the same 15m validation window: +1518.95 bps, so the selected 15m strategy underperformed hold by -568.08 bps.
- 15m timing audit: 19/19 entries were in the selected 4h dip band; median entry position was 4.23% of the 4h range; 17/19 entries were within 15 minutes of the real 4h low; predicted-limit exits had median 97.66% capture of the next-6h peak.
- 15m artifacts: `labs/results/dip_peak_15m_4h_6h_8h_optimizer/summary.json`, `labs/results/dip_peak_15m_4h_6h_8h_optimizer/optimizer_trials.csv`, `labs/results/dip_peak_15m_4h_6h_8h_optimizer/selected/signal_timing_audit_summary.json`.
- Created stable live-test checkpoint `labs/checkpoints/dip_peak_15m_live` with the selected entry classifier, peak-return regressor, peak-offset regressor, and summary metadata.
- Added paper-only live terminal script `scripts/live_test_15m.py` and config `config/live-test-15m.yaml`; it starts with 100 USDT, polls Binance public 15m candles, refreshes a Rich terminal dashboard, and tracks paper wins/losses, gross bps, net bps, equity, open position, latest signals, and recent closed trades.
- Smoke-tested `scripts/live_test_15m.py --iterations 1` successfully against Binance public data. No API keys or order endpoints are used.
