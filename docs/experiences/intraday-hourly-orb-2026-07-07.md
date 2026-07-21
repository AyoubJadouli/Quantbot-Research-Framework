# Intraday Hourly Opening-Range Breakout

Status: rejected

Last updated: 2026-07-07

## Compact Summary

Tested a 24/7 crypto adaptation of intraday opening-range breakout: each UTC hour becomes a mini-session, buy upward range breakouts, then exit to cash by fixed stop/target/timeout. ORB was the best new high-turnover academic-style attempt in this pass, but it still failed at 31 bps: best high-turnover row ended 5.55 USDT from 100, slightly worse than residual reversal's 6.13 USDT.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Targeted 31 bps best high-turnover | 2026-04-01 to 2026-07-01 | -94.45% | n/a | 953 | 304/649 | 10.47 trades/day, +0.77 gross bps/trade, -14.73 net bps/trade. |
| Targeted 31 bps best overall | 2026-04-01 to 2026-07-01 | -24.55% | n/a | 129 | 51/78 | 1.42 trades/day, +9.38 gross bps/trade, -6.13 net bps/trade. |
| Near-threshold diagnostic | 2026-04-01 to 2026-07-01 | -93.72% | n/a | 889 | not primary | Ended 6.28 USDT but only 9.76 trades/day, below the high-turnover filter. |

## Evidence

- Result summary: `labs/results/intraday-hourly-orb/targeted-31bps-20260707-v1/summary.json`
- Leaderboard: `labs/results/intraday-hourly-orb/targeted-31bps-20260707-v1/leaderboard.csv`
- Trades: `labs/results/intraday-hourly-orb/targeted-31bps-20260707-v1/trades.csv`
- Smoke summary: `labs/results/intraday-hourly-orb/smoke-20260707-v1/summary.json`
- Script: `scripts/backtest_intraday_hourly_orb.py`
- Comparison baseline: `labs/results/intraday-residual-reversal/three-month-20260707-v1/summary.json`

## Parameters And Assumptions

- Dataset/window: official Binance public Spot one-minute klines for BTC, ETH, SOL, XRP, BNB, DOGE, SHIB, ADA, AVAX, and TRX; 2026-04-01 inclusive to 2026-07-01 exclusive.
- Primary cost assumption: 31 bps round trip.
- Grid: opening range 5/10/15 minutes, breakout buffer 0/5/10 bps, range-volume ratio >=1/2/3, opening momentum >=0/10/20 bps, TP/SL/hold of 60/40/45, 80/40/45, and 100/50/60.
- Safety/compliance assumption: long/cash only; no shorting, leverage, derivatives, broker, credentials, or mainnet order path.

## Literature Checked

- Momentum and liquidity in cryptocurrencies: `https://arxiv.org/abs/1904.00890`
- Cryptocurrency intraday high-frequency trading patterns: `https://arxiv.org/abs/2009.04200`
- Transaction costs and trading volume: `https://arxiv.org/abs/1108.1167`

## What Worked

- The ORB family had positive gross edge in the best high-turnover row, unlike taker-flow momentum.
- Stricter momentum/volume filters preserved more capital and exposed the turnover/edge tradeoff clearly.

## What Failed

- At 31 bps, even the best high-turnover ORB row averaged -14.73 net bps/trade.
- Rows that preserved materially more capital fell to roughly 1-3 trades/day, not "lots of trades per day."
- The best high-turnover row did not beat the residual reversal benchmark on the same 10+ trades/day filter.

## Decision

Reject hourly ORB as a high-turnover winner on this consumed April-June 2026 interval. Keep the runner as a research artifact only.

## Next Action

- If revisiting ORB, require prospective validation and either lower executable costs or an explicit maker/microstructure model; do not tune this consumed window further.
