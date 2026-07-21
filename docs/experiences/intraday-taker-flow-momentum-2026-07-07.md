# Intraday Taker-Flow Momentum

Status: rejected

Last updated: 2026-07-07

## Compact Summary

Tested an academic order-flow direction using public Binance Spot one-minute candles: long the symbol with the strongest taker-buy quote-volume share, volume shock, and short positive momentum, then exit to cash. The stricter 31-bps targeted sweep made many trades, but every high-turnover row lost nearly all capital. Operational action remains `NO_TRADE`.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Targeted 31 bps | 2026-04-01 to 2026-07-01 | -97.32% best high-turnover | n/a | 1,083 | 282/801 | Best >=10/day row ended 2.68 USDT from 100 at 11.90 trades/day. |
| Targeted 31 bps best overall | 2026-04-01 to 2026-07-01 | -94.27% | n/a | 858 | 220/638 | Ended 5.73 USDT but traded only 9.43/day, below the high-turnover filter. |
| Loose smoke | 2026-04-01 to 2026-07-01 | effectively -100% | n/a | 13,649 | 1,599/12,050 | 149.99 trades/day, mean net -16.06 bps/trade. |

## Evidence

- Result summary: `labs/results/intraday-taker-flow-momentum/targeted-31bps-20260707-v1/summary.json`
- Leaderboard: `labs/results/intraday-taker-flow-momentum/targeted-31bps-20260707-v1/leaderboard.csv`
- Trades: `labs/results/intraday-taker-flow-momentum/targeted-31bps-20260707-v1/trades.csv`
- Smoke summary: `labs/results/intraday-taker-flow-momentum/smoke-20260707-v1/summary.json`
- Script: `scripts/backtest_intraday_taker_flow_momentum.py`
- Related rejected baseline: `docs/experiences/intraday-residual-reversal-stat-arb-2026-07-07.md`

## Parameters And Assumptions

- Dataset/window: official Binance public Spot one-minute klines for BTC, ETH, SOL, XRP, BNB, DOGE, SHIB, ADA, AVAX, and TRX; 2026-04-01 inclusive to 2026-07-01 exclusive.
- Primary cost assumption: 31 bps round trip.
- Targeted grid: lookback 10/15 minutes, taker-buy share >=0.64/0.68/0.72, volume ratio >=2/3/5, momentum >=10/20 bps, TP/SL 40/40 bps, cooldown equal to lookback.
- Safety/compliance assumption: long/cash only; no shorting, leverage, derivatives, broker, credentials, or mainnet order path.

## Literature Checked

- Multi-level order-flow imbalance: `https://arxiv.org/abs/1907.06230`
- Short-term predictability of returns in order-book markets: `https://arxiv.org/abs/2211.13777`
- Cryptocurrency intraday trading patterns: `https://arxiv.org/abs/2009.04200`
- Order-flow and limit-order-book resiliency: `https://arxiv.org/abs/1708.02715`

## What Worked

- Stricter volume and imbalance filters reduced the loss rate versus loose taker-flow settings.
- The runner now supports `--preset targeted` and `--costs 31` for focused fee-regime sweeps.

## What Failed

- The best high-turnover 31-bps row averaged -17.87 net bps/trade.
- The best overall row still lost 94.27% and failed the 10 trades/day requirement.
- Candle-level taker-flow is too coarse to capture the academic order-flow edge after fees.

## Decision

Reject this Binance-candle taker-flow momentum adaptation on the consumed April-June 2026 interval. Do not repair it by loosening thresholds or forcing more turnover.

## Next Action

- Use prospective executable microstructure data if revisiting order-flow; do not treat one-minute taker quote share as enough evidence for a live/paper promotion.
