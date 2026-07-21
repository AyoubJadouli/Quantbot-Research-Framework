# Intraday Residual Reversal Stat-Arb Diagnostic

Status: completed diagnostic; rejected; operational `NO_TRADE`

Last updated: 2026-07-07

## Compact Summary

Academic statistical-arbitrage and short-horizon reversal literature suggests many-trades-per-day
opportunity can exist in residual mean reversion, usually as a long/short or market-neutral book.
To keep the project spot-safe, a long-only adaptation was tested on the ten-pair Binance Spot
one-minute panel for April-June 2026: buy the most negative residual-z symbol versus an
equal-weight market factor, then exit to cash on mean reversion or timeout. The strategy created
high turnover, but no tested variant survived costs. The best 31-bps high-turnover row made 10.47
trades/day and reduced 100 USDT to 6.13 USDT. Reject this candle-only spot-safe adaptation.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Best high-turnover, 31 bps | Apr-Jun 2026 | 100.00 -> 6.13 USDT | N/A | 953 | 197 / 756 | 10.47 trades/day; -13.76 mean net bps |
| Best overall, 31 bps | Apr-Jun 2026 | 100.00 -> 68.32 USDT | N/A | 140 | 43 / 97 | Only 1.54 trades/day; -11.61 mean net bps |
| Best gross edge, 21 bps | Apr-Jun 2026 | 100.00 -> 78.60 USDT | N/A | 140 | 55 / 85 | +3.89 gross bps/trade, below fee floor |
| Smoke high-turnover, 31 bps | Apr-Jun 2026 | 100.00 -> 0.0022 USDT | N/A | 3,527 | 659 / 2,868 | 38.76 trades/day; fee drag dominates |

## Evidence

- Runner: `scripts/backtest_intraday_residual_reversal.py`
- Full summary: `labs/results/intraday-residual-reversal/three-month-20260707-v1/summary.json`
- Full leaderboard: `labs/results/intraday-residual-reversal/three-month-20260707-v1/leaderboard.csv`
- Full trades: `labs/results/intraday-residual-reversal/three-month-20260707-v1/trades.csv`
- Daily equity: `labs/results/intraday-residual-reversal/three-month-20260707-v1/daily-equity.csv`
- Smoke summary: `labs/results/intraday-residual-reversal/smoke-20260707-v1/summary.json`
- Literature pointers used for direction:
  - Avellaneda and Lee, "Statistical Arbitrage in the U.S. Equities Market"
  - Jegadeesh, "Evidence of Predictable Behavior of Security Returns"
  - Crypto pairs/statistical-arbitrage literature surveyed via academic web search on 2026-07-07

## Parameters And Assumptions

- Data: official Binance public Spot one-minute klines, ten symbols, 131,040 rows per symbol.
- Window: 2026-04-01 to 2026-07-01 exclusive.
- Strategy: compute each symbol's residual return versus equal-weight market return; enter long
  only when the lowest rolling residual z-score breaches `-entry_z`.
- Grid: lookbacks 15/30/60 minutes, entry z 1.5/2.0/2.5, max holds 15/30/60 minutes, exit z
  -0.25, market floor -25 bps, cooldown equal to lookback.
- Costs: 21, 31, and 51 bps round-trip scenarios; 31 bps is the primary high-turnover test.
- Safety/compliance: research-only, spot-only, fully funded, long/cash only. No short leg, no
  leverage, no broker, no credential, no order path.

## What Worked

- The approach easily generated many trades per day when thresholds were relaxed.
- The least-bad strict variant had a small positive gross mean of +3.89 bps/trade.
- The runner records reproducible artifacts and preserves official archive provenance.

## What Failed

- Gross edge was far below the fee floor. The best high-turnover 31-bps row averaged +1.75 gross
  bps and -13.76 net bps per trade.
- High turnover accelerated capital loss. Every 10+ trades/day row lost at least 93.87% at 31 bps.
- The best overall row avoided high turnover but still lost 31.68% at 31 bps.
- Removing the academic short leg likely removed the market-neutral structure that makes residual
  stat arb plausible.

## Decision

Reject the tested long-only candle-based residual reversal adaptation. Do not lower thresholds or
force more trades from this family on the same consumed April-June interval. Keep operational
action `NO_TRADE`.

## Next Action

- If revisiting academic high-frequency ideas, require prospective L2/order-book evidence and
  executable paper fill modeling before any model training.
- Do not add shorts, margin, derivatives, or mainnet order paths to imitate the academic long/short
  form.
