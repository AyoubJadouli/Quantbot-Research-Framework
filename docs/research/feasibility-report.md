# Feasibility Report

Access date: 2026-06-20.

## Executive summary

Verdict: `CONDITIONAL_GO` for a research and paper-trading platform. `NO_GO` for claims of fast passive income or live deployment.

The technically defensible P0 architecture is not high-frequency scalping. It is an offline-first platform that tests a selective, abstention-heavy volatility-breakout strategy and a tabular meta-label model against a no-trade benchmark after conservative fees and frictions. If net edge does not survive conservative assumptions, the platform should remain research-only.

No trading system can guarantee income or prevent all losses. Short-interval trading is highly sensitive to fees, spread, latency, queue position, adverse selection, missed fills, and regime change. Testnet behavior and historical backtests do not prove future live profitability.

## Source-quality methodology

Priority order: official Binance documentation; peer-reviewed or primary preprint research; official Islamic-finance standards/resolution pages; official software documentation; secondary sources only where primary source was unavailable.

## Economics

- Binance Spot regular-user public fee display shows 0.100% maker / 0.100% taker. Account-specific and symbol-specific commissions are queryable through account endpoints.
- P0 uses a conservative fee floor of 10 bps per side and never allows a discount to silently convert a no-go into go.
- A round trip should assume two-sided fees plus spread, slippage, latency, adverse selection, missed fills, rounding, dust, rejection, and safety margin.
- Very high turnover creates fee drag that can dominate plausible edge.
- Small account size worsens diversification, minimum notional, dust, inventory, and concentration constraints.

## Exchange mechanics

P0 models order filters, precision, minimum notional, commission asset, self-trade prevention flags, timeout/unknown execution, rate-limit awareness, WebSocket reconnect, sequence gaps, and reconciliation. `-1007` timeout and `-1006` unexpected response mean execution status is unknown until reconciled.

Historical data available from Binance includes klines, aggregate trades, trades, ticker/book ticker, and depth snapshots. True passive fill modeling requires prospective L2 diff-depth plus order/fill records; candle data cannot support queue-position claims.

## Bot-family comparison

See `bot-family-comparison.md`. The only P0-suitable primary strategy is a selective volatility-breakout baseline with optional cost-aware meta-labeling. No-trade is the mandatory benchmark.

## ML evidence review

ML may add value only if the target is tradeable net edge or a meta-label, not simple next-price direction. Validation must include chronological holdout, purging, embargoing, walk-forward folds, calibration, confidence abstention, drift checks, and multiple-testing accounting.

## LLM evidence review

LLM-directed trading is rejected. The least dangerous useful role is slow, shadow-only supervision: summarize sanitized logs, annotate regimes, recommend pause/halt/human review, and never place, size, cancel, resume, loosen risk, or alter compliance.

## Halal position matrix

This project does not issue a fatwa. It represents three configurable positions:

| Position | Software mode | Consequence |
|---|---|---|
| Strict/prohibitive | `strict_block_all_crypto` | All proposals denied |
| Conditional permissibility | `conditional_allowlist` | Only explicitly screened assets, spot-only, fully funded, no borrowing/yield/derivatives/manipulation |
| Research-only | `research_only_no_orders` | All orders denied; analysis only |

The system fails closed when screening is missing, stale, or expired.

## Recommended architecture

Ports-and-adapters with immutable approval path, Decimal accounting, SQLite audit ledger, deterministic replay, conservative cost model, risk and compliance gates, shadow-only LLM, and no mainnet order path.

## Final verdict

`CONDITIONAL_GO`: build and use the MVP for research, replay, backtesting, paper simulation, and evidence collection. Live trading remains blocked.
