# Published Strategy Three-Month Comparison

Date: 2026-07-03

Status: completed descriptive backtest; no active strategy supported; operational `NO_TRADE`

## Executive Conclusion

Nine frozen long/cash portfolios were compared over the same ten Binance Spot pairs from
2026-04-01 through 2026-06-30, with next-open execution and 21 bps per completed round trip.
No active strategy had positive gross or net compounded return. The best active result was the
spot-capped Donchian ensemble at **-1.8845% net**, but it averaged only 10.14% exposure and had a
negative gross return before costs. The CTREND top-one net-edge variant made no trades and matched
cash at 0%; this preserved capital but is abstention, not evidence of profitable predictions.

The period is previously consumed and contains only 91 daily returns, 14 weekly CTREND decisions,
and three economically effective monthly allocations. It cannot establish a reliable success rate
or disprove the cited long-history research. It does show that none of these frozen adaptations
earned a positive return in this particular ten-pair, April-June 2026 test.

## Frozen Experiment

- Pairs: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.
- Source: 520 official Binance public Spot daily archive files, 669 contiguous rows per pair from
  2024-09-01 through the terminal 2026-07-01 open.
- Signals: completed daily candles only; allocation changes execute at the next UTC open.
- Accounting: 100 USDT, fully funded Spot, nonnegative weights, maximum 100% gross exposure,
  drift-aware holdings, no cash yield, and terminal liquidation.
- Path diagnostics (volatility, Sharpe, positive-day rate, and monthly counts) use the 91 scored
  open-to-open rows and exclude the separate terminal fee-only row. Compounded return, fees, and
  drawdown include terminal liquidation. This changes no ranking or positive-month count.
- Costs: 10.5 bps per traded side, giving 21 bps per unchanged-notional round trip. Frozen stress
  replays use 31 and 51 bps without changing signals.
- CTREND history: exact 28 published technical indicators, cross-sectional ranks, 52 fully known
  weekly training cross-sections, pooled elastic net with `l1_ratio=0.5`, and corrected-AIC alpha
  choice. This is a ten-pair equal-weight adaptation, not the paper's market-cap-weighted
  CS-C-ENet replication.
- Donchian: 5/10/20/30/60/90/150/250/360-day close channels, delayed nondecreasing midpoint
  stops, 90-day volatility scaling, no leverage, ten equal sleeves, and a 20% volatility resize
  threshold.
- Monthly trend: 12-month sign and 1/3/12-month sign blend, inverse-volatility allocation, 25%
  per-pair cap, and cash residual.

## Base-Cost Results

| Rank | Strategy | Final USDT | Net return | Gross return | Max drawdown | Avg exposure | Positive active days | Positive months | Transaction events |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | CTREND top-one net gate | 100.0000 | 0.0000% | 0.0000% | 0.0000% | 0.00% | N/A | 0 / 3 | 0 |
| 1 | Cash / no-trade | 100.0000 | 0.0000% | 0.0000% | 0.0000% | 0.00% | N/A | 0 / 3 | 0 |
| 3 | Donchian ensemble | 98.1155 | -1.8845% | -1.6776% | -2.7943% | 10.14% | 46.59% | 0 / 3 | 75 |
| 4 | 30-day regime top-one | 97.8816 | -2.1184% | -1.7061% | -13.7635% | 67.03% | 44.26% | 1 / 3 | 3 |
| 5 | 12-month trend long/cash | 97.2710 | -2.7290% | -2.5887% | -9.2989% | 61.87% | 50.55% | 2 / 3 | 4 |
| 6 | 1/3/12 trend blend | 93.4740 | -6.5260% | -6.3821% | -11.7573% | 49.13% | 49.45% | 1 / 3 | 4 |
| 7 | BTC buy-and-hold | 85.6734 | -14.3266% | -14.1464% | -28.7640% | 100.00% | 47.25% | 1 / 3 | 2 |
| 8 | CTREND top-two | 79.9467 | -20.0533% | -19.8752% | -31.2832% | 100.00% | 46.15% | 1 / 3 | 15 |
| 9 | Equal-weight buy-and-hold | 79.5921 | -20.4079% | -20.2405% | -30.2787% | 100.00% | 45.05% | 1 / 3 | 2 |

`Transaction events` counts portfolio opens with nonzero turnover, including initial allocation and
terminal liquidation. It is not a trade-level win count. These multi-asset strategies have different
holding and rebalance structures, so positive active-day and positive-month rates are reported instead
of presenting a misleading common “win rate.”

The decisions artifact also contains June 30 month-end signals whose nominal execution time is the
exclusive-end July 1 open. They are explicitly marked `terminal_suppressed=true`: liquidation wins,
and those rows did not create positions or returns in this backtest.

## Transaction-Cost Stress

| Strategy | 21 bps | 31 bps | 51 bps |
|---|---:|---:|---:|
| CTREND top-one net gate | 0.0000% | 0.0000% | 0.0000% |
| Cash / no-trade | 0.0000% | 0.0000% | 0.0000% |
| Donchian ensemble | -1.8845% | -1.9829% | -2.1794% |
| 30-day regime top-one | -2.1184% | -2.3144% | -2.7055% |
| 12-month trend long/cash | -2.7290% | -2.7958% | -2.9293% |
| 1/3/12 trend blend | -6.5260% | -6.5945% | -6.7313% |
| BTC buy-and-hold | -14.3266% | -14.4123% | -14.5837% |
| CTREND top-two | -20.0533% | -20.1380% | -20.3073% |
| Equal-weight buy-and-hold | -20.4079% | -20.4875% | -20.6467% |

Every active strategy was already negative before fees, so transaction costs did not cause the
fundamental failure in this window. Stress costs only made each active result worse.

## Monthly Path

| Strategy | April | May | June |
|---|---:|---:|---:|
| CTREND top-one net gate | 0.00% | 0.00% | 0.00% |
| Donchian ensemble | -0.35% | -0.28% | -1.26% |
| 30-day regime top-one | +4.14% | -5.91% | -0.11% |
| 12-month trend long/cash | +2.30% | +3.79% | -8.34% |
| 1/3/12 trend blend | +2.81% | -0.73% | -8.37% |
| BTC buy-and-hold | +11.69% | -3.50% | -20.43% |
| CTREND top-two | +9.39% | -7.35% | -21.04% |
| Equal-weight buy-and-hold | +4.78% | -1.90% | -22.49% |

The slow strategies reduced June's damage by moving partly or entirely to cash, but none converted
that protection into a positive full-period result.

### Cadence does not meet the earlier 30-minute requirement

These published strategies are daily, weekly, or monthly systems. Even Donchian, the most active,
had 75 portfolio turnover dates and 367 underlying horizon state changes across 91 days; those are
not completed trades and are far below one trade per 30 minutes. The other active strategies had
two to 15 turnover events. Therefore no candidate here satisfies both the earlier cadence request
and positive net expectancy. A separate forced 48-trades/day experiment is recorded in
`docs/experiences/overwiner-forced-30minute-cadence-2026-07-03.md`; all six forced policies were
negative after costs.

## Important Interpretation

### CTREND did not transfer as a predictive ten-pair model

Corrected AIC selected `alpha=0.01` on all 14 decisions and every fitted model had zero nonzero
feature coefficients. Consequently, all cross-sectional forecasts were tied at a negative intercept.
The forced top-two rule resolved the tie by stable universe order and therefore held BTC/ETH; its
result is not evidence that the 28-feature model identified those pairs. The net-edge gate rejected
every forecast, preserving cash exactly as designed.

This is evidence against this narrow pooled-elastic-net adaptation on these ten pairs and this period,
not a faithful rejection of the published CTREND study. The paper used thousands of coins,
market-cap weighting, and CS-C-ENet forecast combination. See the
[peer-reviewed CTREND paper](https://doi.org/10.1017/S0022109024000747).

### Donchian was the least-loss active strategy because exposure was small

The Donchian portfolio lost 1.88% net with only 10.14% average and 29.29% maximum exposure. It
recorded 367 underlying horizon entry/exit actions and 75 portfolio turnover events. About 50.1% of
its cumulative risky exposure came from TRX. Its gross result and all three monthly returns were
negative, so it does not qualify for prospective promotion despite materially protecting capital
relative to full buy-and-hold. The source design is described in
[Catching Crypto Trends](https://concretumgroup.com/wp-content/uploads/2026/02/Catching-Crypto-Trends.pdf).

### Monthly trend protected capital but provided too little evidence

The 12-month version was positive in April and May, then lost 8.34% in June and finished -2.73%.
Only three monthly allocations were economically effective. This is far too little to estimate a
dependable success rate.
The general time-series-momentum basis is documented by
[Moskowitz, Ooi, and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/TimeSeriesMomentum.pdf),
but their diversified futures evidence cannot be transferred directly to ten correlated long-only
crypto pairs.

## Research Architecture

```mermaid
flowchart LR
    A[Official Binance public 1d ZIPs] --> B[SHA-256 and daily OHLC validation]
    B --> C[Aligned ten-pair daily panel]
    C --> D1[CTREND 28 features and rolling 52-week fit]
    C --> D2[Donchian nine-horizon state machines]
    C --> D3[Monthly trend and regime signals]
    C --> D4[Buy/hold and cash benchmarks]
    D1 --> E[Long/cash target weights]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F[Next-open drift-aware portfolio engine]
    F --> G1[21 bps base]
    F --> G2[31 bps stress]
    F --> G3[51 bps stress]
    G1 --> H[CSV, JSON, hashes, and plots]
    G2 --> H
    G3 --> H
    H --> I[Research decision: NO_TRADE]
```

The research module has no broker, authenticated exchange, credential, testnet-order, or mainnet-order
path. All assets remain mechanically pre-screened and require scholar review.

## Evidence

- Summary: `labs/results/published-strategy-comparison/three-month-20260703-v1/summary.json`
- Artifact hashes: `labs/results/published-strategy-comparison/three-month-20260703-v1/artifact-hashes.json`
- Leaderboard: `labs/results/published-strategy-comparison/three-month-20260703-v1/leaderboard.csv`
- Cost scenarios: `labs/results/published-strategy-comparison/three-month-20260703-v1/scenario-summary.csv`
- Daily marked equity: `labs/results/published-strategy-comparison/three-month-20260703-v1/daily-equity.csv`
- Daily weights: `labs/results/published-strategy-comparison/three-month-20260703-v1/daily-weights.csv`
- Decisions: `labs/results/published-strategy-comparison/three-month-20260703-v1/decisions.csv`
- Provenance: `labs/results/published-strategy-comparison/three-month-20260703-v1/provenance.json`
- Equity plot: `labs/results/published-strategy-comparison/three-month-20260703-v1/equity-curves.png`
- Cost plot: `labs/results/published-strategy-comparison/three-month-20260703-v1/cost-stress.png`
- Frozen configuration: `config/published-strategy-comparison.research.yaml`
- Runner: `scripts/backtest_published_strategies.py`
- Core: `src/quantbot/research/published_strategy_comparison.py`
- ExecPlan: `docs/exec-plans/completed/0055-published-strategy-three-month-comparison.md`

## Verification

- Three independent read-only audits rehashed all 520 official archive files and reconciled all 27
  strategy/cost paths, daily weights, turnover, fees, terminal liquidation, and summary metrics.
- The corrected run includes the June 29 CTREND decision and every fit uses exactly 52 strictly
  prior labeled weeks. A regression test protects this validation boundary.
- A clean alternate-root rerun reproduced all material artifacts byte-for-byte; summary path strings
  are intentionally output-root dependent. Canonical artifact-manifest SHA-256:
  `c22a2d971cfb409ea3a26ae31383237503270f3fa235c416b20ee084a8cbe43a`.
- Focused tests pass 11/11; Ruff, strict mypy, and the architecture check pass. The broader suite's
  sole failure is an unrelated UI smoke test requiring absent local 5-minute candle fixtures.

## Decision

Keep operational `NO_TRADE`. None of the active published-strategy adaptations passed even a
positive gross-return gate. Retain the net-edge abstention principle and Donchian as a low-exposure
research benchmark, but do not promote either. Any next test should be pre-registered on a genuinely
unseen prospective period or a substantially longer multi-cycle history; this consumed three-month
window must not be used to tune thresholds, horizons, feature penalties, or pair ordering.
