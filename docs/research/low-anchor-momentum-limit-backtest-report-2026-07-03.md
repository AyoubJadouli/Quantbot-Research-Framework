# OverWiner Low-Anchor Momentum Limit Backtest

Date: 2026-07-03

Decision: no tested interpretation has positive expectancy; operational `NO_TRADE`

## Outcome

The requested rule was replayed once over the complete April 2025 through June 2026 local
Binance Spot archive for ten pairs at one-minute resolution. A candidate pair had to have a
strictly positive trailing two-hour return above 0.5%. The strongest eligible pair received one
global-capital-slot limit attempt based on its completed trailing one-hour low.

None of the five predeclared interpretations passed. Every profile had negative gross expectancy
before the 21-bps fee, negative net expectancy after the fee, zero positive stressed months out of
15, zero positive five-month blocks out of three, and a drawdown far beyond the 10% ceiling.

There is therefore no “winner.” Two rankings are useful only diagnostically:

- `below_low_fixed_3h` lost the least compounded capital: **-94.31%** after 21 bps, or 5.69% of
  starting capital retained. It traded only 2.87 times/day and still lost -21.41 bps/trade.
- `above_low_fixed_3m` had the least-negative mean at **-21.33 bps/trade**, but made 10,742 trades
  and compounded to effectively -100%. Its gross mean was already -0.33 bps before fees.

The causal dynamic trail modestly improved the primary fixed three-hour mean from -22.65 to
-21.82 net bps/trade. It did not make the rule profitable.

![Low-anchor momentum descriptive backtest](../../labs/results/low-anchor-momentum/full-20260703-v1/plots/low-anchor-momentum-backtest.png)

## Frozen Profile Results

| Profile | Attempts | Fills | Fills/day | Fill rate | Gross mean | Net mean (21 bps) | Net win rate | Net compounded | +10-bps stress | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Above-low fixed, 3h | 11,586 | 3,355 | 7.36 | 28.96% | -1.648 bps | -22.648 bps | 69.60% | -99.9562% | -99.9985% | Fail |
| Above-low dynamic trail, 3h | 11,039 | 3,151 | 6.91 | 28.54% | -0.821 bps | -21.821 bps | 65.76% | -99.9109% | -99.9962% | Fail |
| Above-low fixed, 3m | 21,408 | 10,742 | 23.56 | 50.18% | -0.332 bps | -21.332 bps | 7.57% | ~-100.0000% | ~-100.0000% | Fail |
| Below-low fixed, 3h | 13,860 | 1,307 | 2.87 | 9.43% | -0.414 bps | -21.414 bps | 76.43% | -94.3054% | -98.4644% | Fail |
| Above-low trade-through, 3h | 11,524 | 3,282 | 7.20 | 28.48% | -2.653 bps | -23.653 bps | 68.71% | -99.9628% | -99.9986% | Fail |

All returns use sequential full-slot compounding with no overlapping positions. “Net win rate” is
the fraction of completed trades positive after the 21-bps charge. The additional 10-bps column
is a separate stress, not a replacement for the base cost.

The most active interpretation averaged 23.56 fills/day, about one fill every 61 calendar
minutes—not the earlier desired one trade per 30 minutes. It had between 5 and 52 fills on an
individual UTC day and a median of 23.

## Why High Win Rates Still Lost

The three-hour variants often reached the +40-bps gross target, which becomes +19 bps after the
21-bps charge. Their unresolved positions, however, were sold at the 180-minute close and had much
larger losses.

| Profile | Profit/trail exits | Timeouts | Mean gross timeout | Gross sum | 21-bps charges | Net sum |
|---|---:|---:|---:|---:|---:|---:|
| Above-low fixed, 3h | 2,301 | 1,054 | -92.57 bps | -5,528.88 bps | 70,455 bps | -75,983.88 bps |
| Dynamic trail, 3h | 2,024 | 1,127 | -88.05 bps | -2,585.72 bps | 66,171 bps | -68,756.72 bps |
| Above-low fixed, 3m | 297 | 10,445 | -1.48 bps | -3,568.25 bps | 225,582 bps | -229,150.25 bps |
| Below-low fixed, 3h | 995 | 312 | -129.30 bps | -540.99 bps | 27,447 bps | -27,987.99 bps |
| Trade-through fixed, 3h | 2,221 | 1,061 | -91.94 bps | -8,707.11 bps | 68,922 bps | -77,629.11 bps |

The fee is not the only problem: gross sums were negative for every profile. The fee then widened
an already negative edge. A high target-hit percentage is therefore not equivalent to positive
expectancy.

## Month Stability Of The Least-Loss Profile

The below-low three-hour sensitivity had one positive base-cost month, May 2025, but the separate
10-bps stress made that month negative too. All other base months were negative.

| Exit month | Trades | Base compounded | Stressed compounded |
|---|---:|---:|---:|
| 2025-04 | 93 | -19.70% | -26.85% |
| 2025-05 | 114 | +1.73% | -9.23% |
| 2025-06 | 70 | -26.23% | -31.24% |
| 2025-07 | 100 | -7.44% | -16.26% |
| 2025-08 | 123 | -3.24% | -14.45% |
| 2025-09 | 85 | -23.20% | -29.48% |
| 2025-10 | 101 | -28.15% | -35.08% |
| 2025-11 | 109 | -35.16% | -41.89% |
| 2025-12 | 59 | -18.30% | -23.00% |
| 2026-01 | 75 | -27.19% | -32.48% |
| 2026-02 | 87 | -11.42% | -18.81% |
| 2026-03 | 77 | -17.64% | -23.76% |
| 2026-04 | 61 | -13.02% | -18.18% |
| 2026-05 | 59 | -9.84% | -15.01% |
| 2026-06 | 94 | -13.34% | -21.13% |

Its family-wise 99% bootstrap lower bound was `-0.01180711` mean stressed daily log growth,
approximately -1.17% per day in return terms. The lower bound was negative for every profile.

## Exact Interpretation

The wording “0.2% of the lowest price” and “wait 3” was ambiguous, so no interpretation was chosen
after observing results. The primary rule and four sensitivities were declared first:

1. At completed minute `t`, compute `close[t] / open[t-119] - 1` for all ten pairs.
2. Require a strict result above +0.5%, select the largest, and break ties by pair order.
3. Compute `min(low[t-59:t+1])`; the primary buy limit is that low multiplied by `1.002`.
4. Activate the order only on `t+1` through `t+30`. An open below the buy limit fills at the open;
   otherwise a low touch fills at the limit. Unfilled attempts expire at the close of `t+30`.
5. After a fill, prohibit an exit in the fill bar. Test a +40-bps gross target and timeout at
   `f+179` for three hours; test `f+2` as the three-minute wording sensitivity.
6. The dynamic comparison arms only after a completed close at or above the target and applies a
   non-widening 20-bps trail from the following bar. Adverse gaps fill at the gap open.
7. Deduct 21 bps once per completed round trip, then calculate a separate +10-bps stress.
8. Use one global capital slot. A pending order or position blocks every other pair.

The one-basis-point trade-through profile tested whether simple touches were too optimistic. It
performed worse, not better.

## Research Architecture

```mermaid
flowchart LR
    A[450 local Binance Spot ZIPs<br/>10 pairs, 1m OHLC] --> V[Exact UTC grid and OHLC validation]
    V --> C[Completed close t<br/>120m return and 60m low]
    C --> S{Best pair return<br/>> 0.5%?}
    S -- No --> N[Advance one completed minute]
    S -- Yes --> L[One global buy limit<br/>active t+1 through t+30]
    L --> U{Filled?}
    U -- No --> X[Cancel at close t+30<br/>same close may resignal]
    U -- Yes --> F[Freeze fill price<br/>target = fill x 1.004]
    F --> P[Fixed 3h / fixed 3m<br/>or close-armed dynamic trail]
    P --> E[Exit-bar attribution<br/>no same-bar entry and exit]
    E --> R[Gross return - 21 bps<br/>plus separate 10-bps stress]
    R --> G[Sequential equity, drawdown,<br/>months, blocks, daily bootstrap]
    G --> Z[All five gates fail<br/>operational NO_TRADE]
```

Strategies remain pure research logic and emit no broker-native request. This work added no
mainnet, testnet, or paper order path.

## Validation And Independent Audit

- Inputs: 450 official local archive ZIPs; 701,280 synchronized rows from 2025-03-01 through
  2026-06-30. March supplies history; trades begin 2025-04-01.
- Evidence window: 456 UTC days and exactly 15 exit-bar months through 2026-06.
- Output: 69,417 attempts and 21,837 completed profile trades.
- Static verification: 32 core/runner focused tests plus two plot tests, Ruff, strict mypy, and the
  architecture check passed before final documentation.
- Repository suite: 422 tests passed. One unrelated UI test could not load the absent
  `data/klines/public_2y_top_halal_5m` fixture; no low-anchor test failed. The secret scan passed.
- Independent mechanics replay rebuilt all signals, anchors, orders, fills, exits, trails, fees,
  and state transitions directly from the OHLC archive. It matched all attempts and trades with
  zero mismatches.
- Independent statistics replay checked source/config/archive/artifact hashes, compounding,
  drawdown, 2,280 daily rows, 75 monthly rows, the 456-day bootstrap, all three blocks, and all gate
  reasons with zero actual mismatches.

All five profiles passed the minimum trade-count and maximum 40% pair-concentration conditions.
All five failed the same six economic/stability conditions: base and stressed compounding,
bootstrap lower bound, positive-month count, positive-block count, and maximum drawdown.

## Limits

- One-minute OHLC can show that a price level occurred, but not queue position or exact intrabar
  ordering. Touch fills are optimistic; the trade-through sensitivity partially probes this.
- No spread, depth, latency, partial-fill, or notional/tick-size model is present beyond the frozen
  21-bps round-trip charge and +10-bps stress.
- This complete 15-month interval is now consumed descriptive evidence, not a holdout.
- The ten-pair research universe is not a current scholarly halal-screening approval. Operational
  compliance remains fail-closed and no trade is authorized.

## Evidence And Commands

- Summary: `labs/results/low-anchor-momentum/full-20260703-v1/summary.json`
- Attempts: `labs/results/low-anchor-momentum/full-20260703-v1/attempts.csv`
- Trades: `labs/results/low-anchor-momentum/full-20260703-v1/trades.csv`
- Daily/monthly/profile tables: `labs/results/low-anchor-momentum/full-20260703-v1/`
- Plot: `labs/results/low-anchor-momentum/full-20260703-v1/plots/low-anchor-momentum-backtest.png`
- Core: `src/quantbot/research/low_anchor_momentum.py`
- Runner: `scripts/backtest_low_anchor_momentum.py`
- Plot generator: `scripts/generate_low_anchor_momentum_plot.py`
- Frozen config: `config/low-anchor-momentum.research.yaml`
- Completed plan: `docs/exec-plans/completed/0053-low-anchor-momentum-limit-backtest.md`

```bash
.venv/bin/python scripts/backtest_low_anchor_momentum.py --validate-only
.venv/bin/python scripts/backtest_low_anchor_momentum.py --smoke-days 1 \
  --out labs/results/low-anchor-momentum/smoke-20260703-v1
.venv/bin/python scripts/backtest_low_anchor_momentum.py \
  --out labs/results/low-anchor-momentum/full-20260703-v1
.venv/bin/python scripts/generate_low_anchor_momentum_plot.py
```

## Decision

Reject the unchanged low-anchor/momentum family on this consumed interval and retain `NO_TRADE`.
Do not choose an intermediate offset, target, timeout, or stop from these results. A new variant
would need a predeclared downside exit and executable microstructure assumptions, followed by a
fresh prospective paper period. The dynamic trail tested here is not evidence that historical
losses can be repaired by further tuning.
