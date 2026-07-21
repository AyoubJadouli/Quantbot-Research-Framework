# OverWiner Forced 30-Minute Cadence Screen

Date: 2026-07-03

Decision: the cadence is mechanically achievable but not fee-positive; operational `NO_TRADE`

## Outcome

Six frozen causal selectors each executed exactly one non-overlapping trade every 30 minutes over
July, September, and November 2025: 4,368 trades per policy, 48 trades on every one of 91 UTC
days. None was profitable after the included 21 bps round-trip cost.

The small GRU was least negative. It found about `+1.04 bps` mean gross movement before cost, but
paid 21 bps and finished at `-19.96 bps` mean net per trade. Sequential full-slot compounding lost
`99.9843%`. An additional 10 bps stress reduced its mean to `-29.96 bps`; its simultaneous
99.1667% daily-bootstrap lower bound was `-31.09 bps`.

| Causal policy | Gross mean before 21 bps | Net mean | Win rate | Full-slot compounded | Stressed LCB | Gate |
|---|---:|---:|---:|---:|---:|---|
| Small GRU argmax | +1.037 bps | -19.963 bps | 18.82% | -99.9843% | -31.089 bps | Fail |
| Fit-only constant | +0.234 bps | -20.766 bps | 22.05% | -99.9889% | -32.074 bps | Fail |
| 15m momentum | -0.232 bps | -21.232 bps | 17.74% | -99.9910% | -32.599 bps | Fail |
| 15m reversal | +0.955 bps | -20.045 bps | 19.25% | -99.9848% | -31.173 bps | Fail |
| 60m momentum | +0.982 bps | -20.018 bps | 18.66% | -99.9847% | -31.163 bps | Fail |
| 60m reversal | +0.970 bps | -20.030 bps | 19.23% | -99.9847% | -31.306 bps | Fail |

![Forced 30-minute cadence performance](../../labs/results/overwiner-cadence30/full-20260703-v1/plots/cadence30-performance.png)

The result is not marginal. Every policy had a negative base-cost mean and more than 93% maximum
drawdown in every month. The fee gap for the best selector was about 19.96 bps per trade before
the separate safety stress.

## Month-Level Result For The Best Selector

| Fold | Trades | Trades/day | Mean net | Win rate | Compounded | Maximum drawdown |
|---|---:|---:|---:|---:|---:|---:|
| July | 1,488 | 48 | -20.522 bps | 17.81% | -95.35% | 95.35% |
| September | 1,440 | 48 | -20.022 bps | 15.97% | -94.45% | 94.49% |
| November | 1,440 | 48 | -19.324 bps | 22.71% | -93.90% | 93.90% |

The small GRU met the pooled 35% symbol-concentration limit at 30.15%, although July alone was
53.29% DOGE. It failed all economic conditions: every stressed fold mean and compounded return,
every fold drawdown ceiling, the pooled stressed mean, and the bootstrap lower bound.

## Hindsight Ceiling

The eligible action set did contain historical opportunities. A non-causal oracle choosing the
best of ten pairs by 76 actions after seeing each outcome found a positive post-21-bps trade in
4,006 of 4,368 slots (`91.71%`) and averaged `+49.37 bps` net.

| Fold | Slots with any hindsight-positive result | Fraction | Oracle mean best net |
|---|---:|---:|---:|
| July | 1,377 / 1,488 | 92.54% | +55.23 bps |
| September | 1,302 / 1,440 | 90.42% | +45.15 bps |
| November | 1,327 / 1,440 | 92.15% | +47.53 bps |

This oracle searches 760 realized outcomes per slot and is not a strategy. The contrast shows that
the problem is predictability before entry, not the absence of hindsight winners. None of the
causal candle selectors captured more than about one gross basis point per trade.

## Architecture And Scheduling

```mermaid
flowchart LR
    X[Completed causal 1m features] --> G[Frozen small GRU]
    X --> R[15m / 60m momentum and reversal]
    F[Fit-only clipped target means] --> C[Constant and per-pair action choice]
    G --> S[Mask to 76 actions<br/>exit offset <= 29]
    R --> S
    C --> S
    S --> Q[One forced reservation<br/>every 30 minutes]
    Q --> T[4,368 sequential trades<br/>48 on every UTC day]
    P[Delayed next open to future close<br/>minus 21 bps once] --> E[Economic replay]
    T --> E
    E --> Z[Additional 10 bps stress<br/>bootstrap / drawdown / concentration]
    Z --> N[No policy passes<br/>NO_TRADE]
```

- Eligible action IDs were `1–17`, `29–44`, `57–71`, `85–98`, and `113–126`.
- Every selected exit occurred before the next 30-minute decision; no positions overlapped.
- Targets were computed only for the 76 eligible actions. The late-November runner never
  materialized ineligible 68-minute targets.
- The final decision was row 351330 and the latest target price was row 351359, below the hard
  December-exclusive ceiling 351360.
- The 21 bps cost was subtracted exactly once. The core applied only the separate +10 bps stress.
- Frozen Plan0051 checkpoints, scalers, and exact 4,096-position fit samples were replayed.
- December and January remained unopened.
- An independent reconstruction matched all 26,208 trade rows with zero policy, fold, slot,
  pair, action, timestamp, symbol, fee, stress, or return mismatches. All artifact and provenance
  hashes also matched.

## Interpretation

The requested frequency can be created only by overriding the model's cash decision. That changes
the trade count, not the information content. At 48 trades/day, the nominal 21 bps charge is
91,728 trade-bps across 4,368 entries; the best selector's gross movement was only 4,531.6 summed
bps before cost.

Therefore there is no honest candle-only policy in this screen that satisfies both one trade per
30 minutes and positive net benefit. Lowering a threshold, forcing another action, changing GRU
size, or allocating less capital can reduce reported loss size but cannot turn a negative
per-trade edge positive. A materially different attempt needs executable spread/depth/trade-flow
information and much lower realized costs, followed by a new prospective shadow period.

A final workspace audit found no recorded order-book/depth/trade-flow archive large enough for
that next test; only the order-book simulator runtime state is present. The existing L2 recorder
and dataset pipeline therefore need prospective history before another model result is possible.

## Evidence

- Summary: `labs/results/overwiner-cadence30/full-20260703-v1/summary.json`
- All 26,208 policy trades: `labs/results/overwiner-cadence30/full-20260703-v1/trades.csv`
- Figure: `labs/results/overwiner-cadence30/full-20260703-v1/plots/cadence30-performance.png`
- Core: `src/quantbot/ml/overwiner_cadence30.py`
- Runner: `scripts/evaluate_overwiner_cadence30.py`
- Plot generator: `scripts/generate_overwiner_cadence30_plot.py`
- Configuration: `config/overwiner-cadence30.research.yaml`
- ExecPlan: `docs/exec-plans/completed/0052-overwiner-forced-30minute-cadence.md`

This is post-hoc historical research only. It does not authorize paper, testnet, or mainnet
trading.
