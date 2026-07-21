# OverWiner Iterative Buy Refiner Report

Date: 2026-07-05  
Status: `ITERATIVE_BUY_REFINER_UNPROFITABLE_OR_UNSUPPORTED`  
Operational action: `NO_TRADE`

## Result

The requested iterative false-positive refiner was implemented and tested above a freshly trained
two-epoch OverWiner entry/exit policy. It showed some diagnostic ranking signal and removed 98.81% of
the base policy's 31-bps false positives, but it did not find a fee-positive trade set. The fixed
January-June 2026 diagnostic accepted 783 of 52,623 base trades. Mean gross improved from -0.12 to
+5.18 bps/trade, still 15.82 bps below the frozen 21-bps round-trip cost. Starting equity fell from
100 to 28.60 USDT and every month lost.

The result is a post-hoc diagnostic because January-June had already been used by earlier project
experiments. November selected the hard-negative round, disjoint December selected the threshold,
and January-June changed neither. No result authorizes paper, testnet, or live orders.

![Refined versus base equity](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/refined-vs-base-equity.png)

The log-scale chart shows that abstention materially reduced damage relative to mandatory trading,
but did not create positive expectancy.

### Deterministic two-day pair view

![Accepted buys and sells over a deterministic two-day draw](../../labs/results/overwiner-buy-refiner-random-pair-chart-2d-20260705/refiner-accepted-pair-close-buy-sell-random-2d.png)

NumPy PCG64 seed `20260705` selected June 25-26 from the 50 complete two-day windows containing
at least five accepted trades across two symbols. The activity rule did not inspect PnL and was not
rerolled. This window contains 37 trades, 17 net wins at 21 bps, -12.44 mean net bps/trade, and
-455.39 compounded bps. It is activity-conditioned and not representative of the full period.

## Architecture

```mermaid
flowchart LR
    A[Ten synchronized 1m Spot pairs] --> B[49 causal features per pair]
    B --> C[Two-epoch base entry model]
    C --> D[40 pair and timeout scores]
    D --> E[Base argmax buy proposal]

    B --> F[Selected pair + cross-pair mean/std]
    D --> F
    E --> F
    F --> G[205-input MLP: 64 -> 32 -> 1]
    G --> H{Score >= frozen 0.70?}
    H -->|No| I[Cash for original base-trade interval]
    H -->|Yes| J[Preserve exact base buy, exit, and fill]
    J --> K[Two-epoch position-conditioned exit model]
    K --> L[Immutable accepted-trade ledger]

    M[Missing, stale, gapped, mismatched] --> N[NO_TRADE]
    I -. research replay only .-> N
    L -. no broker request .-> N
```

The base entry model has 8,612 parameters and selects one of 40 pair/timeout actions. The exit
model has 20,510 parameters. The 15,489-parameter refiner sees only entry-time information:
selected-pair features, cross-pair feature moments, all 40 base scores, selected pair/timeout
one-hots, and four score summaries. Its label is positive only when the exact completed base trade
remains positive after 31 bps. Future path or exit data never enter its input.

Rejected trades become cash for the exact interval occupied by the source trade. Accepted trades
retain their original pair, next-open buy, next-open sell, prices, timeout, and trade ID; the
refiner does not re-rank or reschedule later opportunities.

## Causal selection protocol

| Stage | Fit data | Evaluation data | Purpose |
|---|---|---|---|
| OOF base 1 | Through June 2025 with 61m purge | July 2025 | Refiner fit outcomes |
| OOF base 2 | Through August with purge | September 2025 | Refiner fit outcomes |
| OOF base 3 | Through October with purge | November 2025 | Select rounds 1-5 |
| Final base/refiner | Base through November; refiner on all OOF trades | December 2025 | Select threshold |
| Frozen diagnostic | No fitting | 2026-01-01 00:01 through 2026-06-30 23:00 UTC | One-time consumed score |

Every base fit and every refiner round used exactly two epochs. Each refiner round restarted from
the same initialization, so selected round 2 is a fresh two-epoch fit using round-1 weights rather
than four cumulative epochs. An in-sample training negative scored at least 0.50 doubled its next-round
sample multiplier, capped at 16. November and later outcomes never changed those weights. A
threshold required at least 30 trades across 15 UTC days.

Rounds 4 and 5 had no support-qualified November threshold and were ineligible. The first three
rounds were all unprofitable:

| Round | Best supported threshold | Trades / days | Robust precision | Wilson lower 95% | Mean net at 31 bps | Total log return |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.80 | 565 / 23 | 16.64% | 13.79% | -26.54 bps | -1.5058 |
| 2 | 0.75 | 133 / 15 | 24.81% | 18.25% | -24.91 bps | -0.3328 |
| 3 | 0.60 | 290 / 15 | 19.31% | 15.18% | -23.89 bps | -0.6961 |

Round 2 was frozen as the least-loss supported round, not as a profitable result. December then
selected threshold 0.70 with 106 trades on 22 days, 16.04% robust precision, a 10.26% Wilson lower
bound, -40.35 mean net bps, and -0.4303 total log return. Threshold 0.75 had higher raw precision
but only 18 trades on nine days and correctly failed support.

## Consumed January-June diagnostic

| Cost | Policy | Trades/day | Win rate | Gross mean | Net mean | Final 100 USDT | Intratrade drawdown |
|---:|---|---:|---:|---:|---:|---:|---:|
| 21 bps | Unrefined base | 290.80 | 10.27% | -0.12 bps | -21.12 bps | `4.18e-47` | -100.00% |
| 21 bps | Refined | 4.33 | 32.31% | +5.18 bps | -15.82 bps | 28.60 | -72.56% |
| 31 bps | Refined | 4.33 | 24.27% | +5.18 bps | -25.82 bps | 13.05 | -87.42% |
| 41 bps | Refined | 4.33 | 19.16% | +5.18 bps | -35.82 bps | 5.95 | -94.26% |

At the robust 31-bps label:

- base prevalence was 2,898 / 52,623 = 5.51%;
- the refiner accepted 783 / 52,623 = 1.49% of proposals;
- precision rose to 190 / 783 = 24.27%, a 4.41x lift;
- 49,132 / 49,725 false positives were removed = 98.81%; and
- only 190 / 2,898 true positives were retained = 6.56%.

Thus the filter also removed 93.44% of robust winners.

This is strong rejection, not sufficient selection. The accepted gross mean of +5.18 bps covered
only 24.7% of the 21-bps cost. Precision alone was also misleading because winning-trade frequency
did not account for loss magnitude.

| Month | Accepted trades | Gross mean | 21-bps log return | Compounded return |
|---|---:|---:|---:|---:|
| 2026-01 | 125 | +13.63 bps | -0.0952 | -9.08% |
| 2026-02 | 353 | +1.21 bps | -0.7044 | -50.56% |
| 2026-03 | 90 | +7.16 bps | -0.1255 | -11.79% |
| 2026-04 | 30 | -11.69 bps | -0.0988 | -9.41% |
| 2026-05 | 14 | +19.95 bps | -0.0015 | -0.15% |
| 2026-06 | 171 | +7.91 bps | -0.2264 | -20.26% |

The refined model was active on 106 days, exposed capital for 1.18% of valid minutes, and left
257,502 minutes in cash. AVAX represented 50.96% of accepted trades and 44.62% of accepted
capital-time, failing the 35% concentration gate.

## Predictability diagnosis

On the consumed candidate ledger, the refiner score had ROC AUC 0.6729 and average precision
0.1266 versus a 0.0551 robust-positive base rate. It therefore transferred some relative ranking
information. Its Brier score was 0.1280, worse than the 0.0520 constant-prevalence reference,
because class-balanced/hard-negative training did not produce calibrated probabilities. This does
not explain away the trading loss: monotone calibration cannot increase the +5.18-bps gross edge
of the already selected rows.

Accordingly, `0.70` is an uncalibrated raw-sigmoid score threshold, not a claimed 70% win
probability. Hard-negative discovery used in-sample predictions from the July/September training
ledger; it was training-only but not a second cross-fitted refiner layer.

All historical gates failed except minimum count and active days. November and December had no
profitable supported threshold; score return was negative at 21 and 31 bps; all six months lost;
drawdown exceeded 25%; and pair exposure exceeded 35%.

## Decision

Reject this binary precision-refiner policy. It is demonstrably better than mandatory trading but
not profitable, not calibrated as a probability model, and not promotable. Operational action
remains `NO_TRADE`.

Do not add more hard-negative rounds, tune the 0.70 threshold, or train on January-June. All current
candle history is consumed. The next defensible experiment requires a newly timestamped
prospective period. If pursued, predict the full distribution of exact policy net return and
downside magnitude—not only a profitable/not-profitable label—and calibrate the abstention score
on a disjoint block. Given the repeated candle-only failures, prospective executable order-book,
spread, and queue features are a stronger next data source than another architecture sweep.

## Artifacts and verification

- [Final summary](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/summary.json)
- [Scenario comparison](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/scenario-summary.csv)
- [November round frontier](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/november-round-frontier.csv)
- [December threshold frontier](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/december-threshold-frontier.csv)
- [Score candidates](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/score-candidates.csv)
  and [accepted trades](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/accepted-score-trades.csv)
- [Selection manifest](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/selection-manifest.json),
  [selection seal](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/selection-seal.json), and
  [irreversible score marker](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/consumed-score-opened.json)
- [Artifact manifest](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/artifact-manifest.json)
- [Model](../../src/quantbot/ml/overwiner_buy_refiner.py),
  [runner](../../scripts/refine_overwiner_forced_buys.py), and
  [config](../../config/overwiner-buy-refiner.research.yaml)

All 14 result artifacts and all ten frozen source/config/protocol hashes were rechecked with zero
mismatches. Focused tests passed 40/40; Ruff, strict MyPy, the architecture check, and secret scan
passed. Optional import-linter, Bandit, and pip-audit were not installed. The repository-wide suite
had one unrelated pre-existing UI E2E failure because
`data/klines/public_2y_top_halal_5m` is absent; every other collected test completed successfully.
The campaign remained research-only and added no broker or mainnet order path.
