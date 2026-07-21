# Robust Regime-Rotation Concentration Lock

Status: completed consumed-data experiment; challenger rejected; operational `NO_TRADE`

Last updated: 2026-07-06

## Compact Summary

The corrected guard-12 monthly rotation baseline and one frozen 50%-per-pair, two-pair challenger
were replayed on 45 complete months of official Binance Spot daily data. At the primary 31-bps
cost, baseline led with +313.0139% net versus cap2's +250.2180%, so cap2 is rejected as an
absolute-return replacement. Cap2 materially improved drawdown, tail loss, Calmar, concentration,
and leave-one-month-out wealth. Baseline remains the historical profit leader, but its advantage
depends entirely on a 100%-DOGE November 2024 outlier. The data are consumed and neither profile is
deployable.

## Key Results

| Run | Period | Net return | Target-active months | Transactions | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Baseline, 21 bps | Oct 2022-Jun 2026 | +317.4169% | 15 / 45 | 19 | 8 / 13 | Final 417.4169 USDT; DD -48.3296% |
| Cap2, 21 bps | Same | +253.6051% | 15 / 45 | 21 | 9 / 12 | Final 353.6051 USDT; DD -38.5697% |
| Baseline, 31 bps | Same | +313.0139% | 15 / 45 | 19 | 8 / 13 | Final 413.0139 USDT; DD -48.3814% |
| Cap2, 31 bps | Same | +250.2180% | 15 / 45 | 21 | 9 / 12 | Final 350.2180 USDT; DD -38.6927% |
| Baseline, 51 bps | Same | +304.3378% | 15 / 45 | 19 | 8 / 13 | Final 404.3378 USDT; DD -48.4850% |
| Cap2, 51 bps | Same | +243.5348% | 15 / 45 | 21 | 9 / 12 | Final 343.5348 USDT; DD -38.9382% |

At 31 bps, baseline/cap2 CAGR was 45.9679%/39.6873%, Sharpe 0.9538/0.9172, Calmar
0.9501/1.0257, monthly CVaR20 -13.4583%/-9.5356%, and minimum leave-one-traded-month-out equity
158.5939/183.4042 USDT. First-half returns were +120.5428%/+93.4830%; second-half returns were
+87.2715%/+81.0071%.

## Evidence

- [Research report](../research/robust-regime-rotation-report-2026-07-05.md)
- [Canonical summary](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/summary.json)
- [Leaderboard](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/leaderboard.csv)
  and [scenario summary](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/scenario-summary.csv)
- [Candidate months](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/candidate-months.csv),
  [decisions](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/decisions.csv), and
  [monthly returns](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/monthly-returns.csv)
- [Daily equity](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/daily-equity.csv),
  [daily weights](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/daily-weights.csv),
  [validation](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/validation.json), and
  [provenance](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/provenance.json)
- Plots: [equity](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/equity-curves.png),
  [cost stress](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/cost-stress.png), and
  [concentration](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/capital-concentration.png)
- [Core strategy](../../src/quantbot/research/robust_regime_rotation.py),
  [runner](../../scripts/run_robust_regime_rotation.py), and
  [shared portfolio engine](../../src/quantbot/research/published_strategy_comparison.py)
- [Frozen configuration](../../config/robust-regime-rotation.research.yaml) and
  [ExecPlan 0057](../exec-plans/completed/0057-robust-regime-rotation-lock.md)

Campaign and focused verification commands:

```bash
.venv/bin/python scripts/run_robust_regime_rotation.py --validate-only
.venv/bin/python scripts/run_robust_regime_rotation.py --smoke 1
.venv/bin/python scripts/run_robust_regime_rotation.py
.venv/bin/python -m pytest -q -o addopts='' tests/unit/test_robust_regime_rotation.py tests/unit/test_robust_regime_rotation_runner.py tests/unit/test_published_strategy_comparison.py
```

The evidence output is immutable; the canonical generation command cannot overwrite the existing
v3 directory.

## Parameters And Assumptions

- Data: official public Binance Spot `1d`, ten frozen pairs, 1,857 rows per pair; scored
  `2022-10-01` through `2026-07-01` with the final open used only for liquidation.
- Baseline: 240 predeclared combinations of 30/45/60/90/120-day formation, top 1/2/3,
  -500/0/500/1,000-bps market gates, and 0/500/1,000/2,000-bps selected-momentum gates.
- Selector: trailing twelve completed months, 20-bps internal selection cost, explicit cash,
  stable tie-breaks, and fixed drawdown/loss/activity/complexity/concentration penalties.
- Challenger: reuse baseline horizon and gates; hold at most two individually qualifying positive-
  momentum pairs at 50% target weight each; leave unused capital in cash.
- Replay: next-open execution, drift-aware daily weights, exact one-way turnover, terminal
  liquidation, and unchanged target streams at 21/31/51 bps round trip.
- Safety/compliance: long-only, fully funded Spot research; no orders, leverage, shorting,
  derivatives, or yield. Universe status is `needs_scholar_review`.
- Evidence status: all observations through June 2026 are consumed; this is not promotion evidence.

## What Worked

- The canonical engine reproduced a profitable, abstention-heavy baseline at every tested cost and
  beat fixed60 top-one, equal-weight hold, and cash on historical terminal wealth.
- Cap2 respected the 50% target cap, cut maximum drawdown by 9.69 percentage points at 31 bps,
  improved Calmar and CVaR, lowered invested-exposure concentration from 0.2458 to 0.1960, and
  remained above starting wealth after removing any one traded month.
- Both halves and the 51-bps stress remained positive for both primary profiles.
- Point-in-time eligibility, source hashes, next-open chronology, turnover fees, drifted weights,
  and terminal liquidation are auditable in the canonical artifacts.

## What Failed

- Cap2 did not beat baseline at 31 bps: paired cap2-minus-baseline log return was -0.164925 and its
  one-sided 90% four-month moving-block lower bound was -0.738153. This alone fails the frozen
  challenger rule.
- Baseline's historical lead is not broad. November 2024 returned +160.4222% net for baseline
  versus +90.9541% for cap2 after baseline concentrated in DOGE. Removing that month leaves
  158.5939 USDT for baseline and 183.4042 USDT for cap2.
- The baseline's largest winning month supplies 67.48% of its total net log gain; cap2's share is
  still 51.61%. Fifteen target-active months cannot establish a stable success rate.
- A 50% target cap is not a continuous cap: cap2's strongest pair drifted to 70.14% between monthly
  rebalances.
- Daily candles and fixed cost scenarios do not model spread, impact, latency, or missed fills.

## Decision

Reject `guard12_cap2` as an absolute-return replacement. Retain `guard12_baseline` as the project's
historical profit leader and cap2 as a useful concentration-risk diagnostic, but promote neither.
Campaign status is `historical_challenger_rejected`; operational action remains `NO_TRADE`.

## Next Action

- Make no post-result target, threshold, stop, or rebalance repair on this consumed interval.
- If the family is studied prospectively, freeze the complete manifest before the epoch and
  evaluate once after at least 24 completed months and 12 traded months, capped at 36 months.
- Require scholar review and executable paper-friction evidence before any later promotion review.

## 2026-07-06 Literature Continuation And Validation-Only Check

User request: continue academic/professional search until finding something that works.

Finding: the strongest candidate already in the project is this slow monthly regime-momentum family,
not a post-minimum intraday ML policy. The external literature check favored trend/momentum and
cost-aware abstention over dip-picking:

- Time-series momentum and trend-following have broad academic/professional support across assets.
- Crypto-specific trend-following papers report positive walk-forward/out-of-sample results, while
  warning about volatility regimes, parameter sensitivity, and costs.
- A 2026 BTC walk-forward ML paper found naive sign trading fails after 10 bps costs; a cost-aware
  execution filter and XGBoost-style tabular model were descriptively strongest among XGBoost,
  LSTM, and iTransformer.
- Mean-reversion/dip-buying literature is cost-sensitive and less aligned with the repo's repeated
  intraday after-minimum failures.

Confirmation command:

```bash
.venv/bin/python scripts/run_robust_regime_rotation.py --validate-only
```

Result: validation-only passed. The runner loaded all ten frozen symbols with 1,857 daily rows each,
620 official public archive files, zero missing days, complete daily grid, valid OHLC, point-in-time
eligibility, terminal open present, and 45 scored months. The emitted status was
`VALID_OFFICIAL_ARCHIVES_NO_BACKTEST`; `research_only=true`, `trade_authorized=false`,
`deployment_ready=false`, `promotion_eligible=false`, and `operational_action=NO_TRADE`.

Decision: call this the current "historically works" research family: it is positive after 21/31/51
bps costs and beats equal-weight hold/no-trade on consumed history. Do not call it approved,
deployable, or income-generating. The next valid confirmation is prospective: freeze a manifest
before a new epoch, observe at least 24 completed months and 12 traded months, and evaluate once.
