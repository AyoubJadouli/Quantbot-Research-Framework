# OverWiner Forced 30-Minute Cadence

Status: no fee-positive policy; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

Six frozen causal selectors were forced to place exactly one non-overlapping trade every 30
minutes over 91 pre-December days. All achieved exactly 48 trades/day, but every selector lost
about 20 bps per trade after the included 21 bps fee. The small GRU was least negative at -19.96
bps/trade; forced full-slot compounding lost 99.9843%. Frequency is mechanically possible but not
economically supported.

## Key Results

| Policy | Trades | Mean net21 | Gross mean | Win rate | Compounded | Result |
|---|---:|---:|---:|---:|---:|---|
| Small GRU | 4,368 | -19.963 bps | +1.037 bps | 18.82% | -99.9843% | Reject |
| Fit constant | 4,368 | -20.766 bps | +0.234 bps | 22.05% | -99.9889% | Reject |
| 15m momentum | 4,368 | -21.232 bps | -0.232 bps | 17.74% | -99.9910% | Reject |
| 15m reversal | 4,368 | -20.045 bps | +0.955 bps | 19.25% | -99.9848% | Reject |
| 60m momentum | 4,368 | -20.018 bps | +0.982 bps | 18.66% | -99.9847% | Reject |
| 60m reversal | 4,368 | -20.030 bps | +0.970 bps | 19.23% | -99.9847% | Reject |

All policies executed 48 trades on every UTC day with no overlap. Every stressed bootstrap lower
bound was below -31 bps/trade. The interpretation-only oracle found positive net21 outcomes in
91.71% of slots, but only by searching 760 realized pair/actions after the fact.

## Contract And Commands

```bash
.venv/bin/python scripts/evaluate_overwiner_cadence30.py --validate-only
.venv/bin/python scripts/evaluate_overwiner_cadence30.py \
  --out labs/results/overwiner-cadence30/full-20260703-v1
.venv/bin/python scripts/generate_overwiner_cadence30_plot.py
```

- Validation: complete July, September, and November 2025 months.
- Schedule: 4,368 decisions, exactly 30 minutes apart; one full capital slot.
- Actions: 76 canonical actions with exit offset at most 29 minutes.
- Target: delayed next open to future close, minus 21 bps exactly once.
- Stress: another 10 bps after causal selection.
- Policies: frozen small GRU, fit constant, and 15m/60m momentum/reversal.
- Safety: post-hoc research, December/January unopened, no broker path.

## Evidence

- Result: `labs/results/overwiner-cadence30/full-20260703-v1/summary.json`
- Trades: `labs/results/overwiner-cadence30/full-20260703-v1/trades.csv`
- Plot: `labs/results/overwiner-cadence30/full-20260703-v1/plots/cadence30-performance.png`
- Report: `docs/research/overwiner-forced-30minute-cadence-report-2026-07-03.md`
- Authoritative smoke: `labs/results/overwiner-cadence30/smoke-20260703-v2/summary.json`
- Core and runner: `src/quantbot/ml/overwiner_cadence30.py`,
  `scripts/evaluate_overwiner_cadence30.py`

Verification passed 22 focused tests, Ruff, strict mypy, validate-only, architecture checks, and a
source-matched smoke. An independent full replay matched all 26,208 trade rows and every gate with
zero mismatches. The obsolete smoke v1 predates the final provenance guard and is not evidence.

## What Was Learned

Forcing cadence bypasses abstention but does not create predictive edge. The best causal selector
captured only +1.04 gross bps/trade, versus a 21 bps cost. Hindsight opportunities are abundant;
the candle features cannot identify them before entry with useful precision.

## Decision

Record `NO_FEE_POSITIVE_30MIN_CADENCE` and retain `NO_TRADE`. Do not repair this by relaxing fees,
dropping losing slots, overlapping capital, reducing position size, or tuning the six policies on
these consumed months.

## Next Action

Collect prospective executable microstructure data—spread, depth, imbalance, trade flow, and fill
quality—then predeclare a new shadow test. The workspace currently contains no usable L2 history,
only simulator runtime state, so data collection must precede training. Do not continue
candle-only frequency forcing.
