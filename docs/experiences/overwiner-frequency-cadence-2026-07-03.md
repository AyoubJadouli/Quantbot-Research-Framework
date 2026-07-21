# OverWiner Frequency And Cadence Frontier

Status: more signals are mechanically possible; no economically supported cadence; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

A one-capital-slot replay calibrated thresholds from December counts only for 1, 2, 4, and 8
trades/day, then froze them for January. Actual January cadence was 0.45, 0.65, 1.13, and 2.77
trades/day. Only the 0.45/day pocket was positive, but it had 14 trades on seven days, exceeded the
symbol-concentration cap, and its December replay lost 11.98%. Every rule reaching at least one
January trade/day lost after the included 21 bps. Unrestricted signals reached 11.29/day and lost
57.61% compounded. Frequency expansion is rejected.

## Exact Result

| Dec target/day | Threshold | Dec compounded | Jan trades | Jan trades/day | Jan mean net | Jan compounded | Jan +10 bps compounded |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0814736201 | -11.98% | 14 | 0.4516 | +37.11 bps | +5.24% | +3.78% |
| 2 | 0.0773325449 | -18.71% | 20 | 0.6452 | -7.55 bps | -1.64% | -3.59% |
| 4 | 0.0728935440 | -31.17% | 35 | 1.1290 | -27.86 bps | -9.55% | -12.67% |
| 8 | 0.0664468825 | -51.59% | 86 | 2.7742 | -23.65 bps | -18.96% | -25.65% |

All selected trades used action 140 `(entry delay=5, exit offset=68)`. The head learned occurrence
calibration, not action-specific utility. More frequency therefore admits lower-confidence copies
of one long-duration action rather than independent opportunities.

An independent audit recomputed all 620 stored trades with zero score, pair-winner, return, or
overlap mismatches. Invalid-execution abstentions were zero.

## Command And Artifacts

```bash
.venv/bin/python scripts/evaluate_overwiner_cadence.py \
  --out labs/results/overwiner-cadence/full-20260703-v1
```

- Summary: `labs/results/overwiner-cadence/full-20260703-v1/summary.json`
- Frontier: `labs/results/overwiner-cadence/full-20260703-v1/frontier.csv`
- Report: `docs/research/overwiner-frequency-cadence-report-2026-07-03.md`
- Code: `src/quantbot/ml/overwiner_cadence.py`
- Tests: `tests/unit/test_overwiner_cadence.py`

## Learned And Next Decision

Do not loosen the current timing threshold or impose a trade quota. Keep `NO_TRADE`. To seek more
trades, train an out-of-fold action-coordinate q10/q50/q90 net-return surface, compare a stressed
lower confidence bound with cash, score positive utility per occupied minute, cap cadence, and
require a new 60-day prospective shadow period before any promotion discussion.
