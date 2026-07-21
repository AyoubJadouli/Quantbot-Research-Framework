# OverWiner Small-GRU Exploratory Check

Status: rejected; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

A post-hoc one-layer GRU with hidden size 32 and 13,696 parameters was tested on the same three
pre-December folds as the final architecture screen. It was the closest neural approximation to
the fit-only constant so far, but remained worse overall, improved only one fold, and chose cash
on every stressed validation decision. It is rejected and cannot be treated as confirmation.

## Key Results

| Metric | Small GRU | Constant | Requirement |
|---|---:|---:|---:|
| Pooled total MSE | 1,258.1512 bps2 | 1,257.7309 bps2 | Ratio <= 0.995 |
| Pooled ratio | 1.000334 | 1.000000 | <= 0.995 |
| Pair-centered MSE | 684.5588 | 684.5391 | GRU lower |
| Action-centered MSE | 1,098.6109 | 1,098.5101 | GRU lower |
| Favorable folds | 1 / 3 | - | >= 2 / 3 |
| Cash rate | 100% | 100% | Must improve regret |
| Regret delta / upper bound | 0.0 / 0.0 bps | - | Upper bound < 0 |

Fold loss ratios were 1.000893 in July, 1.000130 in September, and 0.999909 in November. The full
run took 46.24 seconds. December and January remained unopened.

## Contract And Command

```bash
.venv/bin/python scripts/screen_overwiner_small_gru.py --validate-only
.venv/bin/python scripts/screen_overwiner_small_gru.py \
  --out labs/results/overwiner-small-gru-screen/full-20260703-v1
```

- Input: 128 completed one-minute rows, ten pairs, 44 causal features.
- Output: full ten-pair by 140-action expected-net surface.
- Cost: 21 bps subtracted exactly once; +10 bps only in the cash-regret stress.
- Training: 4,096 deterministic decisions/fold, two epochs, seed 20260760, batch 32.
- Validation: July, September, and November 2025; 68-minute purges; 69-minute lattice.
- Statistical status: selected after Plan0050 results, exploratory only, never trade-authorized.

## Evidence

- Full result: `labs/results/overwiner-small-gru-screen/full-20260703-v1/summary.json`
- Research report: `docs/research/overwiner-small-gru-exploratory-report-2026-07-03.md`
- Model: `src/quantbot/ml/overwiner_small_gru.py`
- Runner: `scripts/screen_overwiner_small_gru.py`
- Configuration: `config/overwiner-small-gru-screen.research.yaml`
- Smoke artifact: `labs/results/overwiner-small-gru-screen/smoke-20260703-v1/summary.json`

Verification passed 12 focused small-GRU tests and 39 combined architecture/statistics tests,
Ruff, strict mypy on the model and runner, `make architecture-check`, and the repository secret
scan. Two independent checkpoint replays reproduced all folds, metrics, cash decisions, hashes,
and the rejection. Optional import-linter, Bandit, and pip-audit executables were not installed.

## What Was Learned

Low capacity reduced the excess loss relative to the larger Patch Mixer, TCN, and axial models,
but did not create out-of-sample utility. The candle feature contract still supports cash better
than any tested active surface. Capacity and recurrent depth are not the limiting problem.

## Decision

Reject the small GRU and retain `NO_TRADE`. Do not tune its hidden size, layers, epochs, seed, or
cash threshold on these consumed folds.

## Next Action

Move to prospective executable microstructure inputs or wait for a genuinely new predeclared
shadow period; do not open December or January to repair this result.
