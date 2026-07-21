# OverWiner Pre-December Architecture Screen

Status: no supported architecture; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

A frozen pre-December futility screen compared Patch Mixer, dilated TCN/action graph, and axial set
attention models on three purged walk-forward months. All had worse pooled complete-surface loss
than a fit-only pair/action constant and chose cash on every +10-bps-stressed validation decision.
No model survived, so December and January remained unopened and candle-only architecture changes
terminate under the predeclared rule.

## Exact Results

| Architecture | Parameters | Pooled loss ratio to constant | Favorable loss folds | Cash rate | Result |
|---|---:|---:|---:|---:|---|
| Patch Mixer | 92,216 | 1.000993 | 1 / 3 | 100% | Reject |
| Dilated TCN + action graph | 71,705 | 1.005279 | 1 / 3 | 100% | Reject |
| Axial set attention | 182,361 | 1.007410 | 0 / 3 | 100% | Reject |

- Matched pooled constant total loss: 1,257.7309 bps2.
- Frozen pooled-ratio gate: at most 0.995; no candidate even beat parity.
- Candidate-minus-baseline cash-aware regret: 0.0 bps on every fold and UTC day because both
  candidate and baseline abstained.
- One-sided 98.33% regret upper bound: 0.0 bps for all models; required below zero.
- Full elapsed time: 768.95 seconds.
- December/January numeric access: false/false.

## Contract And Commands

```bash
.venv/bin/python scripts/screen_overwiner_architectures.py --validate-only
.venv/bin/python -m pytest -q \
  tests/unit/test_overwiner_architecture_screen.py \
  tests/unit/test_overwiner_architecture_stats.py \
  tests/unit/test_overwiner_architecture_runner.py
.venv/bin/python scripts/screen_overwiner_architectures.py \
  --out labs/results/overwiner-architecture-screen/full-20260703-v1
```

The screen used three fixed 68-minute-purged folds, 4,096 deterministic fit decisions per fold,
two epochs, one seed, a 128-minute causal window, the full 10x140 net-21-bps surface, and loss
weights 0.25 absolute / 0.375 pair-centered / 0.375 action-centered. Validation used a fixed
69-minute lattice. The analytic constant used only the identical fit decisions.

Final verification passed 56 focused action-utility/architecture tests, Ruff, strict mypy,
`make architecture-check`, and the repository secret scan. Optional import-linter, Bandit, and
pip-audit executables were not installed and were reported as not run.

## Integrity Evidence

- Full summary: `labs/results/overwiner-architecture-screen/full-20260703-v1/summary.json`
- Report and figures: `docs/research/overwiner-predecember-architecture-screen-report-2026-07-03.md`
- Source/prefix hashes: `labs/results/overwiner-architecture-screen/full-20260703-v1/{source,prefix}-hashes.json`
- All nine checkpoints load strictly under current source; declared and actual SHA-256 values
  match; state/scaler tensors are finite and parameter counts match the factories.
- An earlier process was intentionally aborted before its first TCN result after a source-race
  audit. It is retained separately as `aborted-20260703-v1-source-race` and is not evidence.

## What Was Learned

Changing information flow and explicitly centering both pairs and actions did not reveal stable
fee-positive signal. Training convergence was not the economic gate: the untouched monthly
surface losses stayed at or above a simple constant, and all models estimated stressed utility
below cash. Architecture capacity is therefore not the next bottleneck for these candle inputs.

## Next Decision

Stop further GRU/LSTM/Transformer/TCN/Mixer/attention capacity changes on this input/target
contract. Preserve `NO_TRADE`. The next justified experiment must add prospective executable
microstructure data (spread, depth, imbalance, trades, fill quality) or wait for a genuinely new
shadow window; do not repair this result with December/January tuning.
