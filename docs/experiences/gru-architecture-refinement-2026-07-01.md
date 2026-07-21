# GRU Architecture Refinement

Status: validation winner found; comparative test failed

Last updated: 2026-07-01

## Compact Summary

Nine GRU architectures were trained on the same multi-timeframe tensor. Temporal attention plus a
projected-input residual produced the first positive March sequence-model profile, but the frozen
winner lost money in April-June and concentrated every trade in one BTC/June/15m pocket. The model
is retained as a non-deployable research checkpoint; operational behavior remains `NO_TRADE`.

## Key Results

| Model | March return | March trades | March goal wins | April-June return | Test trades | Test goal wins |
|---|---:|---:|---:|---:|---:|---:|
| Residual-attention GRU | +71.79 bps | 14 | 6 | -84.59 bps | 13 | 4 |
| Temporal-attention GRU | -78.90 bps | 14 | 5 | not opened | n/a | n/a |
| Mean-pooling GRU | -95.86 bps | 13 | 4 | not opened | n/a | n/a |
| Baseline final-state GRU | -315.38 bps | 10 | 1 | not opened | n/a | n/a |

## Evidence

- Summary: `labs/results/gru-architecture-refinement/summary.json`
- Variant ranking: `labs/results/gru-architecture-refinement/variant-comparison.csv`
- Winner predictions/trades: `labs/results/gru-architecture-refinement/winner-test/`
- Variant checkpoints: `labs/checkpoints/gru-architecture-refinement/`
- Winner checkpoint: `labs/checkpoints/gru-architecture-refinement/winner.pt`
- Model: `src/quantbot/ml/multitimeframe_sequence.py`
- Search script: `scripts/refine_gru_architectures.py`

## Parameters And Assumptions

- Input, scaling, labels, symbols, costs, seed, and chronology matched the prior encoder comparison.
- Train: 52,536 per-symbol-strided windows from 2025-03 through 2026-02.
- Validation: 26,640 March rows used for architecture and profile selection.
- Comparative test: 78,480 April-June rows, opened only for the selected architecture.
- Search dimensions: widths 48/64, depths 1/2/3, temporal pooling, bidirectionality, separate
  encoders, concatenation fusion, and residual connection.
- Winner: 94,894 parameters, two 64-wide layers, temporal attention, timeframe attention, residual.
- Winner profile: probability 0.693, TP cap 100 bps, SL cap 40 bps, horizon cap 60m.

## What Worked

- Mean and learned temporal pooling substantially beat final-state pooling on March utility.
- The residual path changed utility enough to cross the validation profitability gate.
- The bounded search opened the comparative period for only one selected architecture.

## What Failed

- March AUC remained only 0.5863 for the winner; positive utility came from sparse selection.
- Frozen April-June return was -84.59 bps with -6.43 average net bps.
- All 13 test trades were BTCUSDT in June with 15-minute horizons.
- Eight stops and four timeouts overwhelmed one target, showing severe regime concentration.
- Architecture selection improved calibration fit but did not generalize.

## Decision

Reject active use and do not continue tuning on April-June. Keep the checkpoint for comparison only
with `deployment_ready=false`.

## Next Action

- Collect a new prospective period before evaluating this exact frozen architecture again.
- Redesign labels as policy-conditioned competing risks before spending more trials on GRU shape.
