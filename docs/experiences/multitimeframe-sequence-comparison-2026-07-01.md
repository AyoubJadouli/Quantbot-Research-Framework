# Multi-Timeframe GRU, LSTM, And Transformer Comparison

Status: completed; all active models rejected

Last updated: 2026-07-01

## Compact Summary

GRU, LSTM, and Transformer encoders were trained under one controlled protocol using identical
`[6 timeframes, 5 lags, 14 features]` tensors and multi-task outputs. GRU was the smallest and had
the best March discrimination, but every architecture lost money on its best active validation
profile. The frozen result for all three is `NO_TRADE`.

## Key Results

| Encoder | Params | March AUC/AP | Active March | Active April-June diagnostic | Frozen April-June |
|---|---:|---:|---:|---:|---:|
| GRU | 40,829 | 0.5886 / 0.6220 | -360.23 bps, 14 trades | -58.41 bps, 2 trades | 0 bps, 0 trades |
| LSTM | 50,237 | 0.5859 / 0.6176 | -355.22 bps, 15 trades | -56.66 bps, 4 trades | 0 bps, 0 trades |
| Transformer | 50,525 | 0.5851 / 0.6172 | -292.93 bps, 11 trades | -370.70 bps, 16 trades | 0 bps, 0 trades |

## Evidence

- Comparison: `labs/results/multitimeframe-sequence-comparison/summary.json`
- GRU artifacts: `labs/results/multitimeframe-sequence-comparison/gru/`
- LSTM artifacts: `labs/results/multitimeframe-sequence-comparison/lstm/`
- Transformer artifacts: `labs/results/multitimeframe-sequence-comparison/transformer/`
- Checkpoints: `labs/checkpoints/multitimeframe-sequence/`
- Shared model: `src/quantbot/ml/multitimeframe_sequence.py`
- Trainer: `scripts/compare_multitimeframe_sequence_models.py`

## Parameters And Assumptions

- Tensor: six timeframes, five completed lags ordered oldest-to-newest, fourteen float32 features.
- Scaling: per-timeframe/per-feature robust median and IQR fitted on training only.
- Train: 2025-03-01 through 2026-02-28; 315,216 available rows sampled every sixth bar per symbol
  to 52,536 training windows.
- Validation: March 2026, 26,640 rows; used for early stopping and output-profile selection.
- Comparative test: April-June 2026, 78,480 rows; already exposed by earlier experiments.
- Encoders: hidden size 48, two recurrent or Transformer layers, four Transformer heads.
- Optimization: AdamW, batch 1,024, learning rate 0.001, five CPU epochs, seed 20260701.
- Outputs: viability, horizon, TP, SL, future maximum, and expected oracle net.
- Costs: 20 bps round trip; next-open entry; same-candle collision resolved stop-first.

## What Worked

- One canonical tensor and output contract made the architecture comparison genuinely controlled.
- Per-symbol striding preserved equal asset representation while reducing overlapping windows.
- Validation gates correctly rejected every losing active profile and preserved paper capital.
- GRU used about 19% fewer parameters than LSTM/Transformer and led March AUC/AP.

## What Failed

- Validation AUC remained below 0.59 for all architectures.
- Every best active March profile lost 293-360 bps.
- Transformer generalized worst in active diagnostics despite the least-bad March trading result.
- Five lags provide little sequence depth, and changing gates/attention could not create edge.
- All models still learn unstable ex-post oracle policy labels rather than policy-conditioned risks.

## Decision

Reject all active sequence checkpoints. Keep GRU only as the computational baseline for future
sequence work. Do not increase depth or train longer against the same targets.

## Next Action

- Implement policy-conditioned competing-risk targets before another architecture search.
- If sequence models are revisited, compare longer context against GRU first and require purged
  walk-forward improvement in calibration metrics before running trading-profile searches.
