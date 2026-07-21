# ExecPlan 0038: GRU, LSTM, And Transformer Comparison

Status: completed; all architectures failed validation profitability gate

Date: 2026-07-01

## Goal

Train and compare GRU, LSTM, and Transformer temporal encoders using the same causal multi-
timeframe data, multi-task outputs, costs, chronology, and validation procedure.

## Shared Contract

- Input tensor: `[batch, 6 timeframes, 5 completed lags, 14 features]`.
- Lag order presented to encoders: oldest to newest.
- Timeframes: 1m, 5m, 15m, 1h, 1d, and 7d.
- Static context: point-in-time symbol id.
- Heads: viability, horizon, TP, SL, future maximum, and expected oracle net.
- Training: 2025-03-01 through 2026-02-28 with a four-hour purge.
- Validation: March 2026, used for early stopping and frozen profile selection.
- Comparative test: April-June 2026. This period was exposed by predecessor work and is not a
  pristine scientific holdout.
- All checkpoints remain research-only and `deployment_ready=false`.

## Fairness Controls

- Identical tensors, scaling, labels, seed, optimizer family, batch size, epochs, and output heads.
- Encoder widths are matched at 64 hidden dimensions; recurrent encoders use two layers and the
  Transformer uses two 4-head layers.
- Training samples use a 15-minute stride to reduce label overlap; validation and test retain the
  full five-minute cadence.
- Validation must be profitable with at least ten trades to activate a test profile; otherwise the
  frozen result is `NO_TRADE` and an active diagnostic is reported separately.

## Checklist

- [x] Define shared tensor, heads, losses, and chronology.
- [x] Implement all three encoders and common trainer.
- [x] Add tensor, shape, loss, and causality tests.
- [x] Train all architectures and freeze March-selected profiles.
- [x] Evaluate April-June with no test-period selection.
- [x] Save checkpoints, metrics, trades, and experience memory.
- [x] Run focused, architecture, formatting, and security checks.

## Results

| Encoder | Parameters | March ROC AUC | March AP | Best active March return | Active test diagnostic | Frozen test |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 40,829 | 0.5886 | 0.6220 | -360.23 bps / 14 trades | -58.41 bps / 2 trades | `NO_TRADE` |
| LSTM | 50,237 | 0.5859 | 0.6176 | -355.22 bps / 15 trades | -56.66 bps / 4 trades | `NO_TRADE` |
| Transformer | 50,525 | 0.5851 | 0.6172 | -292.93 bps / 11 trades | -370.70 bps / 16 trades | `NO_TRADE` |

All models trained for five CPU epochs. GRU had the best validation discrimination and the lowest
parameter count, but no encoder produced a fee-positive March profile with at least ten trades.
The capital-preserving selector therefore froze threshold 1.0 for every architecture.

## Decision

Do not promote any sequence encoder. Keep GRU as the lowest-cost sequence baseline if longer
histories are tested later, but address policy-conditioned labels, calibrated uncertainty, and
execution-aware utility before increasing sequence length or model capacity.

## Evidence

- `labs/results/multitimeframe-sequence-comparison/summary.json`
- `labs/results/multitimeframe-sequence-comparison/{gru,lstm,transformer}/`
- `labs/checkpoints/multitimeframe-sequence/{gru,lstm,transformer}.pt`
- Verification: 27 focused/adjacent tests, Ruff, compilation, architecture, artifact-contract,
  secret, and diff checks passed. Optional Bandit, pip-audit, and import-linter were not installed.
