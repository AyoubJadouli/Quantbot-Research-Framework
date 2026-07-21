# ExecPlan 0036: ChronosEdge 40 Input/Output Fine-Tuning

Status: completed; positive calibration candidate retained as non-deployable

Date: 2026-07-01

## Goal

Search causal feature ablations and constrained dynamic policy outputs for the strongest active
ChronosEdge result across 2026-04-01 through 2026-06-30.

## Validity Boundary

The latest three months have already been inspected by the V1 experiment. They are calibration
data in this plan, not an untouched holdout. Any winner is a research candidate and must retain
`deployment_ready=false` until tested on later prospective data.

## Checklist

- [x] Speed up repeated chronological replay without changing trade semantics.
- [x] Search V1 output caps and probability thresholds.
- [x] Train and compare causal input-feature ablations.
- [x] Save the best calibration candidate separately from the frozen `NO_TRADE` checkpoint.
- [x] Record monthly stability, artifacts, limitations, and next decision.
- [x] Run focused and architecture/security checks.

## Result

Four causal feature variants and 243 coarse output profiles per variant were evaluated. The full
33-feature model won. Refining its threshold over 51 one-basis-point probability steps produced:

- probability threshold: 0.653;
- maximum predicted TP: 80 bps;
- maximum predicted SL: 60 bps;
- maximum predicted horizon: 120 minutes;
- latest-three-month calibration: +243.85 bps, 14 trades, 9 goal wins, 64.29% goal win rate,
  +17.28 average net bps, and 50 bps maximum drawdown;
- monthly return: April +56.13 bps, May -0.19 bps, June +186.86 bps;
- March pre-window check: -66.15 bps over 10 trades.

The full feature set beat short-term (+56.19 bps), no-calendar (-39.30 bps), and risk-regime
(-56.34 bps) variants at their independently selected coarse profiles.

## Decision

Retain the candidate for prospective July-September paper evaluation, but do not replace the V1
`NO_TRADE` checkpoint. The candidate is selected on the same data used to report +243.85 bps,
fails the preceding March check, and therefore has no clean generalization evidence yet.

## Evidence

- `labs/results/chronos-edge-40-finetuning/variant-winners.csv`
- `labs/results/chronos-edge-40-finetuning-refined/summary.json`
- `labs/results/chronos-edge-40-finetuning-refined/winner-monthly.csv`
- `labs/results/chronos-edge-40-finetuning-refined/winner-trades.csv`
- `labs/checkpoints/chronos-edge-40-calibration-candidate.joblib`
- Verification: 19 focused/adjacent tests passed; Ruff, compilation, architecture, secret scan,
  artifact contract, and diff checks passed. Optional Bandit, pip-audit, and import-linter were not
  installed.
