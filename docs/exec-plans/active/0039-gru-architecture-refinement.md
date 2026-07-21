# ExecPlan 0039: GRU Architecture Refinement

Status: completed; positive validation architecture failed comparative test

Date: 2026-07-01

## Goal

Keep the validated `[6, 5, 14]` input and multi-task outputs fixed while searching bounded GRU
architecture variants for improved March 2026 validation results.

## Search Dimensions

- hidden width and recurrent depth;
- shared versus per-timeframe GRU weights;
- unidirectional versus bidirectional processing of historical-only lags;
- last, mean, or learned temporal pooling;
- timeframe attention versus concatenation fusion;
- optional projected-input residual connection.

## Validity

Architecture ranking uses March only. Exactly one winning architecture may be evaluated on the
already-exposed April-June comparative period. All checkpoints remain `deployment_ready=false`.
If the best March profile is not profitable with at least ten trades, the frozen result remains
`NO_TRADE`.

## Checklist

- [x] Define bounded architecture search and validity rules.
- [x] Extend shared GRU implementation and tests.
- [x] Train and rank all declared variants on March.
- [x] Freeze the winner and run one comparative April-June evaluation.
- [x] Save results/checkpoints and update experience memory.
- [x] Run focused, architecture, formatting, and security checks.

## Result

Nine GRU architectures were compared. Learned temporal pooling improved on final-state pooling, and
adding a projected-input residual path produced the only positive March profile.

Winner: `residual_attention_64x2`

- 94,894 parameters, two 64-wide shared GRU layers;
- learned temporal attention over five lags;
- timeframe attention fusion plus projected-input residual;
- March profile: threshold 0.693, TP cap 100 bps, SL cap 40 bps, horizon cap 60m;
- March: +71.79 bps, 14 trades, 6 goal wins, +5.25 average net bps;
- April-June comparative test: -84.59 bps, 13 trades, 4 goal wins, -6.43 average net bps;
- all test trades occurred in June on BTCUSDT at a predicted 15m horizon: eight stops, four
  timeouts, and one target.

## Decision

Reject promotion. The architecture passed the one-month validation gate but failed the frozen
comparative period and collapsed into a narrow BTC/June pocket. Further tuning against April-June
would be test leakage. Preserve the research checkpoint with `deployment_ready=false`; operational
behavior remains `NO_TRADE` pending new prospective data or a redesigned target.

## Evidence

- `labs/results/gru-architecture-refinement/summary.json`
- `labs/results/gru-architecture-refinement/variant-comparison.csv`
- `labs/results/gru-architecture-refinement/winner-test/`
- `labs/checkpoints/gru-architecture-refinement/winner.pt`
- Verification: 32 focused/adjacent tests, Ruff, compilation, architecture, checkpoint-contract,
  secret, and diff checks passed. Optional Bandit, pip-audit, and import-linter were not installed.
