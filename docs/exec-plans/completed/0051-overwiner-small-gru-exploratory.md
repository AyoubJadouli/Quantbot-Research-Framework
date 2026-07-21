# ExecPlan 0051: OverWiner Small-GRU Exploratory Check

Status: completed -- post-hoc exploratory model rejected; `NO_TRADE`

Date: 2026-07-03

## Objective

Test the user's request for one genuinely small recurrent model on the unchanged pre-December
OverWiner action-surface contract. The model is a single-layer GRU with hidden size 32 and fewer
than 25,000 trainable parameters. This is a post-hoc exploratory check, not a continuation of the
frozen three-model architecture screen and not a promotion experiment.

## Statistical Status

The small GRU was requested after the results of ExecPlan 0050 were visible. It therefore cannot
be inserted retroactively into that frozen family or use its multiplicity-adjusted gate as proof
of selection. The earlier result remains `NO_SUPPORTED_ARCHITECTURE`.

This run may answer whether a deliberately low-capacity recurrent inductive bias looks materially
better under the same data and loss. A favorable diagnostic result can only nominate a new,
predeclared confirmatory experiment on untouched pre-December folds. An unfavorable result is
recorded as negative evidence. In both cases the operational action remains `NO_TRADE`.

## Frozen Contract

- Numeric loader ceiling: row 351360, `2025-12-01T00:00:00Z`, exclusive.
- December and January features, targets, prices, validity, predictions, metrics, and hashes remain
  unopened.
- Folds remain July `[131040, 175612)`, September `[220320, 263452)`, and November
  `[308160, 351292)`, with fit stops 68 rows before each validation start.
- Input remains 128 completed one-minute rows by ten pairs by 44 causal features.
- Output remains the full ten-pair by 140-action net-utility surface, with 21 bps round-trip cost
  already subtracted from targets.
- Fit schedule remains 4,096 deterministic fit decisions per fold, two fixed epochs, batch 32,
  seed `20260760`, AdamW, and CPU.
- Validation remains the non-overlapping 69-minute lattice.
- Loss remains 0.25 absolute MSE + 0.375 pair-centered MSE + 0.375 action-centered MSE.
- The matched constant baseline is fit only on the identical fold-fit decisions.

Smoke-run overrides may reduce folds, samples, or epochs only to test mechanics. They are not
evidence. The full run is executed once after source hashes are frozen.

## Frozen Model

- Shared per-pair input containing the 44 causal features plus a four-dimensional pair embedding.
- One unidirectional GRU layer with hidden size 32 over each pair's 128 historical minutes.
- A compact decoder combining each pair state, the synchronized ten-pair mean state, and the
  canonical action coordinates for all 140 actions.
- Conservative output initialization around -21 bps.
- Fewer than 25,000 trainable parameters, float32, finite-output and finite-gradient checks.

No second seed, hidden-size alternative, depth alternative, threshold repair, altered loss, or
model replacement may be added after a full-fold metric becomes visible.

## Diagnostics

For direct comparability, report the same loss ratios, centered losses, fold wins, 2% fold ceiling,
cash-aware stressed regret, and UTC-day cluster-bootstrap diagnostic used by Plan 0050. These are
counterfactual diagnostics only because the architecture is post-hoc.

- If the old gate would fail, record `EXPLORATORY_SMALL_GRU_REJECTED`.
- If the old gate would pass, record
  `EXPLORATORY_SMALL_GRU_SIGNAL_REQUIRES_PREDECLARED_CONFIRMATION`.
- Always record `eligible_for_architecture_screen=false`, `trade_authorized=false`, and
  `operational_action=NO_TRADE`.

## Expected Files

- `src/quantbot/ml/overwiner_small_gru.py`
- `scripts/screen_overwiner_small_gru.py`
- `config/overwiner-small-gru-screen.research.yaml`
- focused unit/runner tests
- `labs/results/overwiner-small-gru-screen/**`
- a concise research report and experience-memory update

## Milestones

- [x] Freeze and implement the under-25k small GRU and its configuration.
- [x] Add shape, determinism, finite-gradient, boundary, and post-hoc safety tests.
- [x] Pass static checks, validate-only, and a bounded smoke run.
- [x] Run the three full pre-December folds once.
- [x] Audit hashes, boundaries, metrics, and checkpoints.
- [x] Record the result in research and experience documentation.

## Decision Log

- 2026-07-03: The request is honored as a separate post-hoc experiment because the prior
  architecture family and its multiplicity correction were frozen before results. This prevents
  silent p-hacking while still testing the low-capacity recurrent hypothesis.
- 2026-07-03: The data, targets, folds, fee, loss, baseline, sample count, and validation cadence
  are unchanged so any difference is attributable as closely as practical to the architecture.
- 2026-07-03: The exact model has one unidirectional hidden-32 GRU layer and 13,696 trainable
  parameters. Twelve focused model/runner tests and 39 combined architecture tests passed, as did
  Ruff, strict mypy, direct prefix validation, strict checkpoint replay, and the bounded smoke.
- 2026-07-03: The full pooled loss was 1,258.1512 bps2 versus 1,257.7309 for the constant, a
  1.000334 ratio against the counterfactual 0.995 requirement. Only November was favorable;
  pooled pair- and action-centered losses were both worse. Candidate and constant chose cash on
  all 1,898 decisions, leaving regret delta and its upper bound at 0.0.
- 2026-07-03: Independent replay reproduced all metrics and verified all three checkpoints,
  bounded-prefix/source/config/manifest hashes, fee accounting, and the final target row 351353
  below ceiling 351360. December and January remained unopened. Final evidence is
  `labs/results/overwiner-small-gru-screen/full-20260703-v1/summary.json`; the decision is
  `EXPLORATORY_SMALL_GRU_REJECTED` and operational `NO_TRADE`.
