# ExecPlan 0050: OverWiner Pre-December Architecture Futility Screen

Status: completed -- no supported architecture; `NO_TRADE`

Date: 2026-07-03

## Objective

Test three materially different, non-recurrent action-surface architectures without adapting to
December or January. This is a bounded futility screen: it can reject further candle-only
architecture work, but it cannot authorize trading or promote a model.

## Why This Screen Is Narrow

Prior work already tested plain GRU, LSTM, Transformer, nine attention/residual GRUs, 100
competing-risk GRU trials, GRU/LSTM hybrids, TCN acceptance filters, CNN-LSTM cascades, copula
selectors, and multiple coordinate heads. The final selection-aware expected-net head worsened
December centered MSE and supplied zero cash-positive candidates. Repeating recurrent depth or
lowering admission thresholds is therefore excluded.

## Hard Data Boundary

- Loader ceiling: row 351360, `2025-12-01T00:00:00Z`, exclusive.
- No December or January feature, target, price, validity, prediction, metric, or hash may be read.
- The immutable full-store JSON manifest and `.npy` shape/dtype headers may be parsed solely to
  validate schema and obtain prefix views. Post-ceiling numeric pages and full-store hashes are
  not used as model or evaluation evidence.
- A target is `10,000 * (future close / delayed next open - 1) - 21` bps and is winsorized to
  +/-500 bps for model loss.
- Each fit range ends 68 minutes before its next validation month. Validation decisions stop 68
  minutes before the following month so every target remains inside the month.
- Scalers and the pair/action constant baseline are fit only from the fold's fit rows.

The fixed three folds are:

| Fold | Fit rows | Validation rows | Month |
|---|---|---|---|
| 1 | `[0, 130972)` | `[131040, 175612)` | July 2025 |
| 2 | `[0, 220252)` | `[220320, 263452)` | September 2025 |
| 3 | `[0, 308092)` | `[308160, 351292)` | November 2025 |

Purge rows may supply past feature context at inference. They may not supply labels, fit examples,
scaler observations, or baseline observations.

## Shared Input, Target, And Loss

- Input: the 128 completed one-minute rows ending at decision time, ten pairs, 44 causal features.
- Output: all ten pairs by all 140 timing actions in one forward pass.
- Exactly 4,096 deterministic, evenly distributed fit decisions per fold; two fixed passes, fixed
  seed `20260760`, batch 32, AdamW, no early stopping or hyperparameter trials.
- Validation uses the fixed non-overlapping lattice `month_start + k * 69 minutes`.
- Complete ten-pair/all-action surfaces only.

The shared loss prevents the previous single-action collapse:

```text
L = 0.25 * L_absolute + 0.375 * L_pair_centered + 0.375 * L_action_centered
```

Pair centering is within each time/action cell. Action centering is within each time/pair cell.
There is no oracle-winner, listwise, or future-best label.

The matched baseline is the analytic pair/action winsorized mean on the identical 4,096 fit
decisions. Cash enters only the regret diagnostic and is always zero utility.

## Frozen Architectures

All recipes are float32, seedable, dropout 0.10, and capped at 200,000 trainable parameters.

1. **Patch Mixer**: sixteen causal eight-minute patches, token/channel Mixer blocks, shared pair
   context, and a coordinate action decoder.
2. **Dilated TCN + action graph**: depthwise-separable causal dilations covering the 128-minute
   window, plus a graph decoder whose edges join adjacent delays and adjacent holds only inside
   contiguous duration bands.
3. **Axial set attention**: causal temporal patch attention within each pair followed by set
   attention across the ten synchronized pairs and coordinate action queries.

These recipes and their capacity are frozen before any fold metric is produced. A timeout or
non-finite result fails the recipe; it does not authorize shrinking or replacing it.

## Futility Gate

For each validation decision, compare the candidate to its matched constant baseline on the same
surface. Also compare cash-aware, +10-bps-stressed top-one regret:

```text
oracle utility = max(0, max_pair_action(realized_net21 - 10))
chosen utility = 0 if max(predicted_mean - 10) <= 0
                 else realized_net21 - 10 at the predicted argmax
regret = oracle utility - chosen utility
```

A model survives only if all are true:

- pooled total loss is at most 0.995 times its constant baseline;
- pooled pair-centered and action-centered MSE both beat baseline;
- total loss beats baseline in at least two of three folds;
- no fold's total loss is more than 2% worse than baseline;
- the cash-aware regret delta is favorable in at least two folds;
- the one-sided 98.33% UTC-day cluster-bootstrap upper bound for candidate-minus-baseline regret is
  below zero, using 10,000 resamples and seed `20260762`;
- all outputs, targets, and gradients are finite and every mechanical invariant passes.

The 98.33% bound is a Bonferroni adjustment for the three frozen architectures. If multiple models
survive, choose the lowest pooled regret; ties within one bootstrap standard error prefer fewer
parameters, then Patch Mixer, TCN graph, axial attention.

## Terminal Conditions

- If no model survives, record `NO_SUPPORTED_ARCHITECTURE`, retain `NO_TRADE`, do not open
  December, and stop architecture changes on this candle-only input contract.
- A survivor is only a candidate for a later six-fold, three-seed confirmatory screen with rolling
  corrections and policy replay. It receives no December or January look in this plan.
- No fourth architecture, capacity repair, additional seed, threshold repair, or altered target may
  be added after any fold metric becomes visible.
- Any read at or after row 351360 invalidates the screen.

## Expected Files

- `src/quantbot/ml/overwiner_architecture_screen.py`
- `scripts/screen_overwiner_architectures.py`
- `config/overwiner-architecture-screen.research.yaml`
- `tests/unit/test_overwiner_architecture_screen.py`
- `labs/results/overwiner-architecture-screen/**`
- an experience-memory and research-report update

## Milestones

- [x] Implement the three frozen architectures and two-axis loss.
- [x] Implement bounded prefix loader, deterministic samples, folds, and matched baseline.
- [x] Add causality, boundary, fee, action-graph, loss, regret, and reproducibility tests.
- [x] Pass static checks and a bounded smoke run.
- [x] Run all nine frozen fold/model fits once.
- [x] Record the gate outcome and terminal decision.

## Decision Log

- 2026-07-03: December and January are excluded because both are consumed development evidence;
  the selection-aware expected-policy January branch was specifically preserved when Plan 0049
  failed its December gate.
- 2026-07-03: This is a futility screen, not a promotion experiment. Three sparse pre-December
  folds and one fixed seed bound cost and multiple testing. A positive result must earn a separate
  stronger confirmation; a negative result terminates candle-only architecture work.
- 2026-07-03: An initial process was interrupted before its first TCN metric after a source-race
  audit. Source hashes were then captured and rechecked at completion. The final run restarted
  from frozen source; the aborted directory is not evidence.
- 2026-07-03: No model survived. Pooled loss ratios were 1.000993 for Patch Mixer, 1.005279 for
  dilated TCN/action graph, and 1.007410 for axial attention, versus the required maximum 0.995.
  Every model chose cash at every stressed validation decision, producing zero regret improvement.
  December and January remained unopened.
- 2026-07-03: Final evidence is
  `labs/results/overwiner-architecture-screen/full-20260703-v1/summary.json` and
  `docs/research/overwiner-predecember-architecture-screen-report-2026-07-03.md`. The terminal
  condition is met: stop candle-only architecture changes and retain `NO_TRADE`.
