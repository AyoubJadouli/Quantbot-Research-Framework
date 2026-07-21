# ExecPlan 0049: OverWiner Action-Utility Cadence Model

Status: completed -- no supported policy; `NO_TRADE`

Date: 2026-07-03

## Objective

Replace the collapsed set-membership timing rank with an action-coordinate net-return model that
can prefer different entry/exit timings and test whether a stable 1–2 non-overlapping trades per
UTC day is possible after the included 21 bps round-trip cost and an additional +10 bps stress.

This is consumed historical research only. It cannot authorize paper, testnet, or mainnet orders.

## Motivation

The cadence frontier proved that signal quantity is not the bottleneck: the unrestricted timing
hurdle produced 11.29 January trades/day and lost 57.61% compounded. Every selected trade used
action 140 `(entry delay=5, exit offset=68)`. The next output must estimate the selected action's
net utility rather than whether some action belongs to a profitable hindsight set.

## Frozen Data And Chronology

- Base causal store: `data/processed/overwiner-15m-1m/`.
- Aligned action-price store: `data/processed/overwiner-15m-1m-set-v1/`.
- Ten pairs, 140 timing actions, one-minute decisions, 21 bps already subtracted from targets.
- Train only through 2025-11-30 22:51 UTC, with the frozen 68-minute purge.
- Use December 2025 only for model comparison, conformal selection correction, and count-only
  cadence calibration.
- Apply the fully frozen recipe to January 2026.
- Do not load or score February–June 2026.
- Because January and all earlier periods are already consumed project evidence, any positive
  result remains development-only and requires a new prospective shadow window.

## Model Contract

1. Reproduce the retained causal GRU recipe on the April–November inner-training range and freeze
   its per-pair representation.
2. Attach a shared coordinate-conditioned head receiving the pair representation plus normalized
   entry delay, exit offset, holding time, and reservation time.
3. Predict monotone net-return quantiles for sampled actions during training and all 140 actions
   during scoring. Targets are calculated directly as:

```text
Y[t,p,a] = 10,000 * (close[t + exit_offset[a], p]
                     / open[t + entry_delay[a] + 1, p] - 1) - 21
```

4. Compare against a train-only pair/action constant quantile baseline under the same uniform
   action-cell loss.
5. Never expose future returns, acceptable-set membership, pair winners, or oracle actions as
   model inputs.

## Selection And Cadence

- Cash is an explicit zero-utility alternative.
- Derive conservative scores from the predeclared q10 primary and q25/q50 stretch diagnostics,
  apply a separate December-only q90 selected-residual correction to each, then subtract +10 bps
  extra friction exactly once. The stretch variants are frozen before January and cannot repair
  the primary result.
- Select the maximum positive score across all ten pairs and 140 actions; ties prefer shorter
  reservation, then pair order, then action ID.
- Reserve one capital slot from signal through exit, then impose a five-minute cooldown.
- Cap entries at four per UTC day.
- Calibrate score admission thresholds from December execution counts only for target midpoints
  0.75, 1.5, and 3.0 trades/day. Realized returns cannot participate in cadence fitting.
- A cadence miss rejects the candidate; it never forces a weak trade.

## Gates

A January candidate is supported only if all are true:

- action-surface pinball improves on the pair/action constant baseline;
- executed cadence falls in its predeclared band: daily `[0.5,1)`, moderate `[1,2)`, or frequent
  `[2,4]`, with active-day floors 40%, 60%, and 75%;
- at least 30 trades and four contributing symbols;
- maximum symbol share at most 40%;
- positive compounded return under +10 bps stress;
- maximum drawdown at most 500 bps;
- selected lower-bound coverage is reported and does not fall below its declared nominal level;
- no unavailable target, overlap, schema mismatch, non-finite value, or fee double-counting.

The +20 bps stress and December economics are always reported. No historical pass creates trading
authority.

## Expected Files

- `src/quantbot/ml/overwiner_action_utility.py`
- `scripts/train_overwiner_action_utility.py`
- `config/overwiner-action-utility.research.yaml`
- `tests/unit/test_overwiner_action_utility.py`
- compact results, a research report, and an experience-memory update

## Milestones

- [x] Implement exact streaming action returns and coordinate vocabulary.
- [x] Implement monotone quantile candidate and constant baseline.
- [x] Implement causal training/scoring and compact one-slot selector inputs.
- [x] Add leakage, fee, ordering, cash, overlap, cooldown, and cadence tests.
- [x] Run bounded smoke and full April–January experiment.
- [x] Record whether any materially more frequent cadence passes every gate.

## Decision Log

- 2026-07-03: Do not continue threshold relaxation or another GRU/LSTM encoder sweep. The output
  target and cash comparison are the identified failure.
- 2026-07-03: Cap the research target at four trades/day. At four round trips the declared fee
  burden is already 84 bps/day before spread or slippage.
- 2026-07-03: January is corroborating consumed development evidence, not a promotion holdout.
- 2026-07-03: Predeclare q10 as primary plus q25 and conformally corrected q50 as stretch
  diagnostics before any model output is scored. Each must independently satisfy 90% selected
  lower-bound coverage after its December-only correction.
- 2026-07-03: The full five-quantile head beat the pair/action constant baseline on all-action
  pinball in December (8.972 vs 9.757 bps) and January (9.318 vs 10.185 bps), but every corrected
  +10-bps candidate remained cash-negative. The safe policy produced zero trades.
- 2026-07-03: A frozen zero-correction median diagnostic supplied 0.74–3.13 January trades/day,
  but averaged -29 to -43 bps/trade and collapsed to one action. Loosening coverage is rejected.
  Continue with a directly supervised winsorized expected-net output and retain separate downside
  constraints; do not repair thresholds from January outcomes.
- 2026-07-03: The direct winsorized-mean head was worse than its constant baseline on December
  (1,764.75 vs 1,744.74 bps^2 MSE), predicted at most -18.12 bps net, and supplied zero preliminary
  trades. It failed closed before expected-policy January predictions were generated.
- 2026-07-03: Use the still-unopened January expected-policy window for one final declared model
  refinement: add a cross-pair centered-return objective alongside absolute mean MSE. This targets
  relative pair selection without pretending the unpredictable common market move is signal. Only
  a December model/bias gate may open its frozen January replay.
- 2026-07-03: Freeze the final refinement loss at 0.25 absolute winsorized MSE plus 0.75
  cross-pair-centered MSE, centered only across the ten pairs for each time/action cell. Before
  January may open, centered MSE must beat its constant baseline, absolute MSE must be at most
  1.02 times baseline, and the preliminary December policy must provide at least 30 trades across
  15 active days for finite one-shot corrections. Paired-day bias/regret diagnostics are reported
  but are not post-hoc vetoes.
- 2026-07-03: After the declared selection-aware December gate opens January, the legacy global
  December MSE comparison, paired-day MSE interval, January global MSE comparison, and stressed
  mean bootstrap remain reported diagnostics only. They cannot re-veto the final policy. The final
  replay gate retains the frozen cadence, coverage, stressed-compounding, drawdown, diversity,
  concentration, and execution-validity checks.
- 2026-07-03: The full selection-aware run failed the frozen December gate. Absolute MSE remained
  inside the 1.02 ratio limit (1.007375), but centered MSE worsened from 444.4296 to 448.5624
  bps2 and the model supplied zero preliminary trades on zero active days. All 44,572 row winners
  were BTC/action 1. The selection-aware expected-policy January branch was not scored;
  February-June remained unopened.
- 2026-07-03: Final artifacts are
  `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/summary.json` and
  `docs/research/overwiner-action-utility-report-2026-07-03.md`. The family is rejected at the
  declared candle-only feature/fee/safety contract and remains `NO_TRADE`.
