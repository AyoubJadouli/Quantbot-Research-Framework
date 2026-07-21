# ExecPlan 0052: OverWiner Forced 30-Minute Cadence Screen

Status: completed -- forced cadence rejected; `NO_TRADE`

Date: 2026-07-03

## Objective

Test whether any frozen causal selector can support at least one completed spot trade every 30
minutes while remaining profitable after the already-included 21 bps round-trip cost. A schedule
that merely forces 48 losing trades per day is not a solution.

This is post-hoc exploratory research on consumed pre-December months. It cannot authorize paper,
testnet, or mainnet trading. Operational output remains `NO_TRADE` regardless of the diagnostic.

## Capital And Scheduling Contract

- One fully funded capital slot; positions may not overlap.
- One decision and exactly one entry reservation every 30 minutes, including all UTC days.
- Every eligible action must have `actual_exit_offset_minutes <= 29`, so the slot is free before
  the next decision at minute 30.
- Entries use the delayed next open and exits use the declared future close.
- Realized target is `10,000 * (exit close / delayed entry open - 1) - 21` bps. The 21 bps cost is
  subtracted exactly once. A separate 10 bps stress is reported after selection.
- Any invalid price, missing pair, stale row, target-boundary breach, overlap, or missed slot fails
  the policy rather than silently lowering cadence.
- Every selected exit row must precede the next scheduled decision row, and every sequential
  equity factor must remain positive and finite. There are no fallbacks or abstentions.

The cadence requirement is exactly 48 trades per complete UTC day, not an average produced by
bursts and idle days.

## Hard Data Boundary And Folds

- Numeric ceiling remains row 351360, `2025-12-01T00:00:00Z`, exclusive.
- December and January remain unopened.
- Frozen checkpoint fit ranges remain those of Plan 0051, with a 68-minute train/validation purge.
- Validation uses every 30th minute over complete months:

| Fold | Validation decisions | Expected trades |
|---|---:|---:|
| July 2025 `[131040, 175680)` | 1,488 | 1,488 |
| September 2025 `[220320, 263520)` | 1,440 | 1,440 |
| November 2025 `[308160, 351360)` | 1,440 | 1,440 |

The final November decision is row 351330 and every eligible exit must be at or before row 351359.
Fit-only constants use the identical 4,096 deterministic fit positions stored by Plan 0051.
Scalers and GRU weights come from the corresponding frozen Plan 0051 checkpoints.

## Frozen Policies

Exactly six causal policies are screened. No seventh policy or parameter repair may be added after
any real validation return is visible.

1. `small_gru_argmax`: choose the pair/action with maximum frozen small-GRU expected net among
   eligible actions, even when every prediction is below cash. Ineligible actions are masked
   before the argmax; an all-action choice followed by fallback is forbidden.
2. `fit_constant_argmax`: choose the single pair/action with the highest fit-only mean net surface.
3. `return15_momentum`: choose the pair with the largest causal 15-minute return at decision time,
   then that pair's fit-only best eligible action.
4. `return15_reversal`: choose the pair with the smallest causal 15-minute return, then its
   fit-only best eligible action.
5. `return60_momentum`: the analogous largest causal 60-minute return selector.
6. `return60_reversal`: the analogous smallest causal 60-minute return selector.

Ties use lowest pair index then lowest action ID. Policies never inspect validation targets before
selection. Pair return features are read only from the current completed feature row in the causal
feature store, never reconstructed from execution prices. Fit-only action means use the same
`[-500, +500]` bps clipping as the model loss and prior constant baseline.

For interpretation only, report the hindsight best eligible pair/action in each slot and the
fraction of slots containing any positive post-21-bps outcome. This oracle is an unattainable
ceiling, is not one of the six policies, and can never pass the gate or become a strategy.

## Frozen Economic Gate

Each policy is evaluated on the identical 4,368 scheduled trades. A policy is only a diagnostic
candidate if all conditions hold:

- exactly 48 valid, non-overlapping trades on every one of the 91 UTC days;
- pooled mean return after the included 21 bps and an additional 10 bps stress is above zero;
- the one-sided 99.1667% UTC-day cluster-bootstrap lower bound for stressed mean net return is
  above zero, using 10,000 resamples and seed `20260772` (Bonferroni for six policies);
- stressed mean net return and stressed compounded return are positive in all three folds;
- base-cost maximum drawdown is at most 1,000 bps in every fold under normalized full-slot replay;
- no symbol exceeds 35% of trades;
- all predictions, prices, returns, metrics, hashes, and checkpoint replays are finite and valid.

The gate is deliberately stricter than finding a positive hindsight sum. At 48 trades/day, cost
fragility or one-month concentration is not capital-preserving evidence.

## Terminal Conditions

- If no policy passes, record `NO_FEE_POSITIVE_30MIN_CADENCE`, retain `NO_TRADE`, and stop forcing
  candle-only trade quotas.
- If a policy passes, record `EXPLORATORY_30MIN_SIGNAL_REQUIRES_PROSPECTIVE_CONFIRMATION`, retain
  `NO_TRADE`, and require a new predeclared prospective microstructure shadow period.
- Do not open December or January, relax the 21+10 bps economics, add policies, change action
  eligibility, or tune the cadence after seeing results.

## Expected Files

- `src/quantbot/ml/overwiner_cadence30.py`
- `scripts/evaluate_overwiner_cadence30.py`
- `config/overwiner-cadence30.research.yaml`
- focused tests
- `labs/results/overwiner-cadence30/**`
- a research report and experience-memory update

## Milestones

- [x] Implement pure scheduling, policy, performance, and bootstrap invariants.
- [x] Implement the bounded checkpoint/data runner and frozen configuration.
- [x] Pass static checks, validate-only, and a synthetic smoke run.
- [x] Run the six policies once on all 4,368 scheduled decisions.
- [x] Independently audit selections, fees, overlaps, hashes, and gates.
- [x] Record the result and close the plan.

## Decision Log

- 2026-07-03: The user's minimum cadence is interpreted as one non-overlapping completed entry
  reservation per 30-minute slot, not a daily average. This prevents overlapping long holds from
  pretending one capital slot traded more frequently than it could.
- 2026-07-03: Existing frozen models and deterministic heuristics are reused instead of training
  another capacity variant. The question is whether relative ranking contains enough edge to pay
  21 bps at 48 trades/day, not whether a quota can mechanically create trades.
- 2026-07-03: The bounded implementation retained 76 actions with exits at most 29 minutes and
  evaluated exactly 4,368 slots per policy. Twenty-two focused tests, Ruff, strict mypy,
  architecture checks, validate-only, and the final source-matched smoke passed before the full
  run. Late-November targets were materialized only for eligible actions and ended at row 351359.
- 2026-07-03: All six policies achieved exactly 48 non-overlapping trades/day. None was
  fee-positive. The small GRU was best at +1.037 gross bps and -19.963 net bps per trade after 21
  bps; normalized full-slot compounding was -99.9843%. Every policy was negative in every month
  and failed the stressed and drawdown gates.
- 2026-07-03: The interpretation-only hindsight oracle found a positive net21 outcome in 4,006 of
  4,368 slots, but only by choosing after seeing 760 outcomes per slot. This confirms that the
  obstacle is causal identification before entry, not mechanical opportunity existence.
- 2026-07-03: Two independent audits reconstructed all 26,208 trade rows with zero mismatches and
  verified selections, delayed-open/close prices, fee/stress accounting, cadence, non-overlap,
  metrics, gates, checkpoints, boundaries, and hashes. Final evidence is
  `labs/results/overwiner-cadence30/full-20260703-v1/summary.json`; terminal status is
  `NO_FEE_POSITIVE_30MIN_CADENCE` and operational `NO_TRADE`.
