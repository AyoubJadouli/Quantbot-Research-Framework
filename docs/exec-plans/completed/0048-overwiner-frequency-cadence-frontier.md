# ExecPlan 0048: OverWiner Frequency And One-Capital-Slot Cadence Frontier

Status: completed — frequency expansion rejected; `NO_TRADE`

Date: 2026-07-03

## Objective

Test whether the frozen OverWiner timing predictor can trade materially more often under a
realistic one-capital-slot, non-overlapping replay without converting frequency into larger losses.
The experiment calibrates cadence only, never returns, on December and applies the frozen rules to
January.

This remains consumed development evidence and cannot authorize paper, testnet, or mainnet orders.

## Motivation

The fixed-horizon selector was too sparse, but the timing head's independent January MAP
diagnostic was not too sparse: it selected 70,311 overlapping pair rows and averaged -18.03 bps.
The missing object is a capital-constrained cadence policy, not a lower confidence threshold.

## Frozen Inputs

- December timing predictions:
  `labs/results/overwiner-set-model/full-20260702-v1/predictions-december.npz`
- January timing predictions:
  `labs/results/overwiner-set-model/full-20260702-v1/predictions-january.npz`
- Immutable timing target/price store:
  `data/processed/overwiner-15m-1m-set-v1/`
- Ten pairs, 140 actions, 21 bps base round-trip cost already included.
- No model retraining, threshold return optimization, fallback pair, or February-June access.

## Causal Cadence Policy

At every completed one-minute signal while cash is free:

1. For each pair, use the saved top conditional action and score it as
   `P(opportunity) * P(top_action | opportunity)`.
2. Select the highest-scoring pair, with deterministic pair-order tie breaking.
3. Require `P(opportunity) > 0.5`, then trade only when the joint top-action score meets the
   frozen cadence threshold.
4. Reserve the only capital slot immediately, enter at the action's declared delayed next open,
   exit at its declared close offset, and form the next signal no earlier than that exit close.
5. If the selected pair/action lacks valid execution evidence, abstain; never hindsight-fallback
   to another pair.

## Frequency Calibration

Predeclare target cadences of 1, 2, 4, and 8 completed trades per UTC day. On December, choose the
score threshold whose one-slot replay is closest to each target. Threshold selection uses only
trade count, never return, win rate, drawdown, or January information. Ties prefer the higher
threshold and then fewer trades.

Apply every frozen threshold unchanged to January. Also report the unrestricted 0.5 opportunity
hurdle as a diagnostic, but it cannot alter the cadence rules.

## Metrics And Decision Gate

For December and January report:

- trades and trades per UTC day;
- wins, win rate, summed and compounded net bps;
- mean/median trade net and maximum drawdown;
- occupied exposure, action-duration distribution, symbol concentration;
- +5, +10, and +20 bps additional round-trip stress;
- threshold and achieved-versus-target cadence error.

A cadence is economically supported only if January has at least 30 trades, positive compounded
net return, maximum drawdown at most 500 bps, maximum symbol share at most 50%, and remains positive
under +10 bps stress. Because January is already consumed, even a pass is research-only and still
requires a new prospective paper window. If no cadence passes, the correct answer is that more
frequent trading is not supported by this model.

## Expected Files

- `src/quantbot/ml/overwiner_cadence.py`
- `scripts/evaluate_overwiner_cadence.py`
- `config/overwiner-cadence.research.yaml`
- `tests/unit/test_overwiner_cadence.py`
- result JSON/CSV and durable experience/report updates

## Milestones

- [x] Implement validated prediction/vocabulary loading and one-slot replay.
- [x] Implement count-only December cadence calibration.
- [x] Add non-overlap, fee, stress, tie, and no-fallback tests.
- [x] Run the frozen December/January frontier.
- [x] Record the highest safe cadence or reject frequency expansion.

## Decision Log

- 2026-07-03: Frequency is a constraint, not an optimization target. Never select thresholds by
  realized return.
- 2026-07-03: Use joint top-action probability rather than opportunity probability alone because
  the latter says only that some action may be acceptable.
- 2026-07-03: One pending/held position consumes the single capital slot through its exit close.
- 2026-07-03: Keep all results `NO_TRADE`; current historical periods are already development
  evidence.
- 2026-07-03: No cadence passed. January produced 0.45/0.65/1.13/2.77 trades/day
  for the 1/2/4/8 December targets. Every rule reaching one actual trade/day was net negative;
  unrestricted cadence was 11.29/day and -57.61% compounded.
- 2026-07-03: Every selected action was ID 140 `(delay=5, exit=68)`. Threshold relaxation cannot
  fix the conditional timing-rank collapse; the next model must predict action-specific net-return
  utility and compare it with cash.
- 2026-07-03: Independent recomputation of all 620 stored trade rows found zero score, winner,
  return, or overlap mismatches. The exact unique-threshold formal result supersedes the initial
  approximate audit; its economic rejection is unchanged.
