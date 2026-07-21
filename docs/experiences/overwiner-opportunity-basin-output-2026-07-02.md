# OverWiner Opportunity-Basin Output Design

Status: design complete; implementation and prospective validation pending

Last updated: 2026-07-02

## Compact Summary

The current OverWiner fixed-horizon GRU does not primarily need more independent heads. It needs a
coupled distribution over all ten pair/cash actions and capital-release time, followed by
selection-aware calibration. The proposed project-new synthesis adds Executable Edge Robustness
Volume (EERV), connected-basin persistence, cash-aware regret, post-selection tax, and cross-fitted
capital-slot advantage. No model was trained and operational authority remains `NO_TRADE`.

## Exact Result

| Item | Result |
|---|---|
| Current authoritative outputs | winsorized mean, seven marginal quantiles, `P(net>0)`, `P(net>=30)` per pair/horizon |
| Primary gap | no joint ten-pair uncertainty, action duration, cash comparator, or implementation basin |
| Proposed primitive | 32-64 weighted joint scenario atoms with terminal log return and capital-release delay per action |
| Flagship metric | Per-pair `EERV = sum(weight * positive_part(simultaneous_LCB - buffer))` |
| New geometric metric | persistence of the connected profitable timing/cost component |
| One-slot metric | cross-fitted `enter_vs_wait_advantage` and `capital_lock_cost_bps` |
| Operational decision | `NO_TRADE`; design only |

## Evidence

- Full design: `docs/research/overwiner-opportunity-basin-output.md`
- Active plan: `docs/exec-plans/active/0045-overwiner-opportunity-basin-output.md`
- Existing strategy/result: `docs/research/overwiner-strategy.md`
- Prior preferred stopping design: `docs/research/cdos-30-optimal-stopping.md`
- Causal campaign: `docs/experiences/overwiner-causal-training-2026-07-02.md`

## Parameters And Assumptions

- Base round-trip label cost: 21 bps.
- Proposed extra-cost stresses: 0/5/10/20 bps.
- Proposed delay grid: 0/1/2/3/5 minutes.
- Proposed exit jitter: -3 through +3 minutes.
- Same scenario index must represent the same future across cash and all pair actions.
- Current January and February-June evidence is consumed; promotion needs a newly frozen
  prospective paper period.
- One-minute candles cannot supply executable spread/fill/impact claims.

## What Was Learned

- Aggregate marginal calibration can remain good while argmax-selected tail calibration fails.
- More independent threshold heads multiply incoherence and search degrees of freedom.
- A broad connected conservative-profit region is more credible than one ideal timestamp.
- Cash must be an action so regret detects both the wrong pair and trading when waiting was better.
- Return must be coupled with release time because one fully allocated position has opportunity
  cost.
- `mean_net_bps` should be renamed because it is the mean of a +/-500 bps winsorized target.

## Novelty Boundary

A focused primary-source search found adjacent work in competing risks, decision-focused learning,
conformal risk/decision calibration, cost-aware filtering, and robust optimal stopping. It did not
establish that the exact OverWiner synthesis is unique. Treat EERV plus basin persistence,
selection tax, and capital-slot shadow value as project-new pending a formal review.

## Decision

Keep the current model rejected and `NO_TRADE`. Do not add more authoritative marginal heads.
Implement the target-only opportunity surface, duration-aware tabular model, and joint residual
baseline before considering another deep encoder.

## Next Action

- Build and unit-test the opportunity-surface label generator without changing policy.
- Freeze grid weights and simultaneous calibration before viewing prospective outcomes.
- Validate each family by ablation; retain it only if it improves proper scores and downstream
  selected-action performance under fee/delay stress.
