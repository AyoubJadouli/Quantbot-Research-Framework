# ExecPlan 0046: OverWiner Hybrid Recurrent And Set-Valued Output Campaign

Status: completed -- hybrid recipes rejected; set-valued bridge accepted for the next campaign

Date: 2026-07-02

## Objective

Test whether a causal hybrid GRU/LSTM encoder improves the existing OverWiner marginal and
cross-pair forecasts, while preparing a set-valued timing head that learns any acceptable
anchor-plus-five buy/sell point rather than one exact hindsight timestamp.

The campaign is research-only. It cannot authorize paper, testnet, or mainnet orders.

## Context

The epoch-eight three-seed GRU is the current marginal candidate. Relative to the original
three-epoch ensemble it improved consumed February-June pinball and probability Brier scores, but
slightly worsened point MAE. Its validation-tuned diagnostic was sparse, concentrated, and became
negative under +10 bps extra friction. The current joint candidate improves proper scores with a
Gaussian copula but undercovers its nominal q90 regret bound.

The target pipeline now provides a set per row/pair containing one anchor plus at most five
nearby/later alternatives that remain net-positive after 21 bps and within 20 bps of the anchor.
The next encoder should therefore support both the existing distributional comparison and a future
multi-positive timing head.

## Scope

- Add three causal recurrent variants behind the unchanged distributional heads:
  - parallel GRU/LSTM with learned gated fusion;
  - GRU followed by LSTM with residual normalization;
  - LSTM followed by GRU with residual normalization.
- Preserve legacy GRU/LSTM outputs and recurrent-state compatibility.
- Add an action vocabulary over distinct `(entry_delay, actual_exit_offset)` cells plus an explicit
  `NO_OPPORTUNITY` action.
- Add numerically stable set-valued categorical likelihood that rewards total probability assigned
  to any retained acceptable point.
- Compare a legacy epoch-eight GRU control and the three hybrids under identical data, loss,
  chronology, seeds, costs, purges, and CPU limits.
- Refit only the December-selected architecture, then score January and the already-consumed
  February-June comparison without using either to repair the architecture.

## Non-Goals

- No claim that a hybrid architecture guarantees profitability.
- No exact-anchor classification, future winner feature, or exact-peak runtime output.
- No tuning against the consumed February-June results.
- No live inference integration or broker-native request.
- No model-derived spread, slippage, fill, or halal-status claim.

## Architecture Contract

Every model consumes the existing causal `[time, 10 pairs, 44 features]` panel and emits the
unchanged per-pair/per-horizon mean, seven ordered quantiles, `P(net>0)`, and coherent
`P(net>=30)`. This keeps the first architecture comparison apples-to-apples.

Hybrid recurrent state is explicit and recursive so chunked inference must exactly match one-pass
inference. Future feature mutations must never change earlier predictions. The parallel fusion gate
is learned only from the two causal branch outputs at the same completed timestamp.

The set-valued timing contract is separate:

```text
actions = [NO_OPPORTUNITY, (entry_delay, exit_offset), ...]
loss = -log(sum(softmax(logits)[acceptable_actions]))
```

An empty point set maps only to `NO_OPPORTUNITY`. A non-empty set maps every retained point and does
not give the anchor special status. This head is not authoritative until a full leakage-safe target
store and prospective validation exist.

## Bounded Experiment

- Search candidates: epoch-eight GRU control, parallel hybrid, GRU-to-LSTM, LSTM-to-GRU.
- Maximum epochs: 8; epoch patience: 2; minimum delta: 0.00005.
- Run all four declared candidates; no campaign-patience shortcut.
- Architecture selection: April-November train, December proper distributional loss.
- Final refit: April-December, initially one seed; expand to three seeds only if the hybrid beats
  the control on December and January proper scores.
- Policy validation: January, with the existing 1,536 fixed rule frontier and fail-closed gates.
- Consumed diagnostic: February-June, clearly labelled development-only.
- Base round-trip cost: 21 bps; stress: +1/+2/+5/+10/+20 bps.

## Acceptance Criteria

- All five architectures pass output-shape, monotone-quantile, future-causality, carried-state, and
  serialization tests.
- Hybrid state cannot be confused with a legacy GRU/LSTM state.
- Set-valued action encoding is deterministic, deduplicated, and maps empty sets to cash/no-action.
- Set likelihood is finite, differentiable, and invariant to which acceptable point is labelled
  anchor.
- A hybrid is called more accurate only if it improves the common December objective and paired
  January proper scores; consumed February-June is corroboration, not a repair surface.
- Promotion still requires a new prospective paper period, supported selected-tail calibration,
  concentration control, and positive fee/delay stress.
- Every failed gate remains `NO_TRADE`.

## Files Expected To Change

- `src/quantbot/ml/overwiner_model.py`
- `src/quantbot/ml/overwiner_training.py`
- `scripts/train_overwiner_models.py`
- `src/quantbot/ml/overwiner_set_valued.py`
- `config/overwiner-hybrid.research.yaml`
- focused unit tests
- OverWiner research and experience documents

## Milestones

- [x] Implement the three hybrid recurrent paths and recursive states.
- [x] Implement the action vocabulary and set-valued likelihood.
- [x] Pass focused causality/state/loss tests and static checks.
- [x] Run one-epoch shape/training smoke for every hybrid.
- [x] Run bounded December architecture selection.
- [x] Refit and compare the winning candidate.
- [x] Record results, negative evidence, and final `NO_TRADE`/candidate decision.

## Decision Log

- 2026-07-02: Keep the first comparison on the existing fixed-horizon distributional outputs so an
  architecture improvement is distinguishable from a target change.
- 2026-07-02: Use multi-positive set likelihood for the timing target; do not classify the exact
  future anchor.
- 2026-07-02: Retain a legacy epoch-eight GRU control in the same campaign.
- 2026-07-02: Treat January and February-June as consumed development evidence; a prospective
  paper window remains mandatory.
- 2026-07-02: All five encoders passed causal, carried-state, checkpoint, lint, and strict-type
  checks. A real-data one-epoch smoke completed all four campaign candidates and preserved the
  fail-closed `NO_TRADE` result; the smoke is pipeline evidence only, not model selection.
- 2026-07-02: The parallel hybrid won December by only 0.00006491 loss. A same-seed January replay
  then worsened pinball by 0.01433454 bps, positive Brier by 0.00046097, and 30-bps Brier by
  0.00019230. Reject the hybrid, skip the three-seed expansion, and do not inspect February-June
  to repair it. Retain the GRU research candidate and operational `NO_TRADE`.
