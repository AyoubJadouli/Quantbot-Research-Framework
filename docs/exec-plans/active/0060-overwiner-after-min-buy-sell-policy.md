# ExecPlan 0060: OverWiner After-Minimum Buy And Sequential Sell Policy

Status: active

Date: 2026-07-05

## Objective

Create a new research-only OverWiner campaign whose buy target marks a pair when a next-open
purchase can reach at least +40 gross basis points at a later next-open within 60 minutes and the
decision lies after the minimum of the centered two-hour `[-60,+60]` low window. Continue the
existing bounded two-epoch false-positive refinement, freeze the chosen buy policy, and only then
train a sell planner on the trades that frozen out-of-fold buy policies actually select.

The sell planner chooses a maximum hold and an optional entry-relative stop from a frozen grid.
All selection, replay, and reports use executable next-open fills and subtract the complete
round-trip cost exactly once. This is a retrospective modelling experiment, not a promise of
profitability and not an order-capable strategy.

## Frozen Interpretation And Leakage Boundary

- A decision at minute `t` uses features available through the completed candle `t` only.
- Entry is `open[t+1]`; candidate exits are `open[t+1+h]` for `h=1..60`.
- The centered label window is `low[t-60:t+61]`, inclusive. Exact minimum ties select the earliest
  occurrence. The decision is "after the minimum" only when that occurrence is in `t-60..t`.
- `buy_label = after_min AND max_h((open[t+1+h]/open[t+1]-1)*10000) >= 40`.
- The centered minimum, future exit prices, best return, and best time are targets only. They can
  never be an input, runtime gate, or replay oracle. Mutating future candles may change labels but
  must not change the decision feature row.
- Forty basis points is the requested gross reachability threshold. It is +19 bps net at the
  primary 21-bps cost, +9 bps at 31 bps, and -1 bp at 41 bps; it is not a guaranteed profitable
  label. Economic selection and reporting always use net returns.
- A split whose next block starts at index `B` admits decisions only through `B-62`; the next 61
  decision rows are purged so every label path ends before the next block.

## Buy Model And Bounded Refinement

- Input is the frozen ten-pair, one-minute, 49-feature current snapshot from Plan 0058.
- A shared compact pair encoder emits, per pair, a buy logit, predicted best gross return,
  conservative return estimate, and a 60-bin acceptable exit-time distribution.
- Fit exactly two epochs per hard-negative round, restart each round from the same deterministic
  initialization, and search at most five declared rounds. Never silently continue epochs.
- Initial class-balanced weights are followed by doubled weights, capped at 16x, only for
  out-of-fold negative rows accepted by the preceding round. Validation and score labels never
  affect mining.
- Select at most one pair at a decision. Cash/abstention remains required by capital preservation;
  the user's high-cadence preference is reported as coverage and trades/day, not implemented as a
  forced losing fallback.
- Threshold candidates are `0.50,0.55,...,0.95,0.975,0.99`; support requires 30 decisions, 15 UTC
  days, and two symbols. If no supported threshold exists, fail closed.

## Temporal Protocol

Use expanding, purged folds so each sell episode comes from a buy policy frozen before that
episode month:

| Fold | Buy fit | Calibration | OOF episode month | Use |
|---|---|---|---|---|
| A | Apr-May 2025 | June 2025 | July 2025 | sell fit |
| B | Apr-Jul 2025 | August 2025 | September 2025 | sell selection |
| C | Apr-Sep 2025 | October 2025 | November 2025 | joint validation |

Within a calibration month, days 1-14 fit a Platt calibrator, day 15 is embargoed, and days 16-end
select the threshold with the frozen support/economic rule. June may select the refinement round;
after June only probability calibration and its threshold are refit.

After November is recorded, refit the frozen buy design on April-November and the frozen sell
design on July/September/November OOF episodes. Within December 1-14, days 1-7 fit the final Platt
calibrator, day 8 is an internal embargo, and days 9-14 select the final threshold using the frozen
support/label-precision rule. December 15 is the outer embargo, and December 16-31 is final joint
evidence only. January-June 2026 is opened once as `POSTHOC_CONSUMED_DIAGNOSTIC` and cannot modify
any choice. A numeric threshold is never reused after refitting a calibrator because its score
scale may have changed.

## Sell Planner And Exact Replay

- Train the sell planner only after the corresponding buy model, calibration, threshold, and OOF
  selected-episode ledger are frozen and hashed. Include every selected episode, including misses
  and false positives; never train on oracle-positive buys alone.
- Freeze the action surface to hold minutes `[5,10,15,30,45,60]` crossed with stops
  `[none,30,60,90,120]` gross bps. The model predicts the complete net-utility surface and chooses
  one `(maximum hold, optional stop)` at entry. This is the first bounded implementation of sell
  duration/stop control; later minute-by-minute stop changes require a new sealed campaign.
- Entry is `open[t+1]`. For an active stop, scan completed candle lows in chronological order. A
  crossing triggers an exit at the following open, not an impossible hindsight fill at the stop.
  Without a crossing, timeout exits at `open[t+1+hold]`. A final-candle crossing shares the timeout
  open and is labelled `stop`.
- The same pure action simulator builds every training target and performs replay. Subtract 21 bps
  once per completed trade, then re-price the immutable trades at 31 and 41 bps without selecting
  new actions.
- Replay has one fully funded long Spot slot, no overlap, leverage, shorting, averaging down, or
  same-open hindsight rotation. Invalid/stale/gapped/schema-mismatched state is cash/`NO_TRADE`.

## Model Selection And Gates

- Require at least 500 July sell-fit episodes and at least 30 validation episodes across two
  symbols, otherwise stop as `INSUFFICIENT_BUY_SELECTED_EPISODES`.
- Compare exactly three sell estimators on September: per-action ridge, shared MLP `64->32`, and
  shared MLP `96->48` with dropout 0.10. Choose on complete-surface Huber error, conservative
  selected-action regret, and sequential net return; do not inspect November to choose.
- On both November and December require positive total log return and mean trade net at 21 and 31
  bps, profit factor above one, at least 30 trades/two symbols, maximum drawdown no worse than 25%,
  no symbol above 35% capital-time exposure, and no sell action above 70% share.
- The learned sell model must beat a fit-only constant action. Report 41-bps stress but do not
  require it for a historical-candidate label.

## Deliverables

- `config/overwiner-after-min-buy-sell.research.yaml`
- `src/quantbot/ml/overwiner_after_min_policy.py`
- `scripts/train_overwiner_after_min_policy.py`
- focused unit/runner tests
- `labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/**`
- a research report and durable experience-memory entry

## Acceptance Checklist

- [ ] Centered future data appear only in labels and never model inputs.
- [ ] Buy entry/exit labels use the exact next-open convention and 61-row purge.
- [ ] Every hard-negative round has exactly two epochs and OOF-only mining.
- [ ] Frozen buy selections, including losses, form the sell dataset.
- [ ] One pure action simulator is shared by sell targets and replay.
- [ ] Stop, timeout, fee-once, no-overlap, and terminal-flat behavior have focused tests.
- [ ] November/December and consumed January-June cannot tune hidden choices.
- [ ] Relevant tests, architecture check, and security check pass.
- [ ] Results, commands, hashes, and negative findings are stored in `docs/experiences/`.

## Decision Log

- 2026-07-05: Treat the centered `[-1h,+1h]` minimum as a hindsight target because it is unknowable
  at decision time. The production-facing feature contract remains causal.
- 2026-07-05: Preserve the user's +0.4% as a gross reachability label and separate it from net
  profitability after fees to avoid silently changing the requested target.
- 2026-07-05: Train the sell model on frozen OOF buy selections, not perfect buys, to represent the
  errors the sell model will actually receive.
- 2026-07-05: Start with a single entry-time duration/stop plan. A dynamically tightened stop is a
  distinct sequential-decision experiment and cannot be honestly validated inside the same
  already-consumed history without another sealed protocol.
