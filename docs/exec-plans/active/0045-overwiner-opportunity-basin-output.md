# ExecPlan 0045: OverWiner Opportunity-Basin Output Contract

Status: active; initial implementation/precision campaign complete, prospective validation pending

Date: 2026-07-02

## Objective

Replace the current collection of mostly marginal fixed-horizon heads with a coherent,
selection-aware research output for one-slot Spot allocation. The proposed contract must answer
four questions without using hindsight winner labels:

1. Which action has conservative value relative to waiting?
2. How much winner's-curse regret remains after selecting the best of ten pairs?
3. Does the apparent edge survive small entry, exit, and cost implementation errors?
4. How much option value is lost while the only capital slot remains occupied?

The result remains research and paper-only. It cannot authorize a live or Binance mainnet order.

## Scope

- Audit parameters that can be derived from the existing seven quantiles, three-seed ensemble,
  and realtime validity state without retraining.
- Specify a coupled distributional semi-Markov primitive containing joint action outcomes and
  capital-release time.
- Define the Executable Edge Robustness Volume (EERV) and related opportunity-basin parameters
  across predeclared entry delay, exit jitter, and friction stresses.
- Define out-of-fold selection-tax, cash-aware regret, and capital-slot advantage outputs.
- Specify a compact realtime decision certificate rather than exporting large scenario tensors.
- Define leakage-safe labels, purges, scoring, ablations, and prospective promotion gates.
- Record what cannot be inferred from one-minute candles.

## Non-Goals

- No assertion that the proposal is globally novel; a focused literature check cannot establish
  that nobody has previously considered the same combination.
- No new model training, threshold tuning, backtest, or performance claim in this design task.
- No independent probability head for every desired threshold.
- No future winner, exact peak, or hindsight-best action as an authoritative target.
- No candle-derived claim about spread, queue position, fill probability, market impact, hidden
  liquidity, exchange outage risk, or current halal eligibility.
- No mainnet/testnet order path, credentials, broker request, or model-issued order.

## Context

The completed OverWiner GRU emits a winsorized mean, seven ordered marginal quantiles,
`P(net>0)`, and a coherent product for `P(net>=30)` for each pair and fixed horizon. Aggregate
calibration was good, but calibration deteriorated in the tiny selected tail and zero January rule
passed all gates. The rejected frozen diagnostic then lost after the included 21 bps cost in the
February-June window. Adding more marginal thresholds would not repair the selection problem.

The one-position portfolio creates a second omission: return and position duration are jointly
important. Holding a weak position consumes the option to take a better future opportunity. A
proper action value therefore needs both terminal log return and time until capital becomes free.

The first implementation campaign confirmed that the selected GRU had been undertrained: extending
the identical architecture selected epoch eight instead of three and improved marginal pinball and
probability scores. It did not improve economic selection. A joint Gaussian-copula baseline then
improved cross-pair proper scores but missed its q90 regret-coverage requirement. Both remain
development-only and `NO_TRADE`.

## Proposed Authoritative Primitive

`OverWinerActionDistributionV2` is a weighted set of coupled scenarios:

```text
action_ids[A]
scenario_weight[S]                         sum = 1
terminal_log_return[S, A]
capital_release_delay_minutes[S, A]
valid_action[A]

model_id
calibration_id
cost_model_id
support_snapshot_id
```

The same scenario index represents the same possible market future for every action. Flat-state
actions are `WAIT_ONE_MINUTE` and `ENTER_<PAIR>`. Open-state actions are `EXIT_NOW` and
`HOLD_ONE_MINUTE`. `EXIT_NOW` is inserted from the current executable paper price rather than
predicted. Suggested initial capacity is 32-64 weighted atoms, compared first with a simpler
out-of-fold residual bootstrap or low-rank factor-copula baseline.

All probabilities, quantiles, expected shortfall, best-pair probability, and regret are derived
from this one coupled object. Independent event heads may remain auxiliary losses, but they are not
authoritative policy values.

## Executable Opportunity Basin

For pair `i` and diagnostic implementation cell `x=(entry delay d, hold h, exit jitter j,
extra cost c)`:

```text
r_x(t) = 10,000 * (close[i, t+d+h+j] / open[i, t+d+1] - 1) - 21 - c
```

The initial predeclared grid is:

- entry delay `d in {0, 1, 2, 3, 5}` minutes;
- hold `h in {5, 15, 30, 60}` minutes for the fixed-exit baseline;
- exit jitter `j in {-3, -2, -1, 0, 1, 2, 3}` minutes where the resulting exit is valid;
- extra round-trip friction `c in {0, 5, 10, 20}` bps.

Use out-of-fold block calibration to form a simultaneous conservative lower surface `L_x`, not a
separate marginal confidence claim for every cell. With predeclared cell weights `w_x` and required
buffer `b`, define:

```text
EERV_i(b) = sum_x w_x * max(L_i,x - b, 0)
```

EERV is computed separately for every pair and is large only when conservative surplus is both
positive and broad. It does not pool another pair's profitable cells into the selected pair's
score. A one-cell hindsight spike has near-zero volume. The related topological parameter is
`basin_persistence_bps`: raise the required buffer and measure how long the connected profitable
component containing the proposed action survives. This distinguishes a harvestable plateau from
an isolated, timing-fragile peak.

## New Output Parameters

### Derivable now without retraining

- `winsorized_mean_net_bps`, explicitly renaming the current clipped-target mean;
- `q10_fee_headroom_bps`, `iqr_bps`, lower/upper tail widths, and quantile-skew proxy;
- `top_two_q10_margin_bps`, labelled descriptive rather than jointly calibrated;
- `positive_horizon_count` and horizon-sign consensus;
- ensemble median, dispersion, and selected-pair seed agreement when per-seed forecasts exist;
- feature age, gap count, schema/model/calibration hashes, and explicit abstention reasons.

### Derived from the opportunity basin

- `simultaneous_lcb_bps`;
- `executable_edge_robustness_volume`;
- `robust_positive_fraction`;
- `execution_robustness_radius_minutes`;
- `profitable_component_size` and `basin_persistence_bps`;
- `delay_half_life_minutes`, `maximum_safe_delay_minutes`, and `entry_urgency_bps`;
- `exit_plateau_width_minutes` and longest consecutive profitable exit run;
- `friction_headroom_bps` and `cost_flip_point_bps`;
- `implementation_regret_q90_bps`.

### Derived only from coupled cross-pair scenarios

- `p_pair_is_best` and `p_pair_within_delta_of_best`;
- cash-aware `expected_regret_bps` and `regret_q90_bps`;
- `selection_tax_bps`, estimated after applying the identical ten-pair selection on strictly
  out-of-fold calibration predictions;
- `pair_switch_probability_under_perturbation`;
- lower quantile of selected action advantage over `WAIT_ONE_MINUTE`.

Cash is an action. Scenario regret is therefore:

```text
regret(selected) = max(value(WAIT), max_pair value(ENTER_pair)) - value(selected)
```

This penalizes both choosing the wrong pair and trading when cash was better.

### Capital-slot parameters

The first conservative version subtracts a train/calibration-only reservation price per occupied
minute. The preferred cross-fitted version estimates:

```text
Q_enter(a) = terminal_log_return(a) + V_flat^-k(t + release_delay(a) + 1)
Q_wait     = V_flat^-k(t + 1)
enter_vs_wait_advantage(a) = Q_enter(a) - Q_wait
```

For an open position, the analogous outputs are `hold_vs_exit_advantage`,
`capital_release_q10/q50/q90_minutes`, and `capital_lock_cost_bps`. `V_flat^-k` must be learned on
other contiguous time folds; same-fold continuation choice and valuation would recreate
maximization bias. Do not substitute raw bps/minute.

## Compact Realtime Contract

Large scenario tensors remain internal research artifacts. The strategy-facing output is a signed
and versioned decision certificate:

```json
{
  "schema": "overwiner.action-distribution.v2",
  "as_of": "UTC timestamp after a completed 1m candle",
  "authority": "research_signal_only",
  "model_id": "...",
  "calibration_id": "...",
  "cost_model_id": "fixed-21bps-plus-stress-v1",
  "support_snapshot_id": "...",
  "candidates": [
    {
      "symbol": "BTCUSDT",
      "selected_action_lcb_bps": 0.0,
      "enter_vs_wait_advantage_lcb_bps": 0.0,
      "p_within_20_bps_of_best": 0.0,
      "regret_q90_bps": 0.0,
      "selection_tax_bps": 0.0,
      "capital_release_q90_minutes": 0.0,
      "capital_lock_cost_bps": 0.0,
      "executable_edge_robustness_volume": 0.0,
      "robust_positive_fraction": 0.0,
      "execution_robustness_radius_minutes": 0.0,
      "basin_persistence_bps": 0.0,
      "friction_headroom_bps": 0.0,
      "seed_agreement": 0.0,
      "effective_calibration_blocks": 0,
      "ood_score": 0.0
    }
  ],
  "decision": {
    "action": "NO_TRADE",
    "selected_symbol": null,
    "valid_until": "...",
    "failed_gates": ["non_positive_advantage_lcb"]
  }
}
```

The certificate can only become a `SignalProposal`. Screening eligibility, staleness, model/schema
match, cost-model readiness, and reconciliation remain external fail-closed gates.

## Leakage-Safe Labels And Training

- Create all action outcomes, not a winner class. Keep every action for every valid decision row.
- Keep every row from one entry/open-position episode in the same contiguous fold.
- Purge at least the maximum future timestamp referenced by delay, hold, and jitter; calculate the
  boundary from the grid to avoid an off-by-one assumption.
- Learn open-state continuation from causal elapsed time, remaining time, entry price, executable
  paper PnL, observed MFE/MAE, protected floor, and current market state.
- Cross-fit the continuation policy and flat-state value function. A fold may not choose and value
  its own continuation.
- Train coupled scenarios with a multivariate proper score such as energy score, marginal CRPS,
  and a proper duration loss. Compare with a non-neural joint residual baseline before adding a
  deep scenario head.
- Use log return internally because sequential returns compose. A non-positive wealth factor is a
  fail-closed ruin observation, never silently clipped.

### Set-valued near/later point targets

For every complete row and pair, retain the best baseline-cost cell as a teacher anchor and at most
five distinct alternatives. An alternative must remain strictly net-positive after 21 bps, stay
within 20 bps of the anchor, and be either locally close (+/-1 entry and +/-3 exit minutes) or no
earlier on both coordinates. Equivalent hold/jitter encodings of the same entry/exit timestamps are
deduplicated. This target never selects a pair.

The training loss should score the acceptable set, for example
`-log(sum(probability[action] for action in acceptable_set))`, rather than classify the exact
anchor. A stricter configurable 30-net-bps floor is preferred for the next experiment because a
barely positive candle target cannot cover unmodelled execution costs.

## Validation And Falsification

The existing January selection window and February-June locked period have already influenced
project decisions. They may be used for development diagnostics but not relabelled as a pristine
test. Freeze this design before a new prospective period.

Required comparisons:

1. Existing fixed-horizon q10 rule and `NO_TRADE`.
2. Coherent marginal distribution without joint scenarios.
3. Joint scenarios without EERV.
4. Joint scenarios plus EERV.
5. Full output with capital-slot advantage.

Required evidence:

- marginal CRPS/pinball/coverage plus multivariate energy and variogram scores;
- simultaneous opportunity-surface coverage under contiguous block calibration;
- selected-action Brier/calibration, advantage-quantile coverage, and realized cash-aware regret;
- randomized delay, worst grid delay, exit jitter, and +5/+10/+20 bps friction stress;
- block-bootstrap confidence bounds and month/symbol/regime concentration;
- enough independent effective blocks and selected trades to support tail claims;
- predeclared multiple-comparison control for any output-family search;
- an untouched prospective paper period with no threshold repair.

Promotion requires a positive conservative advantage over waiting, positive simultaneous lower
surface after selection tax and unmodelled-cost buffer, stability across the implementation basin,
and proper-score performance no worse than the simpler baseline. Any failed validity, support,
calibration, cost, compliance, or stability check yields `NO_TRADE`.

## What One-Minute Candles Cannot Supply

One-minute OHLCV cannot identify the true bid/ask spread, queue position, passive fill probability,
hidden liquidity, market impact, order acknowledgement delay, or exact within-candle event order.
Those require timestamped L2/trade/execution telemetry and a separately calibrated cost/fill model.
Halal status is a governed screening input, not an ML target. Until those sources exist, the 21 bps
label plus stress grid remains an optimistic paper approximation.

## Research Basis And Novelty Boundary

The design combines ideas that individually have precedent: competing-risk event-time modelling,
decision-focused learning, conformal risk/decision calibration, cost-aware filtering, and robust
optimal stopping. A focused search did not reveal the exact combination of a joint ten-pair action
distribution, connected implementation basin, post-selection tax, and capital-slot shadow value.
That makes it project-novel, not proven globally novel. A publication claim would require a formal
systematic literature and patent review.

Primary references:

- DeepHit, joint event-time and competing-risk distributions:
  <https://ojs.aaai.org/index.php/AAAI/article/view/11842>
- Smart Predict-then-Optimize, downstream decision loss:
  <https://arxiv.org/abs/1710.08005>
- Conformal Risk Control: <https://arxiv.org/abs/2208.02814>
- Conformal Decision Theory: <https://arxiv.org/abs/2310.05921>
- Cost-aware walk-forward filtering for Bitcoin forecasts: <https://arxiv.org/abs/2606.00060>
- Risk-aware optimal stopping under model uncertainty: <https://arxiv.org/abs/1405.2240>

## Milestones

- [x] Audit existing output heads and separate derived values from missing primitives.
- [x] Review adjacent primary research and state the novelty boundary.
- [x] Specify the coupled action/duration primitive and compact certificate.
- [x] Specify EERV, connected-basin, selection-tax, regret, and capital-slot parameters.
- [x] Record leakage, validation, execution-data, and safety constraints.
- [x] Build a target-only opportunity-surface generator and unit tests.
- [x] Add one anchor plus up to five near/later net-positive target points.
- [x] Build and score a joint Gaussian-copula residual baseline.
- [x] Continue the frozen GRU to validation-selected convergence and compare proper scores.
- [ ] Build strict training-period OOF forecasts and a duration-aware tabular baseline.
- [ ] Implement the versioned internal scenario and external certificate schemas.
- [ ] Freeze thresholds and run prospective paper validation.

## Acceptance Criteria For Implementation

- The authoritative output is one coherent coupled action distribution; redundant levels are
  derived and numerically coherent.
- Same scenario atoms couple every pair and cash so best-action probability and regret are valid.
- Duration and future flat-state value are cross-fitted, with fold grouping and purges asserted.
- EERV and persistence use predeclared grid weights and simultaneous block calibration.
- The realtime certificate includes lineage, expiry, support, and explicit failed gates.
- Candle-only and L2-dependent claims are separated in schema and documentation.
- Every invalid or unsupported state produces `NO_TRADE` and no broker-native request.

## Initial Implementation Evidence

- Marginal candidate: epoch-eight, three-seed GRU ensemble. Against the old ensemble on consumed
  February-June data, mean pinball improved `8.185423 -> 8.123132` bps, positive Brier improved
  `0.142290 -> 0.141513`, and 30-bps Brier improved `0.057440 -> 0.057119`; MAE worsened by
  0.05261 bps.
- Rejected marginal diagnostic: 11 trades, six wins, +85.078 summed bps; +30.078 at +5 bps extra
  friction and -24.922 at +10 bps. January supplied two trades and 81.8% of test trades were BNB.
- Joint candidate: original marginal ensemble plus a 64-atom Ledoit-Wolf Gaussian copula. Energy,
  variogram, best-action Brier, and regret CRPS improved, but nominal q90 regret coverage was
  0.869686.
- Target smoke: among 14,920 complete real-candle row/pairs, 11,271 had a positive anchor set and
  averaged 3.64 additional points; a 30-net-bps floor retained 6,716 and averaged 3.34.
- Frozen decision: `labs/results/overwiner-precision/final-candidate-decision-20260702.json`.
- Operational action: `NO_TRADE`.

## Decision Log

- 2026-07-02: Do not multiply independent heads; derive thresholds and risk summaries from a
  coherent primitive.
- 2026-07-02: Treat ten-pair selection bias as a first-class output through coupled scenarios,
  regret, and an out-of-fold selection tax.
- 2026-07-02: Introduce EERV and basin persistence to prefer broad, implementation-tolerant edges
  over needle-like oracle peaks.
- 2026-07-02: Model capital-release duration jointly with return because OverWiner has only one
  portfolio slot.
- 2026-07-02: Retain a set of one anchor plus five near/later points so training can reward a
  profitable timing region instead of one exact future timestamp.
- 2026-07-02: Epoch eight improves marginal proper scores. One seed loses 673.53 bps; the final
  three-seed consumed diagnostic makes 85.08 bps but has only two January selections, 82% BNB
  concentration, and fails +10 bps friction. Forecast precision cannot override policy gates.
- 2026-07-02: The Gaussian copula improves every listed joint aggregate score, but q90 regret
  coverage is only 86.97%; keep it research-only.
- 2026-07-02: Retain `NO_TRADE`; no completed experiment supports active promotion.
