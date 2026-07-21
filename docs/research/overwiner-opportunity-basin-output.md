# OverWiner Opportunity-Basin Output Design

Status: research proposal; no model promotion or new backtest

Date: 2026-07-02

## Conclusion

More output parameters are possible, but simply adding probability heads is unlikely to solve the
observed failure. The current model was calibrated in aggregate and still failed after selecting a
tiny apparent tail. The missing information is joint and decision-specific: uncertainty across all
ten pair choices, value relative to waiting, robustness to implementation error, and time until the
only capital slot becomes free.

The proposed upgrade is `OverWinerActionDistributionV2`, a coupled scenario distribution over
actions and capital-release time. From it, the policy derives a compact **opportunity-basin
certificate**. Its central new statistic is **Executable Edge Robustness Volume (EERV)**: the
weighted conservative surplus that survives an entry-delay, exit-jitter, and cost-stress
neighbourhood. The companion `basin_persistence_bps` asks whether the profitable region remains a
connected plateau as the required safety buffer rises.

This is a project-new synthesis. It is not defensible to claim that nobody has ever considered it.

## Why The Existing Outputs Are Not Enough

The executed GRU predicts, for each pair and 5/15/30/60-minute horizon:

- the mean of a target winsorized to +/-500 bps;
- seven ordered marginal quantiles;
- `P(net>0)`;
- `P(net>=30) = P(net>0) * P(net>=30 | net>0)`.

These describe marginal outcomes. They do not state whether BTC and ETH errors rise together,
whether the selected maximum is mostly noise, how regrettable the selected pair is relative to
cash, or how long the trade blocks the next opportunity. Those omissions matter because OverWiner
chooses one maximum from ten candidates and holds one fully allocated position at a time.

The January aggregate `P(net>0)` calibration was good, while the three selected diagnostic trades
had poor tail calibration and no rule passed all gates. This is direct evidence that another stack
of marginal event probabilities is not the first missing component.

## One Primitive, Many Derived Parameters

The internal primitive should be a weighted set of 32-64 joint scenario atoms:

```text
scenario_weight[S]
terminal_log_return[S, action]
capital_release_delay_minutes[S, action]
valid_action[action]
```

For a flat state, actions are cash/wait and one entry action per eligible pair. For an open state,
actions are deterministic `EXIT_NOW` and uncertain `HOLD_ONE_MINUTE`. The same scenario index is
shared across actions, preserving cross-pair dependence.

From this object, derive all quantiles, expected shortfall, threshold probabilities, probability of
being best, action advantage, and regret. This eliminates contradictions such as a separately
learned 30-bps probability disagreeing with the learned quantile CDF. A quantile function or joint
scenario set is authoritative; classification heads are training auxiliaries only.

## The Opportunity Basin

For pair `i`, entry delay `d`, planned hold `h`, exit jitter `j`, and extra friction `c`, construct a
counterfactual paper outcome:

```text
r(i,d,h,j,c,t) =
    10,000 * (close[i,t+d+h+j] / open[i,t+d+1] - 1) - 21 - c
```

The grid is deliberately small and predeclared:

| Axis | Initial values | Meaning |
|---|---|---|
| Pair | 10 fixed research pairs | selection perturbation |
| Entry delay | 0, 1, 2, 3, 5 minutes | latency/missed-entry tolerance |
| Planned hold | 5, 15, 30, 60 minutes | fixed-exit baseline |
| Exit jitter | -3 through +3 minutes | timing tolerance |
| Extra cost | 0, 5, 10, 20 bps | unmodelled friction stress |

For each pair `i`, build a simultaneous lower-confidence surface `L_i,x` across its implementation
cells `x=(d,h,j,c)` using contiguous out-of-fold calibration blocks. For normalized, predeclared
weights `w_x` and safety buffer `b`:

```text
EERV_i(b) = sum_x w_x * positive_part(L_i,x - b)
```

Unlike an oracle maximum, pair-specific EERV rewards a broad surface without borrowing profitable
cells from another pair. If the forecast is profitable only at one exact minute or only at the
assumed 21 bps cost, its robustness volume collapses. Cross-pair coupling is evaluated separately
through regret, best-pair probabilities, and perturbation stability.

The most unusual extension is to treat this surface geometrically:

- `execution_robustness_radius_minutes`: largest timing neighbourhood whose simultaneous lower
  surface remains above the buffer;
- `profitable_component_size`: connected profitable cells around the candidate;
- `basin_persistence_bps`: how far the safety threshold can rise before that connected component
  disappears;
- `pair_switch_probability_under_perturbation`: how often small admissible perturbations change the
  preferred pair;
- `needle_risk`: one minus the fraction of nearby cells in the profitable component.

This turns “is the forecast positive?” into “is the opportunity realistically harvestable?”

## Selection-Aware Parameters

Marginal pair quantiles cannot produce a valid `P(pair is best)` because their residual dependence
is unknown. The initial benchmark should couple current out-of-fold residuals with a low-rank
factor bootstrap or copula. A neural joint scenario head is justified only if it improves
multivariate proper scores and downstream selection calibration.

For every scenario, include cash in the choice set:

```text
best_value = max(value(WAIT), value(ENTER_BTC), ..., value(ENTER_TRX))
regret(a)  = best_value - value(a)
```

Useful derived outputs are:

- `p_pair_is_best`;
- `p_pair_within_20_bps_of_best`;
- `expected_regret_bps` and `regret_q90_bps`;
- `selected_advantage_q10_bps` over waiting;
- `top_two_advantage_gap_bps`;
- `selection_tax_bps`.

`selection_tax_bps` is estimated by applying the complete ten-pair selection rule to strictly
out-of-fold calibration forecasts, then measuring optimism in the selected value. It must be
subtracted after selection:

```text
safe_edge = selected_lower_value - selection_tax - unmodelled_cost_buffer
```

This directly addresses the winner's curse that aggregate calibration did not catch.

## Capital Has A Shadow Price

The portfolio has one capital slot. Expected PnL alone cannot distinguish a five-minute trade from
a sixty-minute trade that has the same terminal result. A weak long hold also destroys the option
to accept later opportunities.

The clean output is a joint return/release-time distribution and a cross-fitted advantage over
waiting:

```text
Q_enter(a) = L_a + V_flat^-k(t + D_a + 1)
Q_wait     = V_flat^-k(t + 1)
entry_advantage(a) = Q_enter(a) - Q_wait
```

`L_a` is terminal log return, `D_a` is capital-release delay, and `V_flat^-k` is a future flat-state
value learned without the row's contiguous time fold. The same construction gives
`hold_vs_exit_advantage` for open positions. It yields:

- `capital_release_q10/q50/q90_minutes`;
- `capital_lock_cost_bps`;
- `enter_vs_wait_advantage_lcb_bps`;
- `hold_vs_exit_advantage_lcb_bps`.

This is superior to ranking by bps/minute, which can reward noisy short trades, ignores compounding,
and does not value the actual future opportunity set.

## Parameter Tiers

### Safe to add to the current output now

These require no new targets:

- rename `mean_net_bps` to `winsorized_mean_net_bps`;
- interquartile range, lower/upper tail width, quantile-skew proxy, and q10 fee headroom;
- per-seed dispersion and pair-choice agreement;
- horizon-sign consensus;
- feature/schema/calibration lineage, expiry, support, and complete fail-closed reasons.

The current top-two q10 margin may be exposed as a descriptive diagnostic, but not as calibrated
best-pair confidence.

### Require candle-derived labels and retraining

- entry-delay survival and half-life;
- exit-plateau width and profitable-close run length;
- EERV, basin persistence, and timing robustness radius;
- path risk, time under water, and capital-release distribution;
- cross-fitted enter/wait and hold/exit advantage.

### Require joint calibration

- best-pair and near-best probabilities;
- selected-action regret;
- selection tax and simultaneous basin lower bounds.

### Cannot be learned honestly from one-minute candles

- actual spread and slippage distributions;
- queue position and passive fill probability;
- hidden liquidity and market impact;
- exchange/order acknowledgement failures;
- exact intraminute ordering;
- halal eligibility.

These need L2/trade/execution telemetry or a governed compliance source. A model should report them
as unavailable, not synthesize them.

## Decision Certificate

The realtime-facing contract should be compact. It exports candidate summaries, lineage, validity,
expiry, and the final gate result; full scenario atoms remain in research artifacts. A candidate is
eligible only if all of the following survive:

1. data freshness, synchronization, schema, model, screening, and OOD gates;
2. positive simultaneous lower surface after 21 bps, extra cost buffer, and selection tax;
3. positive lower quantile of advantage over waiting;
4. bounded downside and cash-aware regret;
5. minimum EERV, connected width, persistence, and pair stability;
6. sufficient independent calibration support.

Among survivors, choose conservative advantage. Any failure is `NO_TRADE`. The output remains a
`SignalProposal`; only the existing paper approval boundary may create an `ApprovedPaperOrder`.

## Leakage-Safe Target Construction

- Decision occurs only after candle `t` is complete; entry uses the next open.
- Generate the outcome vector for every supported action, never only the hindsight winner.
- Group all open-state rows from one episode into one fold.
- Purge by the maximum timestamp referenced by entry delay, hold, and exit jitter; calculate it
  mechanically from the configured grid.
- Cross-fit both continuation actions and future flat-state values.
- Use only out-of-fold residuals to build the joint baseline and conformal correction.
- Fit costs, scalers, support models, thresholds, and basin weights without prospective test data.

Time dependence and distribution shift mean ordinary exchangeable conformal guarantees cannot be
claimed blindly. Use rolling/blocked calibration, report empirical simultaneous coverage and
effective block count, and fail closed when support is weak.

## Training And Validation Order

1. Add the cheap derived diagnostics to saved predictions; do not change policy.
2. Generate target-only delay/exit/cost surfaces and test EERV against known oracle needles.
3. Build a duration-aware tabular baseline with cross-fitted continuation.
4. Build a joint residual-bootstrap baseline and validate best-pair/regret outputs.
5. Add the neural coupled-scenario head only if it beats the simpler baseline.
6. Add capital-slot value last and measure its incremental policy value.

Use CRPS/pinball and interval coverage for marginals, energy/variogram scores for joint scenarios,
proper duration scores, selected-tail calibration, regret, and simultaneous basin coverage. Economic
validation must include +5/+10/+20 bps cost stress, randomized and worst-case delays, block
bootstrap bounds, monthly/symbol/regime concentration, and a frozen prospective paper period.

The current January and February-June periods are consumed. They can support diagnostics and OOF
development, but cannot become a newly pristine holdout.

## Executed Precision And Set-Valued Target Increment

The initial implementation is now measured. Continuing the identical GRU beyond the old three-epoch
cap selected epoch eight. The final three-seed ensemble improved consumed February-June mean
pinball from 8.185423 to 8.123132 bps, `P(net>0)` Brier from 0.142290 to 0.141513, and
`P(net>=30)` Brier from 0.057440 to 0.057119. Point MAE worsened from 26.544340 to 26.596950 bps.
Its rejected active diagnostic made 11 trades for +85.078 summed bps and +30.078 under +5 bps
friction, but January had only two selected trades, 82% of test trades were BNB, and +10 bps
friction made the result negative. The more accurate marginal distribution is not a passed
selector.

The first coupled baseline fits a per-horizon ten-dimensional Ledoit-Wolf Gaussian copula to PIT
residuals. Against independent quantiles it improved consumed February-June energy score by 2.98%,
variogram score by 30.00%, best-action Brier by 15.26%, and cash-aware-regret CRPS by 11.90%.
Nominal q90 regret coverage was only 86.97%, so the candidate fails closed.

The opportunity surface now also emits a compact set-valued teacher target per row/pair: one anchor
plus up to five distinct alternatives. Each alternative remains strictly positive after 21 bps,
within 20 bps of the anchor, and nearby or later in implementation time. On a real 26-hour January
smoke, 75.54% of complete row/pairs had a positive set and averaged 3.64 alternatives; using a
30-net-bps floor retained 45.01% and averaged 3.34. These figures describe hindsight target
availability only. The recommended loss rewards total probability assigned to the acceptable set,
not the exact anchor.

## Evidence From Adjacent Research

[DeepHit](https://ojs.aaai.org/index.php/AAAI/article/view/11842) demonstrates direct learning of
event-time distributions with competing risks; this supports coupling outcomes and release time,
not the exact OverWiner contract. [Smart Predict-then-Optimize](https://arxiv.org/abs/1710.08005)
shows why downstream decision regret can be a better target than prediction error alone.
[Conformal Risk Control](https://arxiv.org/abs/2208.02814) and
[Conformal Decision Theory](https://arxiv.org/abs/2310.05921) motivate calibrating risk or decisions
rather than reporting unadjusted point confidence. A recent
[cost-aware walk-forward Bitcoin study](https://arxiv.org/abs/2606.00060) supports filtering signals
that cannot cover costs. [Risk-aware optimal stopping under model uncertainty](https://arxiv.org/abs/1405.2240)
is adjacent to conservative exit valuation.

These sources support individual ingredients. The exact pair-by-delay-by-exit-by-cost connected
basin, coupled ten-pair regret, selection tax, and cross-fitted capital-slot shadow value is an
inference and synthesis for this project. A focused search is not an exhaustive novelty review.

## Decision

Do not train more independent OverWiner heads. First expose the safe derived diagnostics, then test
the opportunity-basin target generator and a coupled non-neural baseline. Preserve `NO_TRADE`
until a frozen prospective period shows that EERV, selection adjustment, and capital-slot advantage
add value beyond the existing q10 selector after the declared cost stresses.

The generator and coupled baseline are now implemented. Neither passed the complete promotion
contract: the active GRU diagnostic lost and the joint regret tail undercovered. The next training
campaign must use strict training-period OOF forecasts, set-valued timing supervision, and a newly
prospective paper window.
