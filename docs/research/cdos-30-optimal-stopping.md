# CDOS-30: Conservative Distributional Optimal Stopping

Status: research design; supersedes Hourglass 30 as the preferred output formulation

Date: 2026-07-01

## Objective

Within a fixed 60-minute position window, take a trade only when the conservative distribution of
executable net PnL supports a win of at least 30 bps after fees/slippage, then choose `EXIT_NOW` or
`HOLD_ONE_STEP` at each minute to maximize risk-adjusted terminal net PnL.

## Why This Is Stronger Than Barrier Prediction

- No hand-selected TP/SL policy grid.
- No independent barrier probabilities that can contradict one another.
- No exact future maximum target.
- No ex-post best-policy class.
- Entry, continuation, and exit optimize the same executable net-PnL distribution.
- Multi-level win probabilities are derived from one coherent CDF.

## State

At decision/entry and each minute while open:

- causal multi-timeframe market features;
- order-book spread, microprice, imbalance, depth, trade flow, and executable bid when available;
- symbol and regime context;
- entry price, current executable net PnL, MFE, MAE, elapsed and remaining minutes;
- current protected-profit floor and estimated exit cost;
- data freshness, calibration support, and ensemble disagreement.

## Actions

At entry: `NO_TRADE` or `ENTER(pair)`.

While open: `EXIT_NOW`, `HOLD_ONE_MINUTE`, or tighten a protective floor. The floor can never be
widened. Minute 60 forces exit.

## Distributional Outputs

For every state/action, predict executable terminal net-PnL quantiles or a full quantile function:

`q01/q05/q10/q20/q50/q75/q90/q95`

Derive from this one distribution:

- expected net and median net;
- expected shortfall/CVaR at 5% and 10%;
- `P(net >= 30/45/60/80/120 bps)`;
- `P(net < 0)` and `P(net <= -30/-50/-80 bps)`;
- calibrated lower confidence bound;
- uncertainty from cross-fitted ensemble disagreement.

This is the primary multi-level output. All level probabilities are coherent because they come from
one ordered return distribution.

## Backward Optimal-Stopping Labels

Use one-minute paths and work backward from minute 60:

```text
Z_60 = executable_net_if_exit_at_60

Z_t(EXIT) = executable_net_if_exit_now
Z_t(HOLD) = distribution of Z_(t+1) under the frozen continuation rule

action_t = argmax conservative_risk_utility(Z_t(action))
```

Cross-fit the continuation model by time block. One fold chooses the action and another estimates
its value, reducing maximization bias. Penalize actions outside well-supported historical states.

## Lexicographic Decision Rule

Do not collapse every goal into one unconstrained score. Apply gates in order:

1. Fail closed on stale/OOD/uncalibrated state.
2. Require `P(net >= 30)` above its calibrated threshold.
3. Require downside probability and CVaR inside risk limits.
4. Require conformal/ensemble lower bound on expected net above zero plus a safety buffer.
5. Among survivors, maximize conservative expected net or certainty equivalent.

For in-trade continuation, exit whenever `HOLD` no longer dominates `EXIT_NOW` under the same
risk rule. Once 30 net bps is executable, profit protection becomes mandatory.

## Recommended Estimators

Start with cross-fitted quantile gradient boosting at each backward time bucket or a shared model
conditioned on remaining time and action. Compare against:

- quantile random forests / boosted quantile heads;
- an implicit quantile network;
- conservative distributional fitted-Q evaluation;
- residual-attention GRU only after the tabular distributional baseline.

Avoid unconstrained offline RL. If fitted Q-learning is used, apply conservative value penalties
and restrict actions to the support of the logged/simulated policy family.

## Validation

- Exact execution costs and executable bid/ask where available.
- One-hour purge/embargo and rolling cross-fitting by contiguous time blocks.
- Quantile pinball loss, CRPS, interval coverage, Brier score for derived levels, and calibration.
- Policy value estimated on folds not used for action selection.
- Compare fixed exit, fixed 30-net target, Hourglass ladder, and `NO_TRADE`.
- Report concentration by month, symbol, minute, and action.
- Freeze before a new prospective period; never repair the policy against that holdout.

## Important Limitation

This is the most decision-aligned formulation available from the current data, not a profit
guarantee. Distribution shift, execution error, and sparse tail events remain irreducible reasons
to abstain.
