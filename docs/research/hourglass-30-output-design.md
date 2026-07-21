# Hourglass 30: One-Hour Competing-Risk Profit Ladder

Status: research design; not implemented or promoted

Date: 2026-07-01

## Objective

Use a fixed one-hour trade window. Every selected target must represent at least 30 bps net profit
after fees and modeled slippage, while the policy may continue toward higher profit levels when
the conditional upside remains worth the giveback risk.

## Why The Target Must Change

Project experiments consistently show that exact future maxima, ex-post best policy classes, and
independently predicted TP/SL/horizon heads are unstable. Architecture changes moved sparse
calibration returns but did not generalize. Direct outcome heads and downside labels were more
useful, while timeout severity repeatedly destroyed strategies with high target-touch rates.

The model should therefore predict a distribution over mutually exclusive path events for fixed
candidate policies, not the exact maximum price or one hindsight-optimal policy.

## Economic Levels

Canonical net profit ladder:

`[30, 45, 60, 80, 120]` bps

For round-trip cost `c = fees + modeled_slippage`, the corresponding gross barriers are:

`gross_target[k] = c + net_target[k]`

With 20 bps fees and zero additional slippage, the gross ladder is `[50, 65, 80, 100, 140]` bps.
The real ladder must add a conservative slippage estimate.

Candidate gross downside barriers are `[20, 35, 50, 80]` bps. Their net losses include the same
round-trip costs. The model evaluates all 20 `(target, stop)` policies over one fixed hour.

## Primary Labels

Use one-minute paths after a completed five-minute decision candle. Entry is the next available
minute/five-minute open. For each candidate policy, label the first event inside 60 minutes:

- `TP_FIRST` and event minute 1-60;
- `SL_FIRST` and event minute 1-60;
- `TIMEOUT` at minute 60 plus realized net timeout return.

Same-minute TP/SL collisions resolve stop-first. This creates a policy-conditioned competing-risk
dataset. Policy parameters, costs, and remaining time are model inputs rather than labels chosen by
hindsight.

## Multi-Level Outputs

For each of the 20 policies:

- cause-specific TP hazard for each minute or 5m interval;
- cause-specific SL hazard for each minute or 5m interval;
- cumulative `P(TP first by 15/30/45/60m)`;
- cumulative `P(SL first by 15/30/45/60m)`;
- `P(timeout)`;
- timeout net-return quantiles `q10/q50/q90`;
- full-policy net-return quantiles `q10/q50/q90`;
- expected net bps and expected shortfall/CVaR;
- calibrated epistemic uncertainty or ensemble disagreement.

Auxiliary ordinal heads predict monotonic barrier reachability:

- `P(MFE_net >= 30/45/60/80/120 bps by t)`;
- `P(MAE <= -20/-35/-50/-80 bps by t)`.

These are cumulative ordinal probabilities, not exact MFE/MAE regressions.

## Selection Utility

For policy `(target k, stop j)`:

```text
expected_net =
    P(TP first) * net_target[k]
  - P(SL first) * (stop[j] + costs)
  + P(timeout) * E[timeout_net]

conservative_utility =
    expected_net
  - lambda_tail * expected_shortfall
  - lambda_uncertainty * uncertainty
  - p95_execution_error
```

Trade only when the calibrated lower confidence bound on utility is positive, the selected target
is at least 30 net bps, and risk/compliance/data gates pass. Rank pairs by conservative utility.

## In-Trade Maximization

Re-evaluate every minute or five minutes with current PnL, MFE, time remaining, spread, and book
state. Once 30 net bps becomes executable, enter profit-protection mode:

1. Estimate probability of reaching the next ladder level before giving back protected profit.
2. Continue only when incremental expected utility is positive after execution costs.
3. Tighten the protective stop monotonically; never widen it.
4. Exit when continuation utility is non-positive, the protected floor is threatened, or 60 minutes
   expires.

This is an optimal-stopping/continuation problem. It maximizes attainable profit without asking the
model to identify the unknowable exact peak.

## Recommended Model Order

1. Policy-conditioned histogram gradient boosting baseline on flattened causal features.
2. Multitask boosting or discrete competing-risk model to share information across sparse events.
3. Residual-attention GRU only if it improves proper scoring and calibration on purged folds.
4. DeepHit-style neural competing risks only after the simpler baseline is beaten.

Model selection must prioritize negative log likelihood, time-dependent Brier score, calibration,
quantile coverage, and conservative policy utility before trading return.

## Validation Protocol

- Purge and embargo at least one hour around every split boundary.
- Use several rolling train/calibration/validation folds; never tune against one three-month pocket.
- Calibrate each barrier/time probability using out-of-fold predictions.
- Require monotonic reach probabilities and report violations.
- Track the number of architecture, feature, threshold, and policy trials for PBO/deflated metrics.
- Freeze the entire ladder before a new prospective period.
- Compare against `NO_TRADE`, fixed 30-net target, and fixed target/stop baselines.

## Promotion Gates

- Positive fee/slippage-adjusted return in every required unseen fold or a predeclared robust
  aggregate criterion.
- Positive average net bps and controlled expected shortfall.
- Sufficient independent trades across multiple months and at least two symbols.
- Stable calibration by target level and time checkpoint.
- No dependence on one month, symbol, barrier, or timeout regime.
- Prospective paper evidence before any broader consideration.

## Academic Basis

- DeepHit models direct event-time distributions under competing risks.
- Multitask boosting shares representations across imbalanced competing events.
- Rank-consistent ordinal methods enforce coherent cumulative level probabilities.
- Probabilistic forecasting supports decisions from distributions rather than point estimates.
- Order-book and uncertainty research supports microstructure features and abstention, but neither
  guarantees trade profitability.
