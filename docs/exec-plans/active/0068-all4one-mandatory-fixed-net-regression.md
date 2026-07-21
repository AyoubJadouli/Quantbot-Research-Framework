# ExecPlan 0068: All4One Mandatory Fixed-Time Net Regression

Status: completed; campaign rejected

Date: 2026-07-09

## Objective

Rank BTC, ETH, and SOL at a fixed causal daily timestamp using corrected realized-net labels, then
execute exactly one paper cycle per day.

## Method

- Compare ridge, shallow histogram gradient boosting, and regularized extra-trees regressors.
- Compare six UTC decision hours and seven 1–12 hour exit profiles.
- Train through December 2025, select on January-March 2026 at 31 bps, refit through March, and
  evaluate April-June once.
- Use no abstention branch.

## Acceptance

Positive April-June return at 31 bps and 91/91 completed daily cycles.

## Result

All 108 candidates completed. Validation selected a 00:00 UTC two-hour HGB regressor with an
80-bps target and 120-bps stop. It returned -1996.91 bps at 20 bps and -2761.42 bps at 31 bps
over 91/91 holdout days. The acceptance gate failed.
