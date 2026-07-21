# ExecPlan 0071: All4One Mandatory Ten-Pair Net Regression

Status: completed; campaign rejected

Date: 2026-07-09

## Objective

Train one shared corrected realized-net regressor across ten symbols, then rank all ten at fixed
08:00, 12:00, or 16:00 UTC and execute exactly one daily paper cycle.

## Method

- Four-hour 100/150 and 150/200 target/stop profiles.
- Ridge, shallow HGB, and extra-trees regressors.
- January-March validation selection at 31 bps; April-June holdout.
- Symbol one-hot inputs plus causal per-symbol and cross-pair indicators.

## Acceptance

Positive 31-bps holdout return and complete 91-day action coverage.

## Result

The selected 16:00 UTC, 100/150, extra-trees policy lost -1102.91 bps at 20 bps and -1951.89 bps
at 31 bps. It improved on the multiclass ranker but failed the positive-return gate.
