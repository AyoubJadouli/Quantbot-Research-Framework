# ExecPlan 0072: All4One Mandatory Ten-Pair Pairwise Ranker

Status: completed; campaign rejected

Date: 2026-07-09

## Objective

Learn relative pair quality directly by converting each fixed-time training day into ordered
symbol comparisons, then choose the symbol with the highest pairwise expected-win score.

## Method

- Ten symbols, 08:00/12:00/16:00 UTC, four-hour 100/150 and 150/200 exits.
- Approximately 90 ordered pair examples per training day.
- Logistic, HGB, and extra-trees binary pairwise classifiers.
- January-March selection at 31 bps; April-June holdout.

## Acceptance

Positive 31-bps return with exactly one completed cycle on all 91 holdout days.

## Result

All 18 pairwise rankers completed. Validation selected the 12:00 UTC 150/200 HGB policy, which
lost -1770.87 bps at 20 bps and -2556.77 bps at 31 bps. Pairwise expansion increased training
support but did not pass the acceptance gate.
