# ExecPlan 0073: All4One July Prospective Check

Status: completed; forward check failed

Date: 2026-07-09

## Objective

Evaluate the already-frozen least-negative causal candidate on July 1-7, 2026 data that was not
used by prior model or policy selection.

## Frozen candidate

- Ten-pair shared extra-trees realized-net regressor.
- Fixed 16:00 UTC decision.
- Four-hour horizon, +100 bps gross target, -150 bps gross stop.
- Exactly one paper cycle per UTC day.

## Protocol

Train through June 30, evaluate July 1-7 once, and report 20/31/51 bps cost assumptions. Do not
change the candidate based on this short forward interval.

## Result

July 1-7 completed 7/7 mandatory cycles. Return was -254.16 bps at 20 bps costs and -329.23 bps
at 31 bps costs. At 31 bps all seven outcomes were negative. The frozen candidate failed this
short prospective check.
