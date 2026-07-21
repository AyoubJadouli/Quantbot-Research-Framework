# ExecPlan 0066: All4One Mandatory-Daily Long-Horizon Campaign

Status: completed; campaign rejected

Date: 2026-07-09

## Objective

Continue optimizing the causal mandatory-daily All4One strategy by testing larger profit targets
and 2–12 hour holding windows. The research policy must complete one paper buy/sell cycle every UTC
day and cannot abstain.

## Method

- Use six fixed UTC decision hours and six predeclared target/stop/horizon profiles.
- Train from March through December 2025.
- Select the candidate on January-March 2026 at 31 bps round-trip cost.
- Refit through March and evaluate April-June 2026 once at 20/31/51 bps.
- Keep every horizon below 24 hours so positions close before the following day’s same-time action.

## Acceptance

The selected candidate must execute on every holdout day and produce positive aggregate return at
31 bps before it can be called an improvement. No live order authority is introduced.

## Result

All 36 candidates completed. Validation selected the 12:00 UTC `target150_stop200_h4` policy.
Its April-June result was -2163.40 bps at 20 bps and -2912.21 bps at 31 bps over 91/91 days.
Every holdout month was negative at 31 bps, so the campaign was rejected.
