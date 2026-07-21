# ExecPlan 0067: All4One Mandatory-Daily Online Expert Selector

Status: completed; campaign rejected after timeout-label correction

Date: 2026-07-09

## Objective

Replace unstable minute-level model ranking with causal online symbol selection. Every day, choose
one of BTCUSDT, ETHUSDT, or SOLUSDT from completed prior-day outcomes and execute one paper cycle.

## Method

- Compare fixed-symbol controls, rolling mean outcomes, rolling win rates, and EWMA outcomes.
- Use only outcomes completed before the current day’s fixed decision time.
- Sweep predeclared fixed hours and short/long exit profiles.
- Select the full rule on January-March 2026 at 31 bps.
- Evaluate the frozen rule on April-June 2026 at 20/31/51 bps.

## Acceptance

Exactly one action per holdout day and positive return at 31 bps. No abstention or live-order path.

## Result

After correcting the no-touch timeout label, 672 rules completed. Validation selected a 00:00 UTC,
four-hour, rolling-seven-day-win-rate selector. It lost -2898.41 bps at 20 bps and -3577.67 bps
at 31 bps on April-June. The acceptance gate failed.
