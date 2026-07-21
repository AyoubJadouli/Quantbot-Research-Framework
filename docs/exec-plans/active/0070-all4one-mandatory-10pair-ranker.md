# ExecPlan 0070: All4One Mandatory Ten-Pair Daily Ranker

Status: completed; balanced ranker rejected

Date: 2026-07-09

## Objective

Expand the causal daily best-symbol decision from three to ten locally archived liquid Spot pairs
at fixed 08:00, 12:00, and 16:00 UTC times with four-hour exits.

## Constraints

- Exactly one paper buy/sell cycle per UTC day; no abstention.
- Select hour, exit, and model on January-March 2026 at 31 bps.
- Leave April-June for one holdout evaluation.
- Use public cached OHLCV only and retain no broker/order path.

## Acceptance

Positive 31-bps holdout return across 91/91 days. Oracle results are diagnostic only.

## Result

The balanced ten-pair campaign selected a 12:00 UTC `target150_stop200_h4` extra-trees ranker.
It diversified across eight symbols but lost -1879.71 bps at 20 bps and -2655.33 bps at 31 bps.
The corresponding hindsight ceiling was +6440.23 bps at 31 bps, so opportunity exists but the
multiclass selector did not predict it.
