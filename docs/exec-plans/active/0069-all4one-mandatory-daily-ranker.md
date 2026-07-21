# ExecPlan 0069: All4One Mandatory Daily Best-Symbol Ranker

Status: completed; ranker rejected, oracle diagnostic retained

Date: 2026-07-09

## Objective

Train a day-level model to choose the best of BTC, ETH, and SOL directly at a fixed UTC time,
while retaining exactly one paper round trip every day.

## Method

- Flatten the three symbols' causal indicators into one synchronized daily feature row.
- Label the historically best realized-net symbol for training only.
- Compare logistic, shallow HGB, and regularized extra-trees multiclass rankers.
- Select hour/exit/model on January-March at 31 bps; score April-June once.
- Calculate a hindsight best-of-three ceiling separately and mark it noncausal.

## Acceptance

91/91 daily cycles and positive 31-bps holdout return. No abstention or order authority.

## Result

All 72 rankers completed and were negative. The validation-selected ranker lost -2595.34 bps at
20 bps and -3303.27 bps at 31 bps. The noncausal oracle showed positive 31-bps ceilings only for
the 12:00 and 16:00 four-hour profiles, proving limited opportunity but failed predictability.
