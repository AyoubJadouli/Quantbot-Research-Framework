# ExecPlan 0065: All4One Mandatory-Daily Fixed-Time Campaign

Status: completed; campaign rejected

Date: 2026-07-08

## Objective

Optimize the 1m All4One research strategy under a mandatory one-paper-buy/one-paper-sell cycle
per UTC day. Abstention is not a research action in this campaign.

## Safety boundary

The mandatory action applies only to the paper simulator and research artifacts. The application
and execution safety state remain closed: no broker-native request, credential, testnet, mainnet,
or live-order path is permitted.

## Method

1. Choose a fixed UTC decision hour before seeing the holdout day.
2. Retrain the classifier only on rows at that decision hour, matching the daily action policy.
3. Compare a fixed set of target/stop/horizon variants.
4. Select the variant and hour using March 2026 validation at 31 bps.
5. Refit on train plus March validation and evaluate April-June 2026 at 20/31/51 bps.

## Acceptance criteria

- Every holdout UTC day must have exactly one complete paper cycle.
- The best candidate is selected without using April-June results.
- Report base and conservative fee stress; do not claim global optimality from one finite campaign.

## Result

The campaign completed all 32 fixed policies. March validation selected 20:00 UTC with the
target-first `50/100/60` exit. April-June returned -1657.50 bps at 20 bps and -2454.08 bps at
31 bps over 91/91 daily cycles. The economic-label follow-up also failed. The research action
remains mandatory daily paper activity, while the operational safety state remains closed.
