# ExecPlan 0041: Order-Book Fee Chaser Simulator

Status: completed; paper simulator validated, economic evidence pending

Date: 2026-07-02

## Goal

Create a simple refreshing paper simulator that selects the best currently eligible public order
book, maintains a passive buy below microprice by total fees plus 10 bps, dynamically cancels and
replaces stale simulated buys, and trails sell-side bid peaks after a +10 net-bps target is reached.

## Safety And Validity

- Public depth reads only; no credentials, signed requests, or exchange order endpoints.
- All orders, cancellations, fills, fees, and trailing exits are simulated locally.
- Selection is causal and cannot claim knowledge of the future best buy or maximum sell price.
- Missing books, stale eligibility, invalid prices, and expired pending orders fail closed.
- Queue position, partial fills, latency, and tick-size filters remain unmodeled limitations.

## Checklist

- [x] Add fee-aware pricing and state transitions.
- [x] Add dynamic pending-order cancel/replace behavior.
- [x] Add trailing peak sell behavior and timeout.
- [x] Add refreshing terminal and JSON state output.
- [x] Add deterministic unit tests.
- [x] Run a public-depth smoke test and record experience evidence.

## Result

The executable simulator, example config, and five focused tests were added. Three adjacent
order-book strategy tests also pass. A one-tick public-depth smoke fetched all ten symbols, wrote a
paper-only state artifact, and correctly remained `NO_TRADE` during warmup. Ruff, compilation,
architecture check, secret scan, and diff check passed. Optional import-linter, Bandit, and
pip-audit were unavailable.

No economic performance claim is made. The shadow model is untrained, and public REST snapshots do
not model queue position, partial fills, latency, or between-poll trailing execution.
