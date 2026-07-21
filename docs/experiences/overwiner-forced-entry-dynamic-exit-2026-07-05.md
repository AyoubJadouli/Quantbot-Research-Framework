# OverWiner Forced Entry / Dynamic Exit

Status: completed boundary-overlapped consumed-data experiment; rejected; operational `NO_TRADE`

Last updated: 2026-07-05

## Compact Summary

Two compact all-pair models were built: a mandatory 40-action entry selector and a
position-conditioned dynamic exit head. A leakage audit removed future-selected exit trajectories,
covered every pair/timeout and elapsed minute, and masked impossible time bins. A final audit found
that December terminal liquidation and the nominal score shared the January 1 00:00 open, so the
score is not a strictly disjoint holdout. The selected model remained 100% invested and made 91.13
trades/day, but gross mean was
-0.4040 bps and net mean was -21.4040 bps after the 21-bps fee. All score gates failed. More forced
turnover or candle-model capacity is rejected.

## Key Results

| Run | Period | Final 100 USDT | Trades | Gross / net bps | Notes |
|---|---:|---:|---:|---:|---|
| Selected two-model policy, 21 bps | Jan-Jun 2026 | `3.8529e-14` | 16,490 | -0.4040 / -21.4040 | 91.13/day; 0 idle minutes |
| Same trades, 31 bps | Same | `2.5420e-21` | 16,490 | -0.4040 / -31.4040 | Stress failed |
| Training-only ETH/60m constant | Same | 0.005708 | 4,343 | -1.2561 / -22.2561 | Least-loss net baseline; 100% ETH |
| 15m reversal, 30m hold | Same | `1.3128e-06` | 8,686 | +0.2431 / -20.7569 | Only positive-gross listed baseline |

Selected config: `medium_balanced`, hidden/context sizes 32/48/64, dropout 0.10, learning rate
0.0007, duration ranking penalty 0.10 bps/minute, and sell threshold 0.50. Final training used
120,000 entry rows and 660,000 exit states. Entry exact-action accuracy was 8.27% with 63.74-bps
mean economic regret. Exit sell Brier was 0.1798 and acceptable remaining-time error was 14.13
minutes. Every selected entry timeout was 60 minutes; median actual hold was one minute.

## Evidence

- [Research report](../research/overwiner-forced-entry-dynamic-exit-report-2026-07-05.md)
- [Locked summary](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/summary.json)
- [Equity plot](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/forced-policy-equity.png)
- [Trials](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/inner-fold-trials.csv),
  [calibration](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/december-threshold-calibration.csv),
  [trades](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/locked-test-trades.csv), and
  [scenarios](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/scenario-summary.csv)
- [Entry checkpoint](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/entry-model.pt)
  and [exit checkpoint](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/exit-model.pt)
- [Artifact hashes](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/artifact-manifest.json)
- [Core model](../../src/quantbot/ml/overwiner_forced_entry_exit.py),
  [runner](../../scripts/train_overwiner_forced_entry_exit.py),
  [config](../../config/overwiner-forced-entry-exit.research.yaml), and
  [ExecPlan 0058](../exec-plans/completed/0058-overwiner-forced-entry-dynamic-exit.md)

Commands used:

```bash
.venv/bin/python scripts/train_overwiner_forced_entry_exit.py --validate-only --workers 4
.venv/bin/python scripts/train_overwiner_forced_entry_exit.py --selection-only --workers 4
.venv/bin/python scripts/train_overwiner_forced_entry_exit.py --score-locked --workers 4
.venv/bin/python -m pytest tests/unit/test_overwiner_forced_entry_exit.py tests/unit/test_overwiner_forced_entry_exit_runner.py -q
make architecture-check
make security
```

The canonical directory refuses selection overwrite, and its exclusive score marker prevents a
second locked replay. All 12 final manifest hashes were rechecked with zero mismatches.

## Boundary Protocol Audit

December calibration terminal liquidation used `open[2026-01-01T00:00Z]`, which was also the
nominal score's first entry price. This one shared price did not reveal future score PnL, but it
breaks the predeclared strictly disjoint boundary. A post-rejection audit ending calibration at
`2025-12-31T23:59Z` reproduced every recorded threshold metric and still selected 0.50. The
negative result remains useful rejection evidence, but neither “pristine holdout” nor promotion
claims are valid.

## Parameters And Assumptions

- Data: ten synchronized Binance Spot pairs, one-minute bars, 656,640 rows from April 2025 through
  June 2026; all project history is consumed.
- Execution: next-open buy and sell, one fully allocated long position, immediate re-entry,
  maximum 60-minute hold, one 21-bps round-trip fee.
- Search: four fixed compact configurations over purged July/September/November folds; December
  selected only 0.35/0.50/0.65 sell probability.
- Safety: offline forced action only for valid data; stale/gapped/mismatched operational inputs
  remain `NO_TRADE`; no broker or mainnet order path was added.

## What Worked

- Causal alignment, true previous-close OHLCV, next-open timing, fee-once accounting, immediate
  re-entry, and zero-overlap invariants passed.
- Training covered all 40 entry actions and every feasible elapsed minute without future-selected
  trajectory admission.
- The system produced the requested pair, next-open buy, maximum timeout, sell decision, and
  remaining-time outputs, with sealed checkpoints and reproducible artifacts.

## What Failed

- Gross expectancy was negative before fees, all six score months were negative, and all five
  profitability/risk/concentration gates failed.
- AVAX consumed 51.07% of capital-time; entry scoring was poorly calibrated and highly regretful.
- Dynamic exit increased turnover versus 60-minute baselines without creating edge. At 21 bps,
  91 trades/day compounds fee drag catastrophically.
- More mandatory trades conflict with capital preservation when gross edge is below transaction
  cost. A no-cash neural head cannot solve this algebraically.

## Decision

Reject the forced-active candle-only two-model policy. Do not repair it using January-June, lower
sell thresholds, more epochs, more architectures, or still higher forced frequency. Operational
action remains `NO_TRADE`.

## Next Action

- If revisited, start a new prospectively frozen experiment with timestamped executable
  order-book/queue features and an explicit cash action.
- Require predicted conservative edge above fees and slippage before entry; do not impose a trade
  quota.
- The explicit-cash iterative refiner follow-up was completed and also rejected; see
  [OverWiner Iterative Buy Refiner](overwiner-iterative-buy-refiner-2026-07-05.md).
