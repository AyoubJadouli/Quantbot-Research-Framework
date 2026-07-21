# OverWiner Iterative Buy Refiner

Status: completed post-hoc consumed-data experiment; rejected; operational `NO_TRADE`

Last updated: 2026-07-05

## Compact Summary

A 15,489-parameter refiner iteratively reweighted training-only false positives above fresh
two-epoch OverWiner entry/exit models. It lifted robust 31-bps precision from 5.51% to 24.27% and
removed 98.81% of false positives, but accepted gross edge was only +5.18 bps/trade versus a
21-bps fee. The fixed January-June diagnostic fell from 100 to 28.60 USDT and lost all six months.
The refiner is rejected; January-June must not be reused for repair.

## Key Results

| Run | Period | Final 100 USDT | Trades | Gross / net bps | Notes |
|---|---:|---:|---:|---:|---|
| Unrefined base, 21 bps | Jan-Jun 2026 | `4.18e-47` | 52,623 | -0.12 / -21.12 | 290.80/day; 99.98% exposure |
| Refined, 21 bps | Same | 28.60 | 783 | +5.18 / -15.82 | 4.33/day; 32.31% win rate |
| Refined, 31 bps | Same | 13.05 | 783 | +5.18 / -25.82 | 24.27% robust precision |
| Refined, 41 bps | Same | 5.95 | 783 | +5.18 / -35.82 | Fee stress failed |

November chose round 2/threshold 0.75 only as the least-loss supported row: 133 trades on 15 days,
24.81% robust precision, -24.91 mean net bps, and -0.3328 log return. December froze threshold
0.70 with 106 trades on 22 days, 16.04% precision, -40.35 mean net bps, and -0.4303 log return.
Neither stage found a profitable supported threshold.

## Evidence

- [Research report](../research/overwiner-buy-refiner-report-2026-07-05.md)
- [Summary](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/summary.json)
- [Equity plot](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/refined-vs-base-equity.png)
- [Deterministic two-day pair chart](../../labs/results/overwiner-buy-refiner-random-pair-chart-2d-20260705/refiner-accepted-pair-close-buy-sell-random-2d.png)
  and [marker ledger](../../labs/results/overwiner-buy-refiner-random-pair-chart-2d-20260705/refiner-buy-sell-markers-random-2d.csv)
- [November rounds](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/november-round-frontier.csv),
  [December thresholds](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/december-threshold-frontier.csv),
  [scenarios](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/scenario-summary.csv), and
  [accepted trades](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/accepted-score-trades.csv)
- [Selection](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/selection-manifest.json),
  [seal](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/selection-seal.json), and
  [artifact hashes](../../labs/results/overwiner-buy-refiner/posthoc-20260705-v1/artifact-manifest.json)
- [Model](../../src/quantbot/ml/overwiner_buy_refiner.py),
  [runner](../../scripts/refine_overwiner_forced_buys.py),
  [config](../../config/overwiner-buy-refiner.research.yaml), and
  [ExecPlan 0059](../exec-plans/active/0059-overwiner-iterative-buy-refiner.md)

Commands used:

```bash
.venv/bin/python -m scripts.refine_overwiner_forced_buys --validate-only --workers 4
.venv/bin/python -m scripts.refine_overwiner_forced_buys --selection-only --workers 4
.venv/bin/python -m scripts.refine_overwiner_forced_buys --score-consumed --workers 4
.venv/bin/python -m pytest -q tests/unit/test_overwiner_buy_refiner.py tests/unit/test_overwiner_buy_refiner_runner.py
```

Focused tests passed 40/40. Ruff, strict MyPy, architecture boundaries, and secret scanning passed.
The full suite had one unrelated UI E2E failure from the absent
`data/klines/public_2y_top_halal_5m` fixture; all other collected tests completed successfully.

## Deterministic Two-Day Visualization

Seed `20260705` with NumPy PCG64 selected June 25-26, 2026 from 50 activity-qualified
two-day windows without inspecting PnL. The view contains 37 complete accepted trades across four
symbols: AVAX 26, SOL 8, SHIB 2, and BNB 1. At 21 bps it had 17 wins, -12.44 mean net bps/trade,
and -455.39 compounded bps. It is an overlapping-window, activity-conditioned visual example,
not a representative sample or new backtest. The generator verifies exact next-open fill markers,
the frozen raw 0.70 score threshold, source hashes, the 2,881-minute endpoint grid, and no overlap.

## Parameters And Assumptions

- Data: complete ten-pair one-minute panel, 656,640 rows from April 2025 through June 2026.
- Base: `medium_balanced`, exactly two epochs, 40 pair/timeout actions, dynamic next-open exit.
- Refiner: 205 -> 64 -> 32 -> 1, dropout 0.10, AdamW 0.0005, exactly two epochs per round.
- Label: exact immutable base-trade gross return minus 31 bps; no future data in input.
- Mining: up to five deterministic resets; training-only false positives doubled to at most 16x.
- Selection: November selects round, December selects threshold, minimum 30 trades/15 days.
- Score: January-June is already-consumed diagnostic evidence, never a promotion holdout.

## What Worked

- Atomic selection, exclusive score opening, strict December/January boundary, source/data/checkpoint
  hashes, two-epoch enforcement, and no-score-adaptation checks passed.
- The refiner accepted only 1.49% of base trades, removed 49,132 robust false positives, and raised
  robust precision 4.41x.
- Gross mean improved by 5.30 bps/trade and capital exposure fell from 99.98% to 1.18%.

## What Failed

- Only 190 / 2,898 robust true positives survived, a 6.56% retention rate.
- False-positive removal also discarded 93.44% of robust winners.
- Mean gross +5.18 bps remained far below the 21-bps fee; all 21/31/41-bps paths lost.
- Every month lost; conservative drawdown was -72.56%; AVAX exposure was 44.62%.
- The consumed score had ROC AUC 0.6729 and average precision 0.1266, but Brier 0.1280 versus a
  0.0520 prevalence reference. Class balancing created a ranking score, not calibrated probability.
- Threshold 0.70 is an uncalibrated raw-sigmoid cutoff; mining used in-sample training predictions,
  not a second cross-fitted refiner layer.

## Decision

Reject binary false-positive refinement of this forced candle-only policy. Precision improvement
without sufficient gross expectancy does not satisfy capital preservation. Operational action is
`NO_TRADE`; no checkpoint is deployment-ready.

## Next Action

- Do not tune on January-June or add more mining rounds.
- Wait for a prospectively frozen period before any new evaluation.
- If revisited, predict exact net-return distribution/downside magnitude under the executed policy,
  calibrate abstention on a disjoint block, and prefer prospective executable microstructure data.
