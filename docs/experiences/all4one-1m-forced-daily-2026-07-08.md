# All4One 1m Forced-Daily Paper Coverage — 2026-07-08

Status: superseded historical artifact; noncausal selector; no live authority

> Integrity warning: this historical run selected the highest-scoring candidate after scanning the full UTC day. Later candles influenced the chosen entry timestamp. Its positive June result is invalidated; see the [refinement and causality audit](all4one-1m-refinement-audit-2026-07-08.md).

## Objective

The user requested at least one buy and one sell every day. The existing 1m All4One retrain was therefore rerun in an explicit forced-coverage mode. This mode uses a normal gated candidate when available and otherwise falls back to the highest-scoring model candidate after 02:00 UTC. It forces one complete paper trade per UTC day; it does not guarantee profit and does not create live orders.

## Exact run

```bash
PYTHONPATH=src .venv/bin/python scripts/train_all4one_1m_retrained_walkforward.py \
  --force-one-trade-per-day \
  --out labs/results/all4one-1m-forced-daily-20260708
```

The model and chronological split are identical to the standard run: 12-month train, 3-month validation, final refit on train plus validation, and June 2026 as the untouched holdout. The threshold was selected on validation as `0.50` because the forced-coverage objective produced the best validation return there.

## Results

| Period/cost | Return | Fills | Trade days | Wins/losses | Win rate | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| 3-month validation, 20 bps | +669.40 bps | 92 | 92 | 70 / 22 | 76.09% | -225.02 bps |
| June holdout, 20 bps | +644.07 bps | 30 | 30 | 25 / 5 | 83.33% | -70.56 bps |
| June holdout, 31 bps | +299.07 bps | 30 | 30 | 25 / 5 | 83.33% | -103.37 bps |
| June holdout, 51 bps | -300.72 bps | 30 | 30 | 0 / 30 | 0.00% | -264.51 bps |

June exits were 25 targets and 5 timeouts, with no stop exits. The base-fee average was +20.85 bps per trade. At 31 bps the average fell to +9.85 bps. At 51 bps, the 50 bps gross target is below the fee, so target exits are correctly negative after costs.

## Critical remarks

- This meets the daily-coverage requirement in the June paper holdout, but the positive result is only one month and three symbols.
- Forced fallback changes the objective from “trade only when expected value is positive” to “trade every day.” It can deliberately enter weak candidates.
- The 20/31 bps result is still optimistic because candle OHLCV data omits spread, slippage, latency, queue priority, and partial fills.
- A 51 bps stress test fails, so the edge is not robust to moderate cost deterioration.
- Daily action is a paper-research behavior only. The project safety policy remains no broker-native, testnet, or mainnet order path.

## Decision

Invalidate this historical result because its full-day selector was noncausal. The corrected causal
forced-daily runner is negative on the latest three-month holdout and remains `NO_TRADE`.
