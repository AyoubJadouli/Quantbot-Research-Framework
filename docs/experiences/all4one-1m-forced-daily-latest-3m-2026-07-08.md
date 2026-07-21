# All4One 1m Forced-Daily Latest Three-Month Holdout — 2026-07-08

Status: superseded historical artifact; noncausal selector; no live authority

> Integrity warning: this run scanned the full UTC day to select the highest-scoring decision timestamp. Later candles therefore influenced the entry timestamp. The positive result below is retained for audit history but is not valid causal evidence. See the [refinement and causality audit](all4one-1m-refinement-audit-2026-07-08.md) for the corrected result.

## Objective

Validate the forced-daily 1m All4One retrain over the latest complete three-month interval available in the local archive. The threshold is selected on a separate month so April–June remains an untouched holdout.

## Exact run and split

```bash
PYTHONPATH=src .venv/bin/python scripts/train_all4one_1m_retrained_walkforward.py \
  --force-one-trade-per-day \
  --train-months 12 \
  --validation-months 1 \
  --holdout-months 3 \
  --out labs/results/all4one-1m-forced-daily-latest-3m-20260708
```

- Train: 2025-03-01 through 2026-03-01; 1,576,620 rows.
- Threshold validation: March 2026; 133,740 rows; selected threshold `0.60`.
- Final refit: train plus March validation; 1,710,540 rows.
- Untouched holdout: April 1 through June 30, 2026; 392,940 rows, 91 UTC trade days.
- Universe: BTCUSDT, ETHUSDT, SOLUSDT; 33 causal OHLCV/cross-pair features; HistGradientBoostingClassifier.

## Results

The summary reports the 20 bps base-fee case and fee stress. Each holdout month produced one complete paper trade per UTC day.

| Holdout/cost | Return | Ending cash | Fills / trade days | Wins/losses | Win rate | Max drawdown | Avg net/trade |
|---|---:|---:|---:|---:|---:|---:|---:|
| April–June, 20 bps | +399.87 bps | 103.9987 | 91 / 91 | 65 / 26 | 71.43% | -296.90 bps | +4.41 bps |
| April–June, 31 bps | -590.87 bps | 94.0913 | 91 / 91 | 63 / 28 | 69.23% | -897.17 bps | -6.59 bps |
| April–June, 51 bps | -2158.94 bps | 78.4106 | 91 / 91 | 0 / 91 | 0.00% | -2158.16 bps | -26.59 bps |

The holdout has 63 target exits, 23 timeouts, and 5 stop exits. The monthly 20 bps returns were April `+275.63` bps, May `-201.45` bps, and June `+328.99` bps. The 20 bps aggregate is therefore positive, but it is not positive in every month and is not robust to the 31 bps stress.

## Critical remarks

- The daily requirement is met in the holdout: 91 fills across 91 trade days, representing one buy and one sell per day in the paper simulator.
- This is a forced-coverage experiment. When no normal gated candidate is available, the simulator falls back to the highest-scoring candidate after 02:00 UTC. That fallback can trade a weak or negative-expectancy setup.
- The 20 bps result is only a research result on three symbols and candle OHLCV fills. It omits spread, latency, slippage, queue priority, and partial fills.
- The 31 bps stress is negative, and the 51 bps case is structurally negative because the 50 bps gross target is below the assumed round-trip fee.
- The validation month itself was negative (`-18.60` bps), so the holdout gain should not be described as a stable or already-proven edge.
- `operational_action` remains `NO_TRADE`; `trade_authorized` remains false. The forced behavior is exposed only as `paper_research_action=FORCE_ONE_TRADE_PER_UTC_DAY`.

## Decision

Do not promote. This historical result is invalidated by the noncausal within-day selector. The corrected causal runner is negative at both 20 bps and 31 bps.

## Artifacts

- [Run summary](../../labs/results/all4one-1m-forced-daily-latest-3m-20260708/summary.json)
- [Monthly summaries](../../labs/results/all4one-1m-forced-daily-latest-3m-20260708/monthly_summaries.csv)
- [Validation threshold sweep](../../labs/results/all4one-1m-forced-daily-latest-3m-20260708/validation_thresholds.csv)
- [Runner](../../scripts/train_all4one_1m_retrained_walkforward.py)
- [Prior one-month forced-daily experiment](all4one-1m-forced-daily-2026-07-08.md)
