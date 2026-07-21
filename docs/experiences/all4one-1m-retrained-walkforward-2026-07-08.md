# All4One 1m OHLCV Retrained Walk-Forward — 2026-07-08

Status: rejected; research-only `NO_TRADE`

## Compact summary

A new All4One-style cross-pair model was retrained from one-minute OHLCV data for BTCUSDT, ETHUSDT, and SOLUSDT. It uses 30 causal price, volatility, momentum, volume, dip, and cross-pair rank indicators. Labels use the next-minute open and a first-touch target/stop path rather than the old future-peak label.

The chronological split was 12 months train, 3 months validation, and June 2026 as an untouched latest-month holdout. Validation selected a probability threshold of 0.80 but still lost 270.40 bps. After refitting on train plus validation, the June holdout lost 2023.98 bps. The model is rejected and remains `NO_TRADE`.

## Exact run

```bash
PYTHONPATH=src .venv/bin/python scripts/train_all4one_1m_retrained_walkforward.py \
  --out labs/results/all4one-1m-retrained-latest-month-20260708
```

Artifacts:

- Summary: `labs/results/all4one-1m-retrained-latest-month-20260708/summary.json`
- Threshold frontier: `labs/results/all4one-1m-retrained-latest-month-20260708/validation_thresholds.csv`
- Validation predictions/trades: `validation_predictions.csv`, `validation_trades.csv`
- Latest-month predictions/trades: `holdout_predictions.csv`, `holdout_trades.csv`
- Monthly breakdown: `monthly_summaries.csv`
- Final model: `model.joblib`
- Feature manifest: `feature_manifest.json`

## Split and model

- Data source: `data/raw/flat-multitimeframe/archive-1m`
- Universe: BTCUSDT, ETHUSDT, SOLUSDT
- Train: 2025-03-01 through 2026-03-01
- Validation: 2026-03-01 through 2026-06-01
- Holdout: 2026-06-01 through 2026-07-01
- Horizon: 60 minutes
- Gross target: 50 bps
- Gross stop: 100 bps
- Base round-trip fee: 20 bps
- Model: `HistGradientBoostingClassifier`
- Features: 33 including one-hot symbol columns; 30 OHLCV-derived/cross-pair indicators
- Validation AUC: 0.7276
- Validation average precision: 0.4432

## Results

| Period | Return | Fills | Wins/losses | Win rate | Max drawdown |
|---|---:|---:|---:|---:|---:|
| 3-month validation | -270.40 bps | 16 | 11 / 5 | 68.75% | -357.44 bps |
| June holdout at 20 bps | -2023.98 bps | 102 | 66 / 36 | 64.71% | -2132.26 bps |
| June holdout at 31 bps | -2872.75 bps | 102 | 66 / 36 | 64.71% | -2923.03 bps |
| June holdout at 51 bps | -4193.16 bps | 102 | 0 / 102 | 0.00% | -4192.58 bps |

The June holdout’s 66 target exits earned only about +30 bps net each at the base fee, while 35 stops lost about -120 bps each. The 64.71% win rate therefore still produced negative expectancy. At 51 bps round-trip cost, the 50 bps gross target is below break-even and every target exit is correctly counted as a loss.

Monthly validation slices were: March -32.62 bps on 14 fills, April -238.56 bps on 2 fills, and May no trades. The validation threshold was therefore selected from weak and sparse evidence.

## Critical remarks

- This is not a successful replacement for the old +6294.39 bps validation-tuned profile.
- The latest-month holdout is genuinely negative despite a reasonable validation AUC, confirming that ranking skill did not convert into after-fee execution expectancy.
- The three-symbol universe is smaller than the old ten-pair All4One universe and should not be compared as a direct apples-to-apples replacement.
- OHLCV target/stop touches omit spread, slippage, latency, queue priority, and partial fills.
- The runner keeps the safety boundary explicit: no broker-native request, no testnet/mainnet authority, and operational action `NO_TRADE`.

## Decision

Reject this model family for promotion. The next useful experiment would need a simulator-realized continuous expected-net target, a larger complete pair universe, and rolling monthly out-of-sample tests. More threshold tuning on this June holdout is not justified.
