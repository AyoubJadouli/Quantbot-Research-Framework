# GRU Competing-Risk 100-Trial Validation

Status: completed; rejected, operational result is `NO_TRADE`

Last updated: 2026-07-02

## Compact Summary

One hundred unique GRU sequence configurations predicted target-first, stop-first, and timeout
outcomes for 64 dynamic one-hour policies from the causal `[6, 5, 14]` multi-timeframe tensor.
Only one trial passed January-February calibration, and it abstained throughout March. No trial
passed both calibration and March validation. The best supported March diagnostic made +92.92 bps
but had lost 685.12 bps in calibration. Its already-exposed April-June comparison made only
+13.82 bps, which disappears with 2 bps of extra round-trip friction. Reject active use.

## Protocol

- Train: 2025-03-01 through 2025-12-31, 264,345 available rows sampled to 14,688 windows.
- Rule calibration: 2026-01-01 through 2026-02-28, 50,937 rows.
- Model-selection validation: March 2026, 26,745 rows.
- Historical comparison: April-June 2026, 78,444 rows; not pristine because prior families had
  already exposed this period.
- Purge: 65 minutes at each train/calibration/validation boundary.
- Input: GRU sequence only, shaped `[6 timeframes, 5 lags, 14 features]`; no tabular estimator.
- Outputs: competing `TARGET/STOP/TIMEOUT` probabilities for 4 net targets, 4 gross stops, and 4
  horizons from 15 to 60 minutes, plus timeout-return heads.
- Costs: 20 bps per round trip; target prices include costs; same-candle collisions resolve stop
  first; one portfolio position at a time.
- Search: 100 deterministic architecture/optimizer trials, two epochs each, plus a fixed 18-rule
  calibration frontier. The corrected rerun reproduced every return and trade count exactly.

## Experiment Distribution

| Result class | Trials |
|---|---:|
| Completed | 100 |
| Active in March | 36 |
| At least 8 March trades | 22 |
| Positive active March result | 7 |
| Passed January-February calibration | 1 |
| Passed calibration and March validation | 0 |

## Best Supported Diagnostic

Trial 11 used one 48-wide GRU layer, temporal attention, timeframe attention, no residual or
bidirectionality, dropout 0.15, and learning rate 0.001. Its frozen rule required target probability
at least 0.45, stop probability at most 0.25, expected net at least zero, and a 0.5 risk penalty.

| Period | Net return | Trades | >=30 bps wins | Avg net | Max drawdown | Decision |
|---|---:|---:|---:|---:|---:|---|
| Jan-Feb calibration | -685.12 bps | 22 | 9 (40.9%) | -32.07 bps | 712.98 bps | Fail |
| March validation | +92.92 bps | 22 | 15 (68.2%) | +4.31 bps | 159.36 bps | Rejected: prior fail |
| April-June active diagnostic | +13.82 bps | 11 | 7 (63.6%) | +1.35 bps | 117.92 bps | Not robust |
| April-June frozen policy | 0 bps | 0 | 0 | 0 bps | 0 bps | `NO_TRADE` |

The active test diagnostic had three April trades for -73.45 bps, no May trades, and eight June
trades for +87.92 bps. Nine of eleven trades were BTCUSDT. Seven targets contributed +225 bps,
two stops lost 160 bps, and two timeouts lost 50.10 bps.

## Cost Sensitivity

Gross test-trade PnL summed to +234.90 bps. Declared fees consumed 220 bps, leaving +14.90 bps
before compounding and +13.82 bps compounded. One additional bps per trade leaves +2.81 bps;
two additional bps produce -8.19 bps. The active result therefore has no usable friction margin.

## Evidence

- Summary: `labs/results/gru-competing-risk-100/summary.json`
- All 100 trials: `labs/results/gru-competing-risk-100/trials.csv`
- Winner validation trades: `labs/results/gru-competing-risk-100/winner-validation-trades.csv`
- Winner comparative trades: `labs/results/gru-competing-risk-100/winner-test-trades.csv`
- Research checkpoint: `labs/checkpoints/gru-competing-risk-100/winner.pt`
- Model and simulator: `src/quantbot/ml/gru_competing_risk.py`
- Runner: `scripts/run_gru_competing_risk_100.py`

## Decision

Reject promotion and preserve `NO_TRADE`. The policy-conditioned GRU target is cleaner than the old
oracle-maximum labels, but the sequence does not produce stable fee-positive selection. Do not tune
against April-June again. A new claim requires prospective data or materially better microstructure
features, calibrated with nested walk-forward folds.

## Verification

Fifteen focused and adjacent GRU tests passed. Ruff, Python compilation, architecture boundaries,
secret scan, and diff check passed. The full suite had 93 passes and one unrelated UI smoke failure:
its expected local candle directory `data/klines/public_2y_top_halal_5m` was absent. Optional
import-linter, Bandit, and pip-audit were not installed.
