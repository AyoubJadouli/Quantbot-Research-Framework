# ExecPlan 0035: ChronosEdge 40 Dynamic-Interval Model

Status: completed; validation rejected active trading and froze `NO_TRADE`

Date: 2026-07-01

## Goal

Build and evaluate a research-only model that predicts a first-touch interval policy with a
15-minute to 4-hour time limit, at least 40 bps gross take profit, dynamic stop loss, dynamic
take profit, and an auxiliary future-maximum estimate. Train on 12 months, tune only on the
next month, and report an untouched backtest on the following 3 months.

## Safety And Validity

- Official public Binance Spot candles and paper simulation only.
- Point-in-time screened BTC, ETH, and SOL pairs only.
- Features are available at the signal candle close; simulated entry is the next candle open.
- Purge the maximum four-hour label horizon at every split boundary.
- Charge 20 bps round-trip fees and resolve same-candle stop/target ambiguity as a stop.
- Tune the entry threshold on validation only. Never use the test quarter for selection.
- Emit `SignalProposal` only; no broker-native or mainnet order construction.

## Checklist

- [x] Define interval features, first-touch oracle labels, multi-head model, and simulator.
- [x] Add the fail-closed strategy adapter and focused unit tests.
- [x] Download and verify at least 16 calendar months of public Spot data.
- [x] Train on 12 months and select the confidence threshold on 1 month.
- [x] Run the frozen policy on the untouched next 3 months.
- [x] Save model, data manifest, predictions, trades, and summary artifacts.
- [x] Record results and decision in research and experience documentation.
- [x] Run focused, architecture, formatting, and security-relevant checks.

## Acceptance Criteria

The experiment is complete only when split dates, row counts, fees, thresholds, model metrics,
trade outcomes, drawdown, and artifact paths are recorded. A positive result remains research
evidence, not authorization for live trading.

## Evidence

- Complete data: 140,256 bars per pair for BTCUSDT, ETHUSDT, and SOLUSDT from 2025-03-01
  00:00 UTC through 2026-06-30 23:55 UTC; zero missing days.
- Purged split rows: 315,216 train, 26,640 validation, and 78,480 test.
- Validation model quality: viability ROC AUC 0.5887, average precision 0.6200, and future-max
  MAE 42.17 bps on viable rows.
- No active threshold with at least ten trades was profitable in validation. The frozen threshold
  is 1.0 (`NO_TRADE`).
- Frozen test: 0 trades, 0 bps return, and 0 bps drawdown.
- Diagnostic best-active threshold 0.675: -1,250.80 bps over 69 test trades, 19 wins reaching at
  least 19 net bps, 27.54% goal win rate, and -19.19 average net bps.
- Summary: `labs/results/chronos-edge-40-12m-1m-3m/summary.json`.
- Checkpoint: `labs/checkpoints/chronos-edge-40.joblib`.
- Verification: 15 focused/adjacent tests passed; Ruff, compilation, secret scan, artifact
  contract, diff check, and architecture check passed. Bandit, pip-audit, and import-linter were
  not installed, so those optional checks did not run.

## Decision

Do not promote the active strategy. Keep the checkpoint as a reproducible negative result and
retain the validation-selected `NO_TRADE` gate. The oracle labels are common, but candle features
do not separate them well enough to produce a fee-positive active policy.
