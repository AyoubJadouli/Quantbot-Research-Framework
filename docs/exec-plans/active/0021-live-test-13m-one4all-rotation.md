# ExecPlan 0021: 13m One4All Validation And Live-Test Strategy Switch

Status: implemented; awaiting review

Date: 2026-06-28

## Goal

Train a fresh One4All LSTM using the past 13 months of available data with the latest 1 month held out for DL validation, then switch the current paper live-test agent away from the old 15m dip/peak checkpoint toward the current guarded monthly regime-rotation strategy.

## Safety Constraints

- Paper/testing only. No Binance mainnet order path, credentials, or broker-native order requests.
- The live-test agent must continue to display `PAPER LIVE TEST - NO ORDERS` semantics.
- Unknown or insufficient monthly data must fail closed to no-trade.
- DL validation artifacts are research evidence only and must not bypass the guarded monthly selector.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- DL trainer: `scripts/train_all4one_multipair_lstm_best_min.py`
- Split: `--train-months 12 --validation-months 1 --calibration-months 0`
- Output: `labs/results/one4all_live_agent_13m12train_1val_20260628`

## Checklist

- [x] Run the 13m/1m One4All LSTM validation training.
- [x] Inspect validation metrics and artifacts.
- [x] Add a guarded monthly-rotation paper strategy mode to the current live-test agent.
- [x] Update `config/live-test-15m.yaml` to select the guarded monthly rotation mode.
- [x] Run compile/tests relevant to the changed scripts.
- [x] Update experience memory and research docs with training and wiring results.

## Results

- Training output: `labs/results/one4all_live_agent_13m12train_1val_20260628`
- Split: train start `2025-05-23T15:15:00+00:00`; validation `2026-05-23T21:15:00+00:00` to `2026-06-23T07:45:00+00:00`.
- Main validation metrics: `buy_auc=0.8513`, `market_confidence_auc=0.8552`, `pair_max_mean_auc=0.8855`, `pair_blacklist_mean_auc=0.8654`.
- Best one4all frontier row: 312 selected rows, 71.15% label win precision, 16.96% label recall.
- Live-test update: `scripts/live_test_15m.py` now supports `strategy_mode: guarded_monthly_rotation`; `config/live-test-15m.yaml` is switched to daily public candles, fixed 60-day guarded rotation, one paper entry per month, 30-day hold, and 20 bps fees.
- Verification: `python -m py_compile scripts/live_test_15m.py`, `.venv/bin/python -m py_compile scripts/live_test_15m.py`, and `.venv/bin/python scripts/live_test_15m.py --config config/live-test-15m.yaml --iterations 1 --refresh-seconds 0`.
- Experience memory: `docs/experiences/live-agent-13m-one4all-rotation-2026-06-28.md`.

## Acceptance Criteria

- Training writes `summary.json`, `validation_predictions.csv`, threshold frontiers, and a model checkpoint.
- The live-test agent can run in monthly rotation paper mode without loading the old dip/peak model.
- The paper agent emits no broker-native orders and remains no-trade when monthly history is insufficient.
- Final documentation names the exact artifacts and states that this is not a promoted live-trading strategy.
