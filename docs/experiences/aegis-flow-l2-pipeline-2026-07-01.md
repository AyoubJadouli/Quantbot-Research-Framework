# AegisFlow L2 Training Pipeline And Real-Time Simulator

Status: pipeline validated; trained checkpoint pending data

Last updated: 2026-07-01

## Compact Summary

Implemented the prospective data, label, training, checkpoint, and real-time paper-test path for AegisFlow. A three-second public-stream request produced a short smoke artifact, but the label builder correctly rejected it as insufficient for four-hour outcomes. No invalid proxy checkpoint was created. The simulator runs now in explicit shadow mode and can load a future local TCN checkpoint.

## Artifacts

- High-selectivity config: `config/aegis-flow.high-selectivity.research.yaml`
- Recorder: `scripts/record_aegis_flow_l2.py`
- Dataset builder: `src/quantbot/ml/aegis_flow_dataset.py`, `scripts/build_aegis_flow_dataset.py`
- Trainer/checkpoint loader: `src/quantbot/ml/aegis_flow.py`, `scripts/train_aegis_flow_model.py`
- Simulator: `scripts/simulate_aegis_flow_live.py`
- Tests: `tests/unit/test_aegis_flow_pipeline.py`, `tests/unit/test_aegis_flow_strategy.py`
- Workflow doc: `docs/research/aegis-flow-training-and-realtime.md`
- ExecPlan: `docs/exec-plans/active/0034-aegis-flow-training-realtime.md`

## Evidence

- Public recorder smoke requested 3 seconds and completed after connection setup in 8.01 seconds.
- Captured 88 depth20 snapshots and 37 aggregate trades across all 10 configured pairs, with zero reconnects.
- Smoke SHA-256: `bcd0b6e273f9bfb9a16fa147f358210146afab202c92f7a0869e5397f5e7ddda`.
- Dataset builder result: `dataset_not_ready`, zero labels, at least 24 hours plus four-hour futures required.
- Trainer result: `training_blocked`, optional PyTorch dependency absent.
- Real-time simulator one-tick smoke: fetched 10 books, wrote `/private/tmp/aegis-flow-state.json`, and remained `NO_TRADE` during warmup.
- Focused tests: 7 passed; adjacent strategy/risk regression set: 16 passed.
- Ruff checks and Python compilation passed; `architecture_check=PASS`.

## Parameters

- High-selectivity thresholds: fill >= 0.65, TP-first >= 0.75, uncertainty <= 0.12, expected utility >= 8 bps.
- Default TP/SL: +50/-30 bps; hard stop 60 bps.
- Fees: 10 bps per side; max spread 12 bps; one-tick entry improvement with 2 bps maximum concession.
- Model: 120 one-second steps, 64 hidden channels, four residual dilated TCN blocks, 20% dropout, multi-head fill/outcome/excursion losses.
- Split: chronological 70/15/15 with five-hour purge before later folds.

## Decision And Next Action

Run the public recorder continuously. An engineering checkpoint requires at least seven days; economic evaluation should use 30-90 days. Until then, use the simulator only in `SHADOW MODEL (UNTRAINED)` mode and do not interpret its probabilities as learned forecasts.
