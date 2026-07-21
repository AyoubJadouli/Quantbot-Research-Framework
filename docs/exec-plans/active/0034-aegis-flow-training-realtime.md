# ExecPlan 0034: AegisFlow Training And Real-Time Paper Test

Status: pipeline and simulator implemented; model training blocked on sufficient prospective L2 data

Date: 2026-07-01

## Goal

Create a high-selectivity AegisFlow profile, prospective public-L2 recorder, competing-risk dataset builder, causal TCN trainer, checkpoint loader, and refreshing real-time paper simulator.

## Safety

- Public data and paper simulation only.
- No authenticated or mainnet order functionality.
- Never describe shadow, candle, synthetic, futures, or cross-exchange training as a Binance Spot L2 model.
- Dataset and model readiness fail closed.
- Trained checkpoints remain research-only and cannot bypass approval, risk, or compliance gates.

## Checklist

- [x] Add high-selectivity parameters based on predecessor loss economics.
- [x] Add public ten-pair depth20 and aggregate-trade recorder.
- [x] Add deterministic sequence feature and competing-risk label builder.
- [x] Add residual TCN multi-head trainer with chronological purged splits.
- [x] Add optional checkpoint loading to the real-time simulator.
- [x] Add refreshing shadow-mode paper simulator and JSON state output.
- [x] Smoke-test public recording and simulator.
- [ ] Record sufficient prospective L2 history.
- [ ] Install optional PyTorch dependency and train a valid checkpoint.
- [ ] Run queue-aware walk-forward backtest and sustained paper campaign.

## Evidence

- Recorder smoke: 88 depth snapshots and 37 aggregate trades across 10 pairs; zero reconnects.
- Recorder manifest: `/private/tmp/aegis-flow-l2-smoke.jsonl.gz.manifest.json`.
- Dataset readiness correctly rejected the smoke recording with zero four-hour labeled samples.
- Training readiness correctly reported missing optional PyTorch dependency.
- Simulator smoke fetched all 10 public Spot books and remained `NO_TRADE` during warmup.
- Focused AegisFlow tests: 7 passed; adjacent strategy/risk regression set: 16 passed.
- Ruff checks, Python compilation, and `architecture_check=PASS` completed.

## Decision

The operational framework is ready for data collection and shadow paper testing. A trained model was not fabricated because the required historical Binance Spot L2 outcomes do not yet exist locally. Begin prospective collection; train only after readiness and label checks pass.
