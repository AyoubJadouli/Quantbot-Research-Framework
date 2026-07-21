# AegisFlow Adaptive Barrier Framework

Status: framework implemented; no trained model or L2 performance result

Last updated: 2026-07-01

## Compact Summary

Created AegisFlow, a research-only framework that replaces the predecessor's fixed TP/four-hour timeout with competing-risk predictions, a bounded dynamic TP, a non-widening adaptive stop, an immutable hard stop, and valid-tick passive price improvement. It emits `SignalProposal` only. This is architecture evidence, not profitability evidence.

## Artifacts

- Strategy framework: `src/quantbot/strategy/aegis_flow.py`
- Configuration: `config/aegis-flow.research.yaml`
- Strategy specification: `docs/research/aegis-flow-strategy.md`
- Tests: `tests/unit/test_aegis_flow_strategy.py`
- ExecPlan: `docs/exec-plans/active/0033-aegis-flow-adaptive-barrier-framework.md`

## Design Decisions

- One DeepLOB/TCN encoder is intended to feed entry-fill, TP-first, stop-first, timeout, MFE, MAE, and uncertainty heads.
- Pair ranking uses conservative net expected utility rather than multiplying generic confidence scores.
- A long position's adaptive stop updates monotonically upward and can never cross below the hard-stop boundary.
- Price improvement uses valid `tickSize` increments and post-only bounds. Extra decimal places and same-price queue jumping are explicitly rejected assumptions.
- Fully funded risk-reducing paper sells may bypass the minimum expected-edge check; all other safety gates remain active.

## Evidence

- Initial focused command: `python -m pytest -o addopts='' tests/unit/test_aegis_flow_strategy.py`
- Initial result: 5 passed on 2026-07-01.
- Final adjacent regression command: `python -m pytest -o addopts='' tests/unit/test_aegis_flow_strategy.py tests/unit/test_orderbook_stability_strategy.py tests/unit/test_orderbook_stability_proxy.py tests/unit/test_cost_risk_compliance.py`
- Final adjacent regression result: 14 passed on 2026-07-01.
- Architecture result: `architecture_check=PASS`; import-linter unavailable.
- Full unit collection limitation: six unrelated modules could not import because `joblib` is absent from the current environment.

## Limitations

- No prospective L2 training dataset exists.
- No DeepLOB/TCN competing-risk model has been trained or calibrated.
- No queue-aware AegisFlow backtest or paper campaign has run.
- The requested-price metadata is used only by the existing paper approval path.

## Decision And Next Action

Keep AegisFlow as an active research framework. Next build the prospective L2 recorder and deterministic competing-risk labeler; do not promote without conservative walk-forward replay evidence.
