# ExecPlan 0033: AegisFlow Adaptive Barrier Framework

Status: active; framework implemented, model and L2 replay pending

Date: 2026-07-01

## Goal

Create a research-only framework for dynamic order-book entry, take-profit, and non-widening stop-loss decisions using a future DeepLOB/TCN competing-risk model. Add valid-tick price improvement without claiming queue priority that the exchange cannot provide.

## Safety Constraints

- No mainnet trading path, credentials, signed requests, or live cancel/replace commands.
- Strategy emits `SignalProposal` only; paper approval remains mandatory.
- Hard stop cannot be widened by model output.
- Risk-reducing sells may bypass only the expected-edge gate, never inventory, stale-data, reconciliation, compliance, kill-switch, or other risk gates.
- Invalid book, tick, model state, probability distribution, or execution state fails closed.

## Deliverables

- `src/quantbot/strategy/aegis_flow.py`: model contract, utility, ranking, priority pricing, dynamic barriers, and signals.
- `config/aegis-flow.research.yaml`: example research configuration.
- `docs/research/aegis-flow-strategy.md`: complete strategy, training, replay, and safety specification.
- `tests/unit/test_aegis_flow_strategy.py`: invariant and approval-path tests.
- `docs/experiences/aegis-flow-framework-2026-07-01.md`: durable experience memory.

## Checklist

- [x] Define name, model outputs, utility, barriers, and state machine.
- [x] Implement tick-aware passive price improvement.
- [x] Implement immutable hard stop and non-widening adaptive stop.
- [x] Permit fully funded protective paper sells through the expected-edge gate.
- [x] Add focused unit tests.
- [x] Add framework documentation and example configuration.
- [ ] Train and calibrate a DeepLOB/TCN competing-risk model.
- [ ] Record prospective 10-pair L2 data.
- [ ] Run queue-aware walk-forward replay and decide whether to retain or reject the strategy.

## Acceptance Evidence

- Focused tests must cover valid tick priority, malformed probability rejection, stop non-widening, adaptive-stop exit, requested paper price propagation, and protective-sell risk handling.
- Architecture check must pass.
- Strategy must remain paper/research-only.
- `python -m pytest -o addopts='' tests/unit/test_aegis_flow_strategy.py tests/unit/test_orderbook_stability_strategy.py tests/unit/test_orderbook_stability_proxy.py tests/unit/test_cost_risk_compliance.py` passed 14 tests on 2026-07-01.
- `make architecture-check` returned `architecture_check=PASS`; import-linter was not installed.
- Repository-wide unit collection remains blocked by the pre-existing missing `joblib` dependency in six unrelated ML/research test modules.

## Decision

Framework construction is permitted. Promotion is blocked until a trained model and prospective L2 replay demonstrate positive conservative net utility with calibrated uncertainty.
