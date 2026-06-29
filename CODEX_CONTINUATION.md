# Codex Continuation Roadmap

P0 completed: offline deterministic research/paper-trading vertical slice with no mainnet path.

## 1. P1 public-data hardening
Rationale: live-public paper mode needs robust stream reconnect and resnapshot without orders. Dependencies: current replay/orderbook. Files: `adapters/binance_public`, `data/orderbook.py`, `monitoring/metrics.py`. Acceptance: 24h public stream soak, gap resnapshot, no private endpoints. Tests: mocked reconnect, sequence gaps, stale feed. Risks: accidental private endpoint. Rollback: remove adapter wiring.

## 2. P1 disabled Binance Spot Testnet adapter
Rationale: test execution semantics without mainnet. Dependencies: explicit human approval and secrets handling. Files: `ports/broker.py`, `adapters/binance_testnet`, `config/providers.example.yaml`. Acceptance: disabled by default, no mainnet URLs, credentials only via secrets, integration evidence. Tests: dry-run, mocked timeout unknown, reconciliation. Risks: credential leakage. Rollback: feature flag off.

## 3. P2 prospective L2 collector and dataset manifest
Rationale: honest microstructure research needs prospective L2 with checksums. Dependencies: public-data hardening. Files: `scripts/record_public_stream.py`, `data/manifests.py`, `docs/architecture/event-model.md`. Acceptance: deterministic manifests, gap reports, compression, privacy review. Tests: golden replay. Risks: large data. Rollback: delete collected data and manifests.

## 4. P2 fill-probability and adverse-selection model
Rationale: passive execution needs fill and post-fill loss estimates. Dependencies: L2 collector. Files: `execution/fills.py`, `ml/baseline.py`, `research/validation.py`. Acceptance: purged validation, calibrated probabilities, net-edge target, model card. Tests: calibration, drift, leakage. Risks: overfitting. Rollback: disable model gate.

## 5. P3 extended shadow operation
Rationale: observe abstentions/denials/live-public data before Testnet. Dependencies: public data and model lifecycle. Files: `simulation/engine.py`, `monitoring`, `reporting`. Acceptance: 30-day paper report, no unreconciled states, all denials audited. Tests: crash recovery and replay equivalence. Risks: false confidence from paper. Rollback: return to offline only.

## Later phases
- P4 controlled Testnet experiments after security/compliance review.
- P5 production-readiness review.
- Mainnet remains blocked pending explicit human, legal, security, Sharia, and quantitative approval.
