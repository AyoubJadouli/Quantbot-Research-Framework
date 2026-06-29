# Architecture

Quantbot uses ports and adapters with a pure domain core.

```text
domain <- application <- ports <- adapters <- interfaces
```

The immutable action path is:

```text
MarketEvent -> FeatureSnapshot -> SignalProposal -> OrderIntent -> RiskDecision -> ShariaComplianceDecision -> KillSwitchDecision -> ExecutionPolicyDecision -> ApprovedPaperOrder -> BrokerPort
```

Strategies, models, notebooks, CLI commands, UI endpoints, and LLM supervisor code cannot bypass the approval path. P0 brokers are paper-only.

See `docs/architecture/` for event model, accounting, risk, execution, ML, and supervisor details.
