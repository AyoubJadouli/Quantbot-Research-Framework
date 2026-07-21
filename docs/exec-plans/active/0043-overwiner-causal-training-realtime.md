# ExecPlan 0043: OverWiner Causal Training, Validation, And Realtime Inputs

Status: complete; acceptance result `NO_TRADE`

Date: 2026-07-02

## Objective

Turn the completed OverWiner feature/target store into a reproducible causal deep-learning
experiment. Search a bounded family of sequence models using training plus calibration data only,
freeze the best supported model/rule, evaluate it once on the locked February-June 2026 period,
and prepare a public-data realtime feature path with the identical ten-pair/44-feature schema.

## Scope

- Reuse `data/processed/overwiner-15m-1m` without mixing target arrays into features.
- Train candidate architectures on April-November and select architecture/epoch on December;
  refit on April-December and select the fixed-horizon pair policy on January.
- Open February-June 2026 once after selection; report each month and symbol.
- Compare small GRU/LSTM sequence configurations under a fixed maximum trial budget and
  no-improvement stopping rule.
- Predict fee-adjusted terminal returns at fixed 5/15/30/60-minute exits rather than imitating the
  exact best future close as the primary objective.
- Produce per-pair/horizon mean net, ordered q10/q50/q90, `P(net>0)`, and `P(net>=30)` outputs.
- Select at most one pair and horizon, or `NO_TRADE`, using validation-calibrated conservative
  utility. Backtest next-open entries and the already fee-adjusted realized terminal targets.
- Prepare realtime public one-minute candles into the exact frozen feature schema; reject stale,
  incomplete, gapped, reordered, or mismatched panels.

## Non-Goals

- No guarantee or search for a mathematically “perfect” causal model.
- No threshold, feature, label, or architecture repair after viewing the test period.
- No mainnet/testnet orders, credentials, broker-native requests, or live authority.
- No use of the phase-one future-winner/oracle action as an input feature.
- No inference from partial one-minute candles or fabricated order-book data.

## Context

The phase-one oracle reached an impossible 100% win rate because it used future pair and exit
knowledge. Previous One4All and 100-trial GRU work showed that such labels can be statistically
attractive but fail causal fee-positive validation. This campaign therefore predicts coherent
fixed-horizon net outcomes, keeps an explicit `NO_TRADE`, and preserves a locked test.

MPS/CUDA are unavailable in the current environment, so the search must be CPU-bounded. “Continue
training until best” is implemented as a predeclared maximum of eight unique trials, early stopping
inside each trial, and campaign termination after three consecutive non-improving completed trials
once at least four have run. This prevents an unbounded search from turning validation into training.

## Safety Impact

- Checkpoints are research-only and `deployment_ready=false` unless every promotion gate passes.
- Missing/unready checkpoint, feature/schema mismatch, stale or gapped data, and uncalibrated
  output remain `NO_TRADE`.
- Realtime code reads official public market data only and never imports a broker implementation.
- The fail-closed strategy continues to emit `SignalProposal` only.

## Model And Target Design

At each completed minute, a causal sequence encoder consumes `[history, 10 pairs, 44 features]`.
Per-pair encoders share weights; the cross-pair representation feeds a GRU/LSTM temporal trunk.
For each pair and exit horizon in `[5, 15, 30, 60]`, heads predict:

- mean terminal net bps;
- monotone q10/q50/q90 terminal net bps;
- probability of positive net;
- probability of at least 30 net bps.

Loss combines MSE on an explicitly winsorized target, pinball quantile loss, and unweighted proper
binary losses. The 30-net-bps head learns `P(net>=30 | net>0)` on positive rows and is multiplied by
`P(net>0)` to preserve probability coherence.
The exact future best pair/close remains diagnostic-only. The model ranks candidates by a
validation-calibrated conservative score using q10, expected net, and probability gates.

## Search And Validation Protocol

- Maximum trials: 8; minimum trials: 4; campaign patience: 3 non-improvements.
- Per-trial epoch early stopping on December proper-scoring loss.
- Every chronological training row is consumed; recurrent state is carried across detached chunks.
- Rule frontier is selected on January predictions only.
- Selection requires adequate trade count and positive validation net to authorize active test
  behavior. Otherwise the frozen operational policy is `NO_TRADE`; a least-bad active test may be
  reported only as a diagnostic.
- Test: February 1 through July 1, 2026 exclusive, with monthly and symbol concentration.
- Stress report includes +1/+2/+5 bps extra round-trip friction.

The January threshold frontier was widened after a one-trial selection-only smoke run showed the
initial frontier was mechanically too restrictive. February-June targets remained unopened, but
this is adaptive January reuse rather than one-shot calibration and is recorded as a limitation.

## Files Expected To Change

- `src/quantbot/ml/overwiner_model.py`
- `src/quantbot/ml/overwiner_validation.py`
- `src/quantbot/ml/overwiner_realtime.py`
- `scripts/train_overwiner_models.py`
- `scripts/prepare_overwiner_realtime.py`
- `config/overwiner-training.research.yaml`
- focused unit tests for model/loss, validation/backtest, and realtime data
- `docs/research/overwiner-strategy.md`
- `docs/experiences/overwiner-causal-training-2026-07-02.md`
- `docs/experiences/README.md`

## Milestones

- [x] Implement causal multitask model, chronological trainer, losses, and checkpoint contract.
- [x] Implement validation-only rule selection and fixed-horizon paper backtest.
- [x] Implement exact-schema realtime public-data preparation and fail-closed state.
- [x] Run bounded architecture/optimizer search and freeze the winner.
- [x] Evaluate the frozen policy on February-June and run fee stress.
- [x] Record artifacts, negative results, and decision in durable experience memory.
- [x] Run focused tests and relevant architecture/security checks.

## Acceptance Criteria

- Every model input is derived solely from feature rows at or before its decision timestamp.
- Train-only scaling, 60-minute purges, stable symbol order, and physical target separation are
  asserted by tests and metadata.
- Search count, seeds, epochs, candidate configs, validation metrics, rules, and stop reason are
  saved.
- Test values do not participate in architecture, epoch, threshold, or rule selection.
- Report net return after 21 bps, trade/win counts, average/median trade, drawdown, monthly/symbol
  concentration, proper-scoring metrics, and fee stress.
- Realtime output reproduces offline features for the same completed candles and fails closed on
  gaps/staleness/schema mismatch.
- No active promotion occurs without positive supported validation and locked-test evidence.

## Observability Impact

The campaign writes a trial ledger, epoch histories, calibration frontier, predictions, trades,
monthly/symbol metrics, checkpoint hashes, split/schema hashes, and a realtime readiness state. No
credentials or private account data are involved.

## Migration And Rollback

No existing model or broker schema changes. Delete only the new OverWiner training/realtime files
and ignored generated artifacts to roll back. The phase-one dataset remains valid independently.

## Decision Log

- 2026-07-02: Use fixed executable horizons for the primary objective; keep exact best-close labels
  auxiliary/diagnostic because earlier exact-peak models did not generalize.
- 2026-07-02: Interpret the user’s request to continue until the best result as a bounded,
  validation-only search with patience, not unlimited validation overfitting.
- 2026-07-02: Use a single locked February-June test after January model/rule selection; later
  expanding-fold retraining is prepared but not allowed to repair this first test.
- 2026-07-02: CPU-only environment requires compact shared pair encoders and sampled training
  chunks; realtime continuation carries recurrent state through every minute.
- 2026-07-02: Weighted BCE was rejected before the campaign because its raw sigmoid is not a
  calibrated probability. Use unweighted proper BCE and a coherent conditional 30-bps head.
- 2026-07-02: The best of five candidates was a one-layer 48-hidden GRU at epoch three. Campaign
  patience stopped the declared maximum-eight search after three non-improving candidates.
- 2026-07-02: Zero of 1,536 January candidates passed every validation gate. Freeze operational
  `NO_TRADE`; retain the active rule only as a clearly rejected diagnostic.

## Discovered Issues

- MPS is built into Torch but unavailable; CUDA is unavailable.
- The full repository still has one unrelated UI smoke failure caused by a missing legacy 5m candle
  fixture and a pre-existing Bandit finding in Aegis Flow; new files must remain clean independently.
- The executed January grid was broadened after a selection-only smoke run. This does not expose
  February-June, but it weakens any one-shot-calibration claim.
- The fixed-horizon MVP chooses a pair dynamically but freezes one global horizon. It is not yet the
  intended open-position `EXIT_NOW`/`HOLD_ONE_MINUTE` model.
- The realtime work ends at exact-schema input/state preparation; it is not connected to the
  existing strategy adapter or an execution path.

## Final Evidence

- Full run: `labs/results/overwiner-causal-training/full-20260702-v1/summary.json`.
- Duration: 640.96 seconds; five candidate models evaluated; three-seed final ensemble.
- Selected model: GRU, hidden 48, pair embedding 8, head 64, dropout 0.10, epoch 3; December loss
  0.194309.
- Operational policy: `NO_TRADE`; zero of 1,536 January candidates passed all constraints.
- Operational February-June: zero trades, zero loss.
- Rejected diagnostic: four trades, two wins, -21.147 summed net bps, -21.351 compounded bps,
  58.97 bps maximum drawdown; +5 bps stress summed -41.147 bps.
- Test forecast evidence: positive-event Brier/ECE 0.14229/0.00790, 30-bps Brier/ECE
  0.05744/0.01031, quantile mean absolute coverage error 0.00914.
- Realtime/offline handoff parity: maximum absolute feature difference `2.85e-05`.
- Final public smoke: validated `[1,4320,10,44]` through `2026-07-02T14:26:00Z`, with 2,307
  continuation rows, `reset_state=false`, and operational authority still `NO_TRADE`.
- Exact artifacts, checkpoint hashes, source hashes, provenance correction, and adaptive-selection
  disclosure: `labs/results/overwiner-causal-training/full-20260702-v1/run-evidence.json`.
- Durable memory: `docs/experiences/overwiner-causal-training-2026-07-02.md`.
- Verification: 80 focused OverWiner tests passed; Ruff and strict mypy passed for all new source;
  focused Bandit and architecture checks passed. Full `.venv` suite: 178 passed, one unrelated UI
  failure because `data/klines/public_2y_top_halal_5m` is absent. `make test` itself also uses a
  system Python missing `pytest-cov`; the equivalent `.venv` run produced the full result above.
