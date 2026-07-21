# ExecPlan 0042: OverWiner 15-Month One-Minute Research Dataset

Status: completed; phase-one dataset accepted; causal model remains `NO_TRADE`

Date: 2026-07-02

## Objective

Build a research-only `OverWiner` experiment over exactly 15 closed calendar months of synchronized
one-minute Binance Spot candles. At every completed minute, expose causal ten-pair features and
fee-aware future outcome targets that can train a sequence model to choose one pair or `NO_TRADE`
and later choose `EXIT_NOW` or `HOLD`. Report the clairvoyant upper bound separately from any
causal/model result.

## Scope

- Fixed period: 2025-04-01 00:00 UTC through 2026-07-01 00:00 UTC exclusive.
- Fixed long-lived research universe: BTC, ETH, SOL, XRP, BNB, DOGE, SHIB, ADA, AVAX, and TRX,
  all quoted in USDT.
- Official public Binance Spot one-minute archives with warmup before the scored period.
- Completed-bar features, next-minute-open entry, and exits within a maximum of 60 minutes.
- Exactly 21 bps total cost for a completed buy/sell round trip.
- Dense, physically separated causal feature and future-target arrays with availability masks,
  hashes, split metadata, and a lazy/stateful sequence loader.
- A one-position, non-overlapping dynamic-programming oracle used only as a hindsight upper bound.
- A fail-closed strategy adapter for future frozen model outputs; no trained model is assumed ready.

## Non-Goals

- No Binance mainnet, testnet, credential, or broker-native order path.
- No claim of guaranteed profit, causal profitability, halal approval, or deployability.
- No use of the exact future winner/exit as a live feature or primary deployable model output.
- No fabricated order-book, spread, or trade-flow data from candles.
- No threshold or architecture tuning against the reported oracle result.

## Context

Prior All4One and One4All experiments showed that exact future maxima and high target-touch rates
did not generalize after fees. The preferred project direction is a coherent distribution of
executable net PnL, conservative utility, uncertainty-aware abstention, and an explicit
`NO_TRADE`. Existing code is hard-coded to five-minute/20-bps contracts, so OverWiner receives a
new isolated implementation.

The fixed ten-pair universe is a mechanically pre-screened research shortlist with complete
history. Every asset remains `needs_scholar_review`; this universe is not a fatwa or approved
allowlist. Freezing the list avoids using short-history MEGA/RE entries and avoids silently changing
the pair dimension through the 15-month panel.

## Safety Impact

- Research and paper outputs only.
- Unknown schema, stale/gapped data, missing model readiness, `NO_TRADE`, or insufficient
  calibrated utility must emit HOLD/abstain.
- Future targets remain in separate files and are banned from the feature schema.
- Only `SignalProposal` may be emitted by the optional adapter.

## Design

1. Build synchronized causal features shaped `[time, 10 pairs, features]`.
2. Label next-open entries with fee-adjusted terminal close returns at 5/15/30/60 minutes,
   60-minute MFE/MAE, best-close exit minute/net, and conservative first-touch events.
3. Choose one local hindsight winner or `NO_TRADE` for teacher/diagnostic use.
4. Solve the globally best non-overlapping sequence of those bounded trades with backward dynamic
   programming. This result is labeled `oracle_upper_bound`, never `strategy_return`.
5. Store timestamps, availability, features, targets, sample/split index, manifest, trades, monthly
   results, and dataset card. Sequence windows are sliced lazily; stateful chunks can carry recurrent
   state across all prior history without materializing expanding copies.
6. Future trainable outputs are ordered net-PnL quantiles, derived win/downside probabilities,
   CVaR, uncertainty/OOD, conservative utility, selected pair/`NO_TRADE`, and in-position
   `EXIT_NOW`/`HOLD_ONE_MINUTE`.

## Files Expected To Change

- `src/quantbot/research/overwiner.py`
- `src/quantbot/data/public_archive.py`
- `src/quantbot/ml/overwiner.py`
- `src/quantbot/strategy/overwiner.py`
- `scripts/run_overwiner_15m.py`
- `config/overwiner.research.yaml`
- focused unit tests for research, data, ML storage, and strategy contracts
- `docs/research/overwiner-strategy.md`
- `docs/experiences/overwiner-15m-1m-2026-07-02.md`
- `docs/experiences/README.md`

## Implementation Milestones

- [x] Implement public archive loading and exact coverage validation.
- [x] Implement causal feature panel and leakage invariants.
- [x] Implement 60-minute fee-aware labels and bounded oracle optimizer.
- [x] Implement model-ready storage, lazy history loader, and purged split metadata.
- [x] Implement fail-closed future model adapter.
- [x] Download/verify all ten pairs and run the complete 15-month experiment.
- [x] Record evidence, limitations, and the next model-training decision.

## Test Plan

- Future-candle mutation cannot change earlier feature rows.
- Entry is the next minute open and a complete trade loses exactly 21 bps when price is flat.
- Same-minute target/stop collision resolves stop-first.
- Winner is the maximum positive net pair; otherwise `NO_TRADE`.
- Dynamic-programming trades never overlap and beat or equal the greedy/local alternatives.
- Pair order and availability masks are deterministic; missing/gapped inputs fail closed.
- Feature schema contains no future target.
- Sequence order is oldest-to-newest and includes the immediately previous completed row.
- Splits are timestamp-based with at least a 60-minute purge; scaler fits train only.
- Manifest/schema hashes reproduce deterministically.
- Strategy adapter emits only `SignalProposal` and abstains on mismatch, stale/gapped data, or an
  unready model.

## Observability Impact

The run writes coverage/gap counts, source hashes, feature/target schema hashes, fee and timestamp
semantics, oracle trade/month/symbol concentration, and daily log-equity. It does not emit private
or credential-bearing data.

## Migration Impact

None. Existing All4One, ChronosEdge, flat multi-timeframe, and GRU artifacts remain unchanged.

## Rollback

Delete only the new OverWiner source/docs/tests and ignored generated data/result directories. No
schema migration or broker state is changed.

## Acceptance Criteria

- Ten symbols each have complete synchronized scored coverage or the run stops without results.
- Scored timestamps cover exactly the declared 15 closed months, minus only the final 60-minute
  label tail which is explicitly masked rather than silently dropped.
- All reported trade economics include the declared 21-bps round-trip fee.
- Oracle and causal/model metrics are unmistakably separated; if no model is trained, the summary
  says so and deployment remains `NO_TRADE`.
- Generated arrays can be consumed lazily in chronological order with targets physically separate.
- Focused tests, architecture check, and security/secret checks pass, or limitations are recorded.

## Decision Log

- 2026-07-02: Interpret 21 bps as the project-standard total round-trip cost, not 21 bps per side.
- 2026-07-02: Bound a trade to 60 minutes because an unbounded “best exit” is not a stable training
  target and conflicts with the project’s CDOS-30 design.
- 2026-07-02: Freeze the prior long-lived ten-pair research universe so every pair can cover the
  full period. The list is mechanically screened only and not halal-approved.
- 2026-07-02: Keep exact best-pair/best-exit labels as teacher diagnostics. The recommended model
  predicts coherent net-return distributions and conservative utility instead.

## Discovered Issues

- The existing compact candle downloader compares new microsecond archive timestamps with
  millisecond bounds and can fall back to thousands of REST requests. OverWiner uses a dedicated
  unit-aware archive loader.
- Only BTC/ETH/SOL were cached initially; seven additional symbol histories are required.
- The filesystem has limited free space, so rolling sequence copies are prohibited.

## Final Evidence

- Complete raw coverage: 701,280 one-minute rows per symbol from 2025-03-01 through 2026-06-30,
  including warmup; zero missing/duplicate/extra minutes.
- Scored store: 656,640 timestamps, ten pairs, 44 causal features per pair, all finite and all
  available. Complete 60-minute labels exist for 656,580 rows; the final 60 are explicitly masked.
- Model-ready store: `data/processed/overwiner-15m-1m/` (about 1.5 GiB), with features and targets
  physically separated and reproducibility hashes verified against current source/config files.
- Oracle diagnostic: 57,837 non-overlapping hindsight trades, 57,837 / 0 wins/losses, 31.65 average
  and 20.75 median net bps after 21 bps per completed round trip, 6.69-minute average hold, and
  58.92% exposure. Future knowledge compounded 100 USDT to 8.42e80 USDT; this is explicitly an
  unattainable teacher ceiling, not causal performance. Equal-weight hold was -3,792.60 bps.
- Summary: `labs/results/overwiner-15m-1m/summary.json`.
- Data manifest: `labs/results/overwiner-15m-1m/data-manifest.json`.
- Research/experience docs: `docs/research/overwiner-strategy.md` and
  `docs/experiences/overwiner-15m-1m-2026-07-02.md`.
- Verification: 44 focused OverWiner/archive tests passed; strict mypy and Ruff passed on all new
  source/runner files; architecture and import contracts passed; focused Bandit and the secret scan
  passed; `git diff --check` passed.
- Full suite: 142 passed with the known unrelated UI smoke test deselected. Running that test alone
  still fails because its pre-existing `data/klines/public_2y_top_halal_5m` fixture directory is
  absent. Full repository Bandit remains nonzero because of the pre-existing
  `torch.load(..., weights_only=False)` in `src/quantbot/ml/aegis_flow.py`; no new-file Bandit issue
  remains.
