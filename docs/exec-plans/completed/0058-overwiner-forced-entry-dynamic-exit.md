# ExecPlan 0058: OverWiner Forced Entry And Dynamic Exit

Status: completed with one-price boundary protocol defect; family rejected; operational `NO_TRADE`

Date: 2026-07-05

## Objective

Build and test two separate compact neural models on the existing synchronized ten-pair one-minute
research panel:

1. a flat-state entry model that must select a pair and an approximate maximum holding time; and
2. an open-position exit model that sees the selected pair, entry state, elapsed time, current
   position path, and the current all-pair market state, then predicts whether to sell at the next
   open and the remaining time to a near-optimal exit.

There is no cash/no-trade class at a valid forced-research decision. After every exit the simulator
immediately selects the next position for the same next open, maximizing valid market
participation. This forced rule is an offline diagnostic only. Missing, stale, gapped, invalid, or
mismatched data still fail closed to the project's operational `NO_TRADE`; no broker or order path
may be added.

All data in this campaign are already consumed at the project level. The result may identify the
least-loss or best historical forced candidate, but cannot authorize paper, testnet, or live
trading.

## Frozen Information And Execution Contract

- Universe/order: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.
- Base features: the immutable `[656640,10,44]` causal OverWiner feature tensor for
  `[2025-04-01T00:00Z, 2026-07-01T00:00Z)`.
- Explicit OHLCV branch: rebuild the same complete panel from cached official public Spot archives.
  Express O/H/L/C as bps from the preceding close and volume as `log1p(base_volume)`. Fit both the
  44-feature and five-channel scalers on training rows only. Load the immediately preceding raw
  minute so the first row also uses its true previous close rather than a chunk-local proxy.
- Decision information is the completed candle at minute `t` and earlier.
- A flat decision buys at `open[t+1]`. An exit decision sells at `open[t+1]`; the just-observed
  close can be an input mark but never an execution price.
- One fully allocated long-only spot position; no overlap, leverage, shorting, derivatives, yield,
  stop repair, or hindsight fallback.
- Charge 21 bps exactly once per completed buy/sell trade. Replay unchanged test trades at 31 and
  41 bps for stress.
- Entry timeout choices: `5,15,30,60` minutes. The exit model can sell earlier, but an entry timeout
  and the absolute 60-minute cap are mandatory.
- When a valid exit executes, the forced entry model selects a new pair/timeout from the same last
  completed feature row and re-enters at that open. This defines maximum participation as zero
  valid idle minutes, not a promise of a fixed number of completions.

## Frozen Targets And Models

### Entry model

Input at each decision is all ten pairs' 44 indicators plus five scale-safe OHLCV channels. A
shared-pair snapshot encoder creates causal pair and market context. A joint 40-action head emits
one score for every `(pair, timeout)` combination. It has no cash class; stable flattened order
breaks ties. Supervision is exact next-open-to-next-open net return at the declared timeout, minus
the candidate's predeclared duration penalty for ranking only. The 21-bps economic return remains
separate and unmodified.

Output contract: selected pair, buy at the next open, selected maximum timeout, all 40 expected
utility scores, and the winning score margin.

### Exit model

Input includes the current all-pair encoded market, the selected pair's encoded entry state, pair
identity, entry-price-relative current net, elapsed/timeout/remaining fractions, and running MFE
and MAE from candles completed since entry. Broad deterministic pair/timeout sampling prevents
training only on hindsight-winning entries. The schedule cycles through the flattened 40-action
grid without using future-selected teacher actions, and trains every feasible elapsed minute seen
by replay rather than a sparse elapsed lattice.

For each open-position state, future candidate sell prices are next opens through the declared
timeout. Remaining times within 5 bps of the best future executable net form an acceptable exit
set. The model emits `P(sell_next_open)`, a 60-bin acceptable remaining-time distribution, and a
best-future-net estimate. Impossible bins beyond the selected timeout are masked in both training
and inference. Runtime sells if the frozen probability threshold fires, the predicted remaining
time is zero, or the timeout is reached.

## Frozen Selection Protocol

Use three expanding inner folds with a 61-minute purge:

- train April-June 2025, validate July 2025;
- train April-August 2025, validate September 2025;
- train April-October 2025, validate November 2025.

Search exactly four configurations from
`config/overwiner-forced-entry-exit.research.yaml`, with two epochs per model/fold. Entry decisions
and exit trajectories are deterministic bounded samples from training only. Select the candidate
with the greatest mean inner-fold forced-policy log return at 21 bps, then worst-fold return,
drawdown, and lower parameter count.

Refit the selected configuration on April-November for four epochs. December 2025 may select only
the sell probability threshold from `0.35,0.50,0.65`; ties prefer more trades, then lower
threshold. Freeze config, scalers, checkpoints, threshold, source hashes, and decision rule before
opening the one-time consumed score period `2026-01-01T00:00Z` through
`2026-06-30T23:00Z`.

No code, target, threshold, duration penalty, architecture, or timeout repair may use January-June
results. Any such change requires a new explicitly post-hoc version and cannot improve this run's
claim. The selection manifest is sealed after writing. Locked scoring creates an exclusive,
fsynced opened marker before model replay; a failed or interrupted score cannot be reopened under
the same campaign directory.

## Baselines And Reporting

Compare the two-model rollout with:

- the learned entry model held to its predicted fixed timeout;
- the best training-only constant `(pair, timeout)`;
- deterministic round-robin pairs at fixed 5/15/30/60-minute holds;
- 15/60-minute momentum and reversal at fixed 30-minute holds where practical.

Report exact sequential equity, net/gross mean and median per trade, break-even fee, completed
trades/day, exposure and valid idle minutes, win rate, profit factor, maximum drawdown, daily CVaR,
monthly returns, duration/timeout share, fee drag, symbol concentration, 21/31/41-bps stress, entry
action accuracy/regret, exit Brier/set likelihood/time error, and paired daily-log comparisons.

The best forced candidate is historically profitable only if it is positive after 21 bps, positive
in at least four of six score months, has maximum drawdown at most 25%, no pair above 35%, and
remains positive at 31 bps. Otherwise label it `BEST_FORCED_CANDIDATE_UNPROFITABLE`. Operational
action remains `NO_TRADE` in either case.

## Expected Outputs

- `src/quantbot/ml/overwiner_forced_entry_exit.py`
- `scripts/train_overwiner_forced_entry_exit.py`
- `config/overwiner-forced-entry-exit.research.yaml`
- focused target/model/replay/runner tests
- `labs/results/overwiner-forced-entry-exit/full-20260705-v1/**`
- report and concise experience memory

## Acceptance Checklist

- [x] Future mutations cannot alter earlier model inputs or decisions.
- [x] Explicit OHLCV rows align exactly with the immutable feature timestamps.
- [x] Scaling fits only training rows and all split boundaries purge 61 minutes.
- [x] Buy and sell execution both use the next open; fees occur exactly once per trade.
- [x] Entry has no cash class and always selects exactly one valid pair/timeout.
- [x] Exit state uses only the actual selected entry and path observed so far.
- [x] Exit targets include broad deterministic pairs, not only oracle winners.
- [x] Forced replay has zero overlaps, mandatory timeout, and zero valid idle minutes.
- [ ] Search and December calibration cannot open January-June. Final audit found that calibration
  terminal liquidation and score entry shared the `2026-01-01T00:00Z` open. A strictly disjoint
  post-run materiality replay selected the same threshold, but cannot restore holdout status.
- [x] Source/config/checkpoint/result hashes and complete trial ledgers are written.
- [x] Focused tests, Ruff, strict mypy, architecture, and relevant security checks pass.
- [x] Report and experience state consumed-data status and operational `NO_TRADE`.

## Outcomes

- Selected `medium_balanced` on the three purged pre-December folds and threshold 0.50 on
  December. Final fit used 120,000 entry rows and 660,000 exit states.
- The irreversible nominal January-June score completed 16,490 trades at 91.13/day, 100% valid exposure,
  and zero valid idle minutes. Gross mean was -0.4040 bps and net mean was -21.4040 bps at the
  frozen 21-bps cost; 100 USDT ended at `3.8529e-14` USDT.
- All profitability, monthly stability, drawdown, concentration, and 31-bps stress gates failed.
  Maximum pair capital-time share was 51.07%, and every entry selected the 60-minute timeout.
- Entry exact-action accuracy was 8.27% with 63.74-bps mean economic regret. Exit remaining-time
  error to the acceptable set was 14.13 minutes. The models were not sufficiently precise to
  overcome costs.
- Final artifact manifest contains 12 entries and re-hashed with zero mismatches. The full report
  is `docs/research/overwiner-forced-entry-dynamic-exit-report-2026-07-05.md`; durable memory is
  `docs/experiences/overwiner-forced-entry-dynamic-exit-2026-07-05.md`.
- Focused tests passed 18/18. The broader suite passed 533 tests; its sole failure was an unrelated
  UI E2E requiring absent `data/klines/public_2y_top_halal_5m` candle fixtures. Architecture and
  secret checks passed; optional scanners unavailable in the environment were reported.
- Final audit found a shared boundary price: December terminal liquidation and the score's first
  entry both used the January 1 00:00 open. Replaying calibration to a December 31 23:59 terminal
  open left all three threshold metrics and the 0.50 winner unchanged to recorded precision. The
  result remains rejection evidence but is classified as boundary-overlapped consumed history,
  not a pristine locked holdout.
- Decision: reject more forced candle-only turnover or post-score repair. Operational action stays
  `NO_TRADE`; no broker or mainnet order path was added.

## Decision Log

- 2026-07-05: Interpret "no trade is not an option" as forced selection only when research inputs
  are valid. Operational data/model failures continue to abstain under project policy.
- 2026-07-05: Use next-open exits rather than future-close fills so a completed candle cannot be
  used as both new information and its own execution price.
- 2026-07-05: Freeze four compact snapshot encoders. Existing lagged indicators already carry
  multi-horizon history; previous larger recurrent/attention searches did not justify another
  large capacity sweep.
- 2026-07-05: Use broad deterministic exit-state sampling and set-valued near-best exit labels to
  reduce exact-peak instability and future-winner selection bias.
- 2026-07-05: Architecture audit rejected hindsight-selected exit trajectories, sparse elapsed
  training, unmasked remaining-time bins, chunk-local first-row OHLCV scaling, and a
  procedural-only score lock. Correct all five before opening the bounded search.
- 2026-07-05: Bound the full-grid exit sample to 8,000 training entries per inner fit and 24,000
  for the final refit. This produces approximately 220,000 and 660,000 open-position states while
  keeping all elapsed minutes represented.
- 2026-07-05: Add conservative candle-envelope intratrade drawdown, holding-minute concentration,
  entry regret, exit calibration, paired daily comparisons, and 15/60-minute causal momentum and
  reversal baselines before freezing source hashes.
- 2026-07-05: Post-score audit identified the calibration/score shared boundary open. Record the
  defect without reopening or repairing the immutable run; withdraw the strictly disjoint holdout
  claim. A post-rejection materiality replay preserved threshold 0.50 and every displayed
  calibration metric.
