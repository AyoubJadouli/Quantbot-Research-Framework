# ExecPlan 0059: OverWiner Iterative False-Positive Buy Refiner

Status: active

Date: 2026-07-05

## Objective

Add a research-only precision refiner above a freshly trained two-epoch `medium_balanced`
OverWiner entry/exit model. The base model first emits its normal sequential trade ledger. A small
secondary classifier predicts whether each proposed buy will finish net-positive after the exact
dynamic exit with a 31-bps robust cost label (the 21-bps fee plus a 10-bps buffer). It may veto a
buy and hold cash.

Refinement is iterative hard-negative mining: after each two-epoch refiner round, training-only
false positives receive more weight and the model trains again. The round is selected on November,
the acceptance threshold is selected on strictly disjoint December data, and January-June is a
single post-hoc consumed diagnostic. Profitability is a constraint to test, not a promised result.

No prior sealed model, runner, checkpoint, manifest, or result artifact is modified. No broker,
testnet, or mainnet order path is added.

## Frozen Data And Execution Contract

- Reuse the complete synchronized ten-pair one-minute panel and true previous-close OHLCV branch
  from Plan 0058.
- Universe/order remains `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.
- Base architecture is exactly `medium_balanced`: pair hidden 32, pair embedding 8, context 48,
  exit hidden 64, dropout 0.10, learning rate 0.0007, duration ranking penalty 0.10 bps/minute.
- Every base entry and exit model fit uses exactly two epochs. Entry timeouts remain 5/15/30/60;
  dynamic exit threshold remains 0.50; buy and sell both execute at the next open.
- Base ledgers remain one fully allocated long Spot position with immediate re-entry and one
  21-bps fee per completed round trip. The refiner only removes complete base trades. It never
  changes their pair, entry, exit, holding time, price, or gross return.
- A rejected base trade becomes cash for that exact interval. Accepted trades remain naturally
  non-overlapping because the source ledger is sequential.
- Invalid/stale/gapped/mismatched inputs remain operational `NO_TRADE` regardless of model score.

## Refiner Input And Label

For each base trade, use only information present at its entry decision:

- all 40 base pair/timeout scores;
- the selected pair's 49 scaled indicator/OHLCV features;
- cross-pair mean and standard deviation for the same 49 features;
- selected pair and timeout one-hot values; and
- selected score, top-two margin, score mean, and score standard deviation.

The binary label is `1` only when that exact completed base trade remains positive after 31 bps
(`gross_bps - 31 > 0`). The extra ten bps is a fixed robustness buffer above the primary 21-bps
fee. This avoids the prior unordered-extrema and label/simulator mismatch. Future exit data never
enter refiner inputs.

## Frozen Refinement Protocol

- Train three out-of-fold two-epoch base policies: train through June / score July, train through
  August / score September, and train through October / score November. Each score month ends at
  its final `23:59` open so its terminal price is not reused as the next block's first entry.
- Fit refiner rounds on July plus September base trades only. November selects the number of
  hard-negative rounds from 1 through 5.
- Refiner: 205 inputs, hidden widths 64 and 32, LayerNorm/GELU/dropout 0.10, AdamW learning rate
  0.0005, batch 512, two epochs per round, seed 20260759.
- Initialize class-balanced BCE weights. Every round restarts from the same deterministic model
  initialization so only the hard-negative weights change. After each round, training-only
  negative examples with
  predicted probability at least 0.50 are hard false positives; double their sample weight up to
  16x. Never mine or reweight from November, December, or January-June.
- Candidate thresholds are `0.50,0.55,...,0.95,0.975,0.99`. A threshold must accept at least 30
  trades on at least 15 UTC days. If no threshold satisfies both support floors, selection fails
  closed instead of sealing a sparse or zero-trade fallback.
- On November, a round/threshold is eligible only when accepted-trade total log return and mean
  net are positive. Among eligible rows maximize the 95% Wilson lower bound of win precision,
  then total log return, then accepted count. If none is profitable, choose the least-loss row and
  label the round search unsupported.
- Refit the chosen number of rounds on July, September, and November OOF trades. Refit the final
  base entry/exit models on April-November for exactly two epochs.
- December ends at `2025-12-31T23:59Z`, strictly before the January 1 score entry. December selects
  only the threshold with the same eligibility/ranking rule.
- Apply the frozen refiner once to `2026-01-01T00:01Z` through `2026-06-30T23:00Z`. This interval
  is already consumed by prior work, so the result is post-hoc diagnostic evidence only.

## Reporting And Terminal Rules

Report each refinement round's hard-negative count, training loss, November precision/recall,
Wilson precision bound, accepted trades/days, mean net, and sequential return. Report the complete
December threshold frontier and locked refiner/config/checkpoint hashes.

Compare unrefined and accepted ledgers at 21/31/41 bps: trade count/day, exposure, idle time, gross
and net mean/median, win precision, profit factor, sequential equity, drawdown, monthly returns,
pair concentration, and false positives removed/true positives retained.

Status can be `POSTHOC_REFINER_DIAGNOSTIC_POSITIVE_NOT_PROMOTABLE` only when December and the
January-June diagnostic are both positive at 21 bps, January-June remains positive at 31 bps,
has at least 30 trades across 15 active days, has at least four positive months, maximum drawdown
at most 25%, and maximum pair exposure at most 35%. Otherwise use
`ITERATIVE_BUY_REFINER_UNPROFITABLE_OR_UNSUPPORTED`. Operational action is always `NO_TRADE`.

## Expected Outputs

- `src/quantbot/ml/overwiner_buy_refiner.py`
- `scripts/refine_overwiner_forced_buys.py`
- `config/overwiner-buy-refiner.research.yaml`
- focused model/runner/replay tests
- `labs/results/overwiner-buy-refiner/posthoc-20260705-v1/**`
- report and experience memory

## Acceptance Checklist

- [ ] Prior Plan 0058 source and artifacts remain unchanged.
- [ ] Base model and refiner use exactly two epochs per declared round.
- [ ] Refiner labels are exact completed base-trade outcomes after the frozen 31-bps robust cost.
- [ ] Hard-negative mining reads training predictions only.
- [ ] November selects rounds; strictly disjoint December selects threshold.
- [ ] January-June cannot alter architecture, rounds, weights, or threshold.
- [ ] Removed trades become cash; accepted trades preserve exact source fills.
- [ ] Precision is reported with count, active-day, and economic-return context.
- [ ] Tests, lint, typing, architecture, and security checks pass.
- [ ] Experience memory records positive or negative results.

## Decision Log

- 2026-07-05: Reintroduce cash/abstention. Plan 0058 proved that mandatory high turnover is
  incompatible with capital preservation when gross edge is below fees.
- 2026-07-05: Refine actual completed policy outcomes rather than fixed-timeout or future-extrema
  proxies, preventing target/simulator mismatch.
- 2026-07-05: Filter the immutable sequential base ledger instead of rescheduling rejected trades.
  This keeps labels and replay distribution aligned and makes removed buy points auditable.
- 2026-07-05: Bound “again and again” to five training-only hard-negative rounds. Unbounded
  iteration on visible backtests is selection overfit, not learning.
- 2026-07-05: Record hard negatives as discovered after a model fit because their weights affect
  only the next fit. A selected round-N model therefore uses discoveries from rounds 1 through
  N-1; post-round-N discoveries are audit evidence only.
- 2026-07-05: Stage selection in a temporary sibling directory and rename it atomically only after
  every checkpoint, frontier, manifest, and seal is durable. A failed run cannot leave a partial
  canonical selection.
- 2026-07-05: A round with no support-qualified threshold is ineligible, but mining continues into
  later rounds. Fail the campaign only when all five rounds lack support. This preserves the fixed
  five-round search without weakening the 30-trade/15-day floor.
