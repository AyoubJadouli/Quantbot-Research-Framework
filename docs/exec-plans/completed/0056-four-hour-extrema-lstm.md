# ExecPlan 0056: Four-Hour Extrema Three-Point LSTM

Status: completed; canonical v2 independently audited, v1 preserved as superseded evidence

Date: 2026-07-04

## Objective

Test the requested research-only Spot strategy on the canonical ten OverWiner pairs using official
Binance one-minute candles. A causal four-hour range gate identifies sufficiently wide conditions;
a compact shared LSTM ranks up to three next-open entry points after a completed low and detects up
to three next-open exit points after a completed high. The implementation is a paper backtest and
must not acquire a broker-native, authenticated, testnet-order, or mainnet-order path.

## Frozen Interpretation

- At the close of minute `t`, use only the 240 completed candles ending at `t`.
- Define `H4` as their maximum high, `L4` as their minimum low, and `M4` as their median close.
- Define `range4_bps = 10_000 * (H4 - L4) / M4` and require it to be strictly above `80` bps.
- A low event starts when the current low is the latest occurrence of the trailing 240-minute low.
- The three candidate entry executions are the opens at `m+1`, `m+2`, and `m+3`. A new lower low
  cancels any still-pending alternative; only one entry can consume the single capital slot.
- For target generation only, find the latest maximum high from `m+3` through `m+237`. The three
  candidate exits are the opens one, two, and three minutes after that peak, all no later than
  `m+240`.
- Store the complete `3 x 3` entry/exit net-return matrix after charging the frozen 10.5-bps fee
  at both the entry and exit fills (`exit / entry * (1 - 0.00105)^2 - 1`).
  An entry or exit point is acceptable only when it participates in a strictly positive joint
  combination. Empty matrices are `NO_OPPORTUNITY`; future extrema are targets, never features.
- Entry executions `m+1/m+2/m+3` correspond to model decisions at `m/m+1/m+2`; exits
  `p+1/p+2/p+3` correspond to decisions at `p/p+1/p+2`. Re-evaluate the 80-bps gate and require the
  same trailing-low anchor at each pending entry decision. An equal or lower new low becomes the
  latest anchor and cancels the prior alternatives.
- A complete matrix with no positive cell is a valid `NO_OPPORTUNITY` label whose quantile target
  is the maximum of its nine nonpositive returns. An incomplete future tail is unavailable/masked,
  never relabeled as no opportunity.
- The target generator may describe hindsight point sets but may never emit an execution object.

## Data And Splits

- Symbols: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.
- Source: existing official public Binance Spot one-minute archives under
  `data/raw/overwiner-15m-1m`; local-only loading must fail if an archive is missing.
- Reuse the physically separated 44-feature OverWiner store and append four causal per-pair
  features: median-normalized 4h range, close location inside the range, minutes since trailing
  low, and minutes since trailing high.
- `close_location = (close - L4) / (H4 - L4)`, with `0.5` when `H4 == L4`. Extrema ages use the
  latest equal low/high, are divided by `239`, and every 4h statistic requires all 240 rows.
- Sequence length: 60 one-minute rows. The explicit 240-minute engineered features preserve the
  requested four-hour state without a prohibitively large recurrent window.
- Maximum target span and maximum event age: 240 minutes from low anchor `m`, regardless of whether
  execution used entry alternative 1, 2, or 3. A training group is eligible only when
  `timestamp[m+240] < next_split_start`. Every boundary therefore receives a 241-row conservative
  purge and grouped alternatives never cross it.
- Calibration fold: train on January-March 2026 and score April once.
- Test fold 1: retrain on February-April and score May with the April-frozen policy.
- Test fold 2: retrain on March-May and score June with the same frozen policy.
- April selects policy thresholds only. May and June are forward relative to this campaign's fitting
  and threshold selection, but both were exposed by earlier project experiments. They are
  descriptive consumed evidence, not pristine holdouts and not promotion evidence.
- New entry anchors stop four hours before each month end (`April 30 20:00`, `May 31 20:00`, and
  `June 30 20:00` UTC). Exit signals may continue until the boundary, where any remaining paper
  position is liquidated and charged the exit fee. No scoring group uses a next-month outcome.

## Frozen Model

- One shared ten-pair LSTM; no architecture search.
- Apply one shared per-pair projection from 48 features to width 8, flatten the synchronized
  `10 x 8` representation, project to width 64, then use one LSTM layer with hidden size 32 and a
  width-64 head. This factorization preserves all-pair context while bounding repeated 1m compute.
- Outputs per pair: entry logit, exit logit, and monotone `q10/q50/q90` net-return forecasts.
- Train for three epochs with seed `20260704`, AdamW, gradient clipping, and training-only robust
  scaling. Fit the scaler on every uncapped training minute. If supervision exceeds 60,000 rows,
  hash complete `(anchor, pair)` event groups with seed `20260704`, retain groups in ascending hash
  order until the cap, restore chronological row order, and never split a group. The DataLoader uses
  the same seeded generator and deterministic Torch algorithms.
- Binary heads learn the acceptable entry/exit point sets. Quantile loss uses the best available
  joint net return for a candidate entry, including negative/empty opportunities.
- Report set hit rates, Brier/calibration diagnostics, quantile pinball/coverage, and economic
  selection results. Classification accuracy alone is not a success criterion.

## Frozen Paper Policy

- While flat, evaluate only pairs with the causal range gate and a current point zero to two
  minutes after the trailing low. Select at most one pair by the largest predicted q10, using stable
  universe order for ties.
- April may choose one predeclared entry-probability, exit-probability, and q10 threshold tuple.
  A policy is eligible only if it has at least ten April trades, positive return after 31-bps
  stressed cost, maximum drawdown no worse than 5%, and no pair above 50% of trades. If none passes,
  freeze `NO_TRADE`; retain the best active row only as a rejected diagnostic.
- A paper entry executes at the next minute open. The remaining two entry alternatives are
  suppressed after a fill.
- While holding, a predicted post-high exit can execute at the next open only when the current
  completed close still implies positive net return at 31 bps. A completed-close stop at 80 gross
  bps, a 40-bps profitable giveback guard, or event age 240 can also request a next-open paper exit.
  The stop fires when completed-close gross return is at most -80 bps. Giveback tracks the maximum
  completed-close gross return since entry, activates only after that high-water mark is net
  positive at 31 bps, and exits only while current close remains net positive at 31 bps. No
  same-candle high/low fill is assumed.
- One fully funded long Spot position, no leverage, no margin, no shorting, no derivatives, no
  overlapping positions, no cash yield.
- Portfolio accounting charges 10.5 bps on entry and 10.5 bps on exit. Replay the identical trades
  at 31 and 51 bps total cost, using 15.5 and 25.5 bps per side respectively. Spread, queue,
  slippage, impact, and latency remain unmodelled and must be stated explicitly.

## Outputs And Acceptance

Expected implementation:

- `src/quantbot/ml/four_hour_extrema_lstm.py`
- `src/quantbot/research/four_hour_extrema.py`
- `scripts/run_four_hour_extrema_lstm.py`
- `config/four-hour-extrema-lstm.research.yaml`
- focused unit tests
- `labs/results/four-hour-extrema-lstm/**`
- report, plots, and `docs/experiences/` memory
- a separately labeled future-aware `ExtremaTargets` 3x3 action-space ceiling for the requested
  “perfect possibility” plot; it is excluded from training and policy selection and is not a
  universal upper bound on stop/giveback/timeout/runtime-policy actions

Acceptance requires:

- local archive provenance and exact continuous one-minute coverage;
- future-invariant gate/features and deterministic latest-low/latest-peak ties;
- exact three-by-three point matrices, next-open timing, 241-row purge, and fee reconciliation;
- no target/future extrema in model inputs;
- deterministic seed, frozen April threshold selection, and campaign-forward May/June replay;
- net/gross return, drawdown, trades/day, win/loss/timeout counts, pair concentration, exposure,
  cost stress, no-trade and simple post-low baselines;
- focused tests, Ruff, strict mypy for new modules, architecture check, and relevant repository tests;
- an experience document even if the model makes no trades or loses.

No result changes operational `NO_TRADE`. A positive consumed backtest would be only a candidate for
a newly registered prospective paper period after scholar review, not authority to trade live.

## Milestones

- [x] Implement and test causal extrema geometry and joint point targets.
- [x] Implement the compact LSTM, training-only scaling, and chronological folds.
- [x] Implement the one-slot paper policy and cost-stress accounting.
- [x] Run smoke and frozen calibration/test experiments.
- [x] Independently audit results, write plots/report/experience, and close the plan.
- [x] Correct the unique-model-row group cap, run v2, re-audit, and update final evidence.

## Outcome

The first completed artifact (`rolling-3m-20260704-v1`) is preserved but superseded for model-result
interpretation. An independent post-run audit found that the 60,000-row cap counted repeated
per-event decision incidences even though the documented contract caps unique synchronized model
decision rows. V1 therefore trained on roughly 21,000 unique rows per fold and discarded eligible
groups despite each full fold containing only roughly 33,000 unique rows. This is an implementation
correction, not a performance-driven hyperparameter change. V2 uses all eligible groups because the
unique-row count is below 60,000; all other labels, folds, model settings, thresholds, and policy
rules remain frozen.

### Canonical v2 outcome

- All 27 April policies remained negative at the 31-bps selection cost. The deterministic best
  active row used `(entry=.80, exit=.80, q10=30 bps)`, made 25 trades, compounded -256.710055 bps,
  drew down 652.298670 bps, and concentrated 64% of trades in one pair. It failed profitability,
  drawdown, and concentration gates, so zero policies were eligible.
- May-June operationally remained cash: zero trades, 100.00 USDT, and 0% return. Replaying the
  rejected thresholds for diagnosis produced four trades and compounded -20.612119 bps at 21 bps,
  -60.501695 bps at 31 bps, and -139.862510 bps at 51 bps. At 31 bps it had two wins,
  280.831367-bps drawdown, and 75% concentration in ADA.
- The causal post-low baseline made 423 trades and compounded -7,771.512622 bps at 31 bps. The
  diagnostic averaged one trade every 15.25 days and the baseline one every 3.46 hours; neither
  approached one profitable trade per 30 minutes.
- The separately isolated target-leaking 3x3 action-space ceiling selected 543 May-June intervals
  and ended at 43,519.36 USDT from 100 at 21 bps. It is impossible-information interpretation, not
  a causal strategy, deployable result, or promotion evidence.
- V2 selected all eligible groups because the folds contain only 32,887, 32,704, and 32,577 unique
  decision rows, below the 60,000-row cap. The artifact set is in
  `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/`; its artifact-manifest SHA-256 is
  `b534140de758d089748b46b345e042f1ab84b55a2822eb66a406866ee9330aec`.
- Independent audits matched all 40 artifact hashes, six source hashes, the config and archive
  hashes, all 33 scenarios, 1,180 trade records, and 1,442,880 equity rows. They found no overlap,
  boundary, embargo, next-open, fee, or reconciliation violation. Focused tests pass 41/41; Ruff,
  strict mypy, architecture checks, focused Bandit, and dependency audit pass. The repository suite
  passes 498 tests; one unrelated UI smoke test lacks its local 5-minute fixture.
- Report: `docs/research/four-hour-extrema-lstm-report-2026-07-04.md`. Experience memory:
  `docs/experiences/four-hour-extrema-lstm-2026-07-04.md`.

### Superseded v1 outcome

- All 27 April policies were negative at the 31-bps selection cost. The deterministic best active
  row made 60 trades, compounded -1,140.45 bps, drew down 1,366.67 bps, and concentrated 61.67% in
  one pair. Zero policies were eligible, so May-June operationally remained cash.
- The unchanged rejected diagnostic made 50 May-June trades and compounded -952.54 bps at 21 bps,
  -1,394.35 bps at 31 bps, and -2,214.88 bps at 51 bps. At 31 bps it had 22 wins, 1,463.52-bps
  drawdown, and 84% ADA concentration.
- The causal post-low baseline made 423 trades and compounded -7,771.51 bps at 31 bps. Neither
  causal profile approached one profitable trade per 30 minutes.
- The separately isolated target-leaking 3x3 action-space ceiling selected 543 May-June intervals
  and ended at 43,519.36 USDT from 100 at 21 bps. It is impossible-information interpretation, not
  a strategy or promotion evidence.
- Full evidence is in `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v1/`; the artifact
  manifest SHA-256 is `300be42898257a58675d8a255cf054adcd4892125047dc9e90553848ed236e42`.
- Two independent audits matched all artifacts, source/config/archive hashes, fold purges, policy
  order, 1,261 recorded profile trades, 33 scenarios, and 1,442,880 equity rows. Focused tests pass
  40/40; Ruff, strict mypy, architecture checks, focused Bandit, and dependency audit pass. The
  repository suite passes 498 tests; one unrelated UI smoke test lacks its local 5-minute fixture.
- Report: `docs/research/four-hour-extrema-lstm-report-2026-07-04.md`. Experience memory:
  `docs/experiences/four-hour-extrema-lstm-2026-07-04.md`.

## Decision Log

- 2026-07-04: Interpret “median” as the median close denominator, not a validation-selected median
  range threshold.
- 2026-07-04: Treat the three buys and three sells as alternative acceptable points, not six forced
  trades or a multi-tranche position.
- 2026-07-04: Use post-peak points as set-valued supervision while runtime exit decisions remain
  causal and next-open. Exact future peak time is never an input.
- 2026-07-04: Reserve May-June from this campaign's policy selection; April alone selects the
  frozen tuple. Prior project exposure still makes May-June consumed descriptive evidence.
- 2026-07-04: Factor the input projection per pair before flattening. It is algebraically less
  expressive than a dense `480 -> 64` layer but materially reduces overlapping-window CPU cost and
  retains shared weights plus synchronized cross-pair context.
- 2026-07-04: Anchor the hard timeout and split purge to low event `m`, add a four-hour monthly entry
  embargo, and require terminal-flat accounting. This keeps all 3x3 labels and executed trades
  inside one scored month despite delayed entry alternatives.
- 2026-07-04: When overlapping event groups map to the same row/pair, reduce entry and exit
  acceptability with logical OR and reduce entry net supervision with the maximum available net.
  The exit head is intentionally a generic post-high detector without event identity; record
  overlap counts and rely on the position-specific positive-net guard during paper replay.
- 2026-07-04: Apply the 21-bps label cost as exact 10.5-bps-per-fill compounding, matching the
  portfolio replay instead of approximating it by subtracting 21 bps from gross return.
- 2026-07-04: Add an explicitly target-leaking weighted-interval ceiling over positive 3x3 cells
  for visual interpretation only. It remains `NO_TRADE`, cannot enter April selection, and must
  never be described as a causal model result or a universal frozen-policy upper bound.
- 2026-07-04: Freeze quantile-target clipping at +/-500 bps. This bounds rare one-minute-candle
  outliers during the three-epoch CPU fit while preserving their unclipped values in target and
  backtest artifacts; classification labels and paper returns are never clipped.
- 2026-07-04: Supersede v1 after the final independent audit found that the group cap counted raw
  event incidences instead of unique synchronized decision rows. Correct both shared and runner
  selectors, add overlapping-event regressions, version the campaign as v2, and rerun without
  changing any economic/model hyperparameter.
