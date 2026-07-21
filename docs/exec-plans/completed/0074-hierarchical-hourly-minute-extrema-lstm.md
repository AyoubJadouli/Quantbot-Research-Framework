# ExecPlan 0074: Hierarchical Hourly/Minute Extrema LSTM And Pair Selector

Status: completed; exact-extrema family rejected

Date: 2026-07-09

## Objective

Test a research-only, mandatory one-cycle-per-UTC-day Spot policy. Ten independent pair pipelines
use a one-week hourly sequence to forecast the next 24-hour low and the maximum strictly at or
after that low, then use a two-hour one-minute sequence to refine the scheduled entry and exit.
A separate tabular meta-model learns which pair has both the best expected full-policy net result
and sufficiently predictable timing. The implementation must not acquire an exchange order path.

## Frozen Causal Interpretation

- Each pair has its own hourly LSTM and its own minute LSTM; no LSTM input contains another pair.
- At 00:00 UTC, the hourly LSTM consumes exactly 168 completed one-hour bars ending at 23:00 UTC.
  It predicts the low-hour class among the next 24 bars and the high-hour class whose training
  target is the highest high at or after the realized low.
- The hourly LSTM is trained from rolling hourly anchors, not only midnight anchors. Every target
  remains the following 24 completed hourly bars.
- The daily policy caps the coarse low anchor at 20:00 UTC and the coarse high anchor at 22:00 UTC
  so a mandatory buy and sell remain schedulable inside the same UTC day. This cap is an explicit
  policy limitation, not a relabeling of late extrema.
- At the selected low-hour anchor, the pair's minute LSTM consumes the previous 120 completed
  one-minute bars and predicts the minimum bucket in the next 120 minutes. The entry is scheduled
  at the midpoint of that ten-minute bucket.
- At the causally available high-hour anchor after entry, the same pair-specific minute LSTM
  consumes the then-available previous 120 completed one-minute bars and predicts the maximum
  bucket in the next 120 minutes. The exit is scheduled at that bucket midpoint, constrained to
  occur after entry and no later than 23:59 UTC.
- All entries and exits use scheduled minute opens. Future candle highs/lows are labels and audit
  fields only; they never choose an execution timestamp.
- The mandatory research branch always selects one pair and executes one buy/sell cycle per day.
  It has no abstention option. This does not alter the repository's fail-closed operational
  `NO_TRADE` default or authorize paper-live/live execution.

## Inputs And Models

- Symbols: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, and `TRXUSDT`.
- Source: official public Binance Spot one-minute archives already cached under
  `data/raw/overwiner-15m-1m`; loading is local-only and must fail on incomplete coverage.
- Per-pair input fields include normalized OHLC, close level, base and quote volume, trade count,
  taker-buy share, returns, true range/ATR, realized volatility, rolling high-low range, volume
  z-scores, RSI, EMA gaps, MACD, Bollinger z-score, close location, candle body/wicks, and causal
  clock cycles.
- Scalers fit only on pre-2026 rows. Targets are physically separate from inputs.
- Both LSTMs use one recurrent layer, hidden size 32, a compact projection/head, and three outputs:
  low timing logits, high timing logits, and a future-range regression. Hourly heads have 24
  timing classes; minute heads have 12 ten-minute classes.
- Train each pair model for two deterministic CPU epochs. This is one frozen architecture, not an
  April-June architecture search.

## Chronology And Selector

- Base-model fit: anchors from 2025-04-01 through 2025-12-31, with every target ending before
  2026-01-01 and all required lookback history present.
- Selector calibration: 2026-01-01 through 2026-03-31. Base predictions and complete two-stage
  candidate outcomes are out of sample to both LSTMs.
- Three-month validation: 2026-04-01 through 2026-06-30. No model, selector, score formula, or
  schedule may be changed after viewing it.
- The selector is fit only after calibration inference has been generated for every base model.
  Its midnight feature schema contains current hourly predictions/confidence plus lagged 7/21-day
  hourly/minute timing errors and full-policy outcomes. Current-day minute predictions occur later
  in the day and are deliberately excluded from selector inputs; including them at midnight would
  leak future state.
- Fit a random-forest net-return regressor and a random-forest positive-and-predictable classifier.
  The frozen score is predicted 31-bps net return minus 0.25 times tree dispersion plus 20 bps
  times centered good-outcome probability. Stable symbol order breaks ties. There is no cash class.
- The good-outcome label requires positive 31-bps scheduled net return, hourly low/high errors no
  greater than four hours, and minute low/high bucket errors no greater than three buckets.

## Accounting And Evidence

- Replay identical scheduled trades at 20, 31, and 51 total round-trip bps using equal one-way
  multiplicative fees. Report summed bps, compounded return, final 100-USDT equity, drawdown,
  wins/losses, trade days, pair concentration, duration, predictive errors, and selector quality.
- Compare the learned selector with highest predicted hourly range, highest hourly confidence,
  always-BTC, equal random/stable rotation, and a clearly labeled future-aware best-pair ceiling.
- April-June has been consumed by prior project work. Even a positive result is post-hoc family
  evidence requiring a newly frozen prospective period; it cannot promote the strategy.
- One-minute candles do not model spread, queue position, impact, latency, or actual fills. The
  stressed cost rows are assumptions, not executable evidence.

## Expected Artifacts

- `src/quantbot/ml/hierarchical_extrema_lstm.py`
- `scripts/run_hierarchical_extrema_lstm.py`
- `config/hierarchical-extrema-lstm.research.yaml`
- `tests/unit/test_hierarchical_extrema_lstm.py`
- `labs/results/hierarchical-extrema-lstm-20260709/**`
- `docs/experiences/hierarchical-extrema-lstm-2026-07-09.md`
- updates to the experience index, consolidated strategy memory, and rejected-approach ledger

## Acceptance

- Prove feature future-invariance, ordered hourly extrema labels, train-only scaling, selector
  schema causality, same-day ordered execution, exact fee accounting, and one cycle per day.
- Write model/checkpoint/config/data/source hashes and calibration/validation predictions.
- Run focused tests, architecture checks, and the complete frozen campaign.
- Record the result even if all economics are negative.

## Milestones

- [x] Implement causal features, labels, pair-specific LSTMs, and deterministic training.
- [x] Implement staged minute timing, midnight selector features, and mandatory daily replay.
- [x] Add focused invariance/accounting tests and run checks.
- [x] Train all models, fit the selector, and replay the frozen three-month validation.
- [x] Audit artifacts, write durable experience memory, and close the plan.

## Post-Run Diagnostic Amendment

The first frozen base-model run completed 91/91 April-June cycles but its timing heads collapsed to
dominant classes: every hourly ordered-high prediction was hour 23, 841/910 hourly low predictions were
hour 0, all 910 minute low predictions were bucket 0, and 892/910 minute high predictions were
bucket 0. A later audit invalidated its first learned-selector artifact because selector features
were alphabetically sorted but labels followed configured pair order. The corrected frozen learned
selector lost 4,132.72 summed bps and compounded -35.46% at 31 bps.

Preserve that result unchanged. One explicitly post-hoc challenger may correct only the observed
training pathology with inverse-square-root class weights computed from training labels, a third
training epoch, removal of calendar sine/cosine selector fields, and a selector leaf floor of 40.
No April-June value selects those settings. Its replay is consumed diagnostic evidence and cannot
replace the original frozen result as promotion evidence even if it improves.

## Outcome

- Frozen selector: 91/91 April-June cycles, 37 wins / 54 losses at 31 bps, -4132.72
  summed bps, -3546.44 compounded bps, and final equity 64.54 USDT from 100.
- Least-negative frozen causal baseline: highest hourly confidence, -1791.12 summed bps and
  -1740.26 compounded bps at 31 bps.
- Balanced post-hoc selector: 36 wins / 55 losses, -2694.57 summed bps, -2507.59 compounded bps,
  final equity 74.92 USDT, and 75.82% TRX concentration.
- Frozen future-aware best-pair ceiling: +15450.31 summed bps at 31 bps. It uses realized daily
  candidate returns and is ineligible.
- Exact timing collapsed to endpoint priors. The balanced correction did not materially fix the
  ordered-high or minute-low heads or restore positive economics.
- Independent reconciliation matched both artifact manifests, 91 unique same-day ordered cycles,
  all 1810 candidate rows, and exact multiplicative 31-bps fees below `2e-13` bps error.
- Twelve focused feature/model/archive tests pass; Ruff, strict mypy, focused Bandit, and architecture checks pass.
  `import-linter` is not installed.

Decision: reject further exact-extrema timing, class-weight, epoch, pair, or selector tuning on the
consumed April-June interval. Operational action remains `NO_TRADE`. Detailed memory:
`docs/experiences/hierarchical-extrema-lstm-2026-07-09.md`.
