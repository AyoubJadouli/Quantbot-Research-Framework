# Four-Hour Extrema Three-Point LSTM

Status: rejected active strategy; operational `NO_TRADE`

Last updated: 2026-07-04

## Compact Summary

A shared ten-pair LSTM used causal 60-minute sequences plus explicit 240-minute extrema state to
predict three next-open buy points after a four-hour low, three post-high sell points, and net-return
quantiles. April selected no policy: every one of 27 rows lost at the 31-bps selection cost. The
best row lost 2.5671%, drew down 6.5230%, and concentrated 64% in one pair. May-June therefore
stayed in cash. Its rejected diagnostic lost 0.6050% at 31 bps on only four trades; the causal baseline
lost 77.7151% on 423 trades. Preserve this as evidence against exact-extrema imitation and threshold
relaxation on consumed data.

## Exact Artifacts And Results

- Full artifacts: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/`
- Superseded cap-accounting run: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v1/`
- Summary: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/summary.json`
- Report: `docs/research/four-hour-extrema-lstm-report-2026-07-04.md`
- Frozen plan: `docs/exec-plans/completed/0056-four-hour-extrema-lstm.md`
- Config: `config/four-hour-extrema-lstm.research.yaml`
- Artifact-manifest SHA-256:
  `b534140de758d089748b46b345e042f1ab84b55a2822eb66a406866ee9330aec`
- Data: 260,940 continuous one-minute rows per pair, 360 official public archive files, ten pairs,
  no missing/duplicate minutes or OHLC violations.
- Labels: 68,624 causal low events; 68,513 complete events; 16,159 complete no-opportunities.
- April best diagnostic `(entry=.80, exit=.80, q10=30)`: 25 trades, -2.5671% at 31 bps,
  6.5230% drawdown, 64% maximum pair share; zero eligible policies.
- May-June rejected diagnostic: four trades, two wins at 31 bps, final 99.39 USDT, -0.6050%,
  2.8083% drawdown, 75% ADA concentration; at 21 bps it still lost 0.2061%.
- May-June causal baseline: 423 trades, final 22.28 USDT at 31 bps, -77.7151%.
- Operational: zero trades, 100.00 USDT, 0%; this is abstention, not alpha.
- Future-aware 3x3 action-space ceiling: 543 selected hindsight trades, final 43,519.36 USDT at
  21 bps. It leaks future extrema and exact outcomes, is excluded from selection, and is neither a
  strategy nor a universal upper bound on stop/giveback/runtime actions.

## Commands

```bash
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --validate-only --workers 10
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --smoke --workers 10 --torch-threads 8
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --workers 10 --torch-threads 8
.venv/bin/python -m pytest -q tests/unit/test_four_hour_extrema.py \
  tests/unit/test_four_hour_extrema_backtest.py \
  tests/unit/test_four_hour_extrema_oracle.py \
  tests/unit/test_four_hour_extrema_campaign.py \
  tests/unit/test_four_hour_extrema_lstm.py \
  tests/unit/test_four_hour_extrema_runner.py
```

## What Was Learned

- Strong conditional set hit rates did not imply executable edge. May/June entry hit@1 was about
  93-94%, but the active policy remained negative.
- Selected-action q10 remained unsupported: mean predicted q10 was +34.40 bps, while realized
  21-bps mean was -4.58 bps/trade and two of four outcomes fell below their predicted q10. Four
  trades are too few for a stable success-rate or calibration estimate.
- The q10 head targets the best future 3x3 exit, not the return of the causal exit policy. A generic
  post-high head, stop, giveback, and timeout generate a different outcome distribution.
- Dense exit supervision conflates overlapping events: the calibration, May, and June folds had
  87,869 / 86,787 / 77,997 duplicate exit writes and 3,585 / 3,372 / 3,220 conflicting cells.
- Higher cadence did not help. The baseline reached 6.93 trades/day, far below 48/day, and lost
  most capital. The rejected LSTM averaged only 0.066/day.
- Exact 10.5-bps-per-fill labels, next-open replay, fee-inclusive marked equity, and independent
  audits remove accounting ambiguity; the negative result is not a fee-bookkeeping bug.

## Verification

Two independent read-only audits matched all 40 artifacts, six source files, the config, and 360
archive hashes. They reconstructed the purge, deterministic group caps, April selection, 1,180
recorded profile trades, 33 scenarios, and 1,442,880 equity rows. Focused tests pass 41/41; Ruff,
strict mypy, architecture checks, focused Bandit, and dependency audit pass. The full suite passes
498 tests; its one unrelated UI failure is a missing local 5-minute candle fixture.

## Decision And Next Step

Keep `NO_TRADE`. Do not tune epochs, LSTM width, the 80-bps gate, point offsets, or thresholds on
April-June. A future experiment must be pre-registered on prospective paper data and replace the
best-future-extrema value target with policy-conditioned net-return distributions or cross-fitted
optimal stopping that includes held-event identity, entry price, current PnL, remaining horizon,
cost stress, and downside tails.
