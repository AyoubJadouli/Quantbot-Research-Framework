# Hierarchical Daily/Two-Hour Extrema LSTM

Status: rejected; research-only `NO_TRADE`

Last updated: 2026-07-09

## Compact Summary

Ten pair-specific hourly LSTMs consumed one week of completed 1h OHLCV and indicators to predict
the next 24h low and the maximum after that low. Ten pair-specific minute LSTMs consumed the prior
120 one-minute bars to refine same-day entry and exit timing. A post-inference random-forest
meta-selector always chose one pair, so the paper policy completed one buy/sell cycle on all 91
April-June days. After correcting a selector row-alignment bug, the frozen selector lost 4,132.72
summed bps at 31 bps and compounded 100 USDT to 64.54. Timing heads mostly collapsed to endpoint
classes. A post-hoc class-balanced challenger improved the selector loss to 2,694.57 bps but still
ended at only 74.92 USDT and concentrated 75.82% of trades in TRX. Reject this exact-extrema family
on the consumed interval; the positive hindsight pair ceiling is not a strategy.

## Key Results

| Run | Period/cost | Summed bps | Compounded return | Final 100 USDT | Cycles | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Frozen learned selector | Apr-Jun, 20 bps | -3134.45 | -2866.09 bps | 71.34 | 91/91 days | 41 / 50 | Always acts; no cash class |
| Frozen learned selector | Apr-Jun, 31 bps | -4132.72 | -3546.44 bps | 64.54 | 91/91 days | 37 / 54 | Primary result; 32.97% maximum pair share |
| Frozen learned selector | Apr-Jun, 51 bps | -5946.36 | -4622.32 bps | 53.78 | 91/91 days | 33 / 58 | Stress result |
| Best frozen causal baseline, highest hourly confidence | Apr-Jun, 20 bps | -790.27 | -869.50 bps | 91.31 | 91/91 days | 44 / 47 | Least negative tested causal policy |
| Best frozen causal baseline, highest hourly confidence | Apr-Jun, 31 bps | -1791.12 | -1740.26 bps | 82.60 | 91/91 days | 38 / 53 | Better than selector, still unsupported |
| Balanced post-hoc selector | Apr-Jun, 31 bps | -2694.57 | -2507.59 bps | 74.92 | 91/91 days | 36 / 55 | Improved but 75.82% TRX; inverse-sqrt weights, 3 epochs, no calendar fields |
| Frozen hindsight best pair | Apr-Jun, 31 bps | +15450.31 | +35480.05 bps | 454.80 | 91/91 days | 76 / 15 | Future-aware ceiling; ineligible |

## Exact Artifacts

- Frozen summary: `labs/results/hierarchical-extrema-lstm-20260709/summary.json`
- Frozen candidate predictions: `labs/results/hierarchical-extrema-lstm-20260709/candidate-predictions.csv`
- Frozen validation trades: `labs/results/hierarchical-extrema-lstm-20260709/validation-trades.csv`
- Frozen policy comparison: `labs/results/hierarchical-extrema-lstm-20260709/policy-comparison.csv`
- Frozen checkpoints: `labs/results/hierarchical-extrema-lstm-20260709/checkpoints/`
- Frozen artifact manifest SHA-256: `d71590a3f03fa7d5f69fa1aa8558c745a9245e361b647f7a18bce39ce6db1317`
- Balanced summary: `labs/results/hierarchical-extrema-lstm-balanced-20260709/summary.json`
- Balanced validation trades: `labs/results/hierarchical-extrema-lstm-balanced-20260709/validation-trades.csv`
- Balanced artifact manifest SHA-256: `2f4d106fdf938856936452f13469fddc60055f25bf7f06dd3858b755f80430ed`
- Incomplete fail-closed diagnostics: `labs/results/hierarchical-extrema-lstm-20260709-failed-zero-volume-v1/`
  and `labs/results/hierarchical-extrema-lstm-20260709-failed-flat-window-v2/`
- Invalidated selector-row alignment artifacts:
  `labs/results/hierarchical-extrema-lstm-20260709-invalid-selector-row-alignment-v3/` and
  `labs/results/hierarchical-extrema-lstm-balanced-20260709-invalid-selector-row-alignment-v1/`
- Runner: `scripts/run_hierarchical_extrema_lstm.py`
- Model/features/selector: `src/quantbot/ml/hierarchical_extrema_lstm.py`
- Frozen config: `config/hierarchical-extrema-lstm.research.yaml`
- Balanced config: `config/hierarchical-extrema-lstm-balanced.research.yaml`
- Tests: `tests/unit/test_hierarchical_extrema_lstm.py`
- ExecPlan: `docs/exec-plans/completed/0074-hierarchical-hourly-minute-extrema-lstm.md`
- June buy-dot graph: `labs/results/hierarchical-extrema-lstm-visuals-20260709/2026-06-buy-inference-dots.png`
- June sell-dot graph: `labs/results/hierarchical-extrema-lstm-visuals-20260709/2026-06-sell-inference-dots.png`
- Scalable graph versions: `labs/results/hierarchical-extrema-lstm-visuals-20260709/2026-06-buy-inference-dots.svg`
  and `labs/results/hierarchical-extrema-lstm-visuals-20260709/2026-06-sell-inference-dots.svg`
- Graph manifest: `labs/results/hierarchical-extrema-lstm-visuals-20260709/manifest.json`
- Graph generator: `scripts/generate_hierarchical_extrema_validation_dots.py`

## June Validation Visuals

The June 2026 plots show all 30 mandatory cycles across the six pairs selected that month: AVAX
16, BTC 4, TRX 4, XRP 3, ETH 2, and BNB 1. Each panel indexes the pair's first June close to 100,
draws 15-minute closes, and places the dot at the exact scheduled one-minute execution open. Buy
dots are green circles; sell dots are red downward triangles. Day-number labels make each daily
cycle traceable between the two figures. The plots visually expose the endpoint collapse: buys are
usually near 00:05 UTC and sells near 22:05 UTC rather than learned local extrema.

## Chronology And Model Contract

- Official public Binance Spot 1m archives, 2025-03-01 through 2026-06-30, 160 local archive
  files across the ten mechanically screened pairs.
- Base LSTMs fit 2025-04-01 through 2025-12-31; all target horizons end before 2026-01-01.
- Selector fit on 900 January-March candidate rows generated out of sample to every LSTM.
- April-June contains 910 pair/day candidates and 91 mandatory selected cycles. It is chronologically
  held out inside this campaign but already consumed by older repository research.
- Hourly input: 168 completed 1h bars; targets: low hour and highest high at or after the low in
  the next 24h. Minute input: 120 completed 1m bars; targets: min/max ten-minute buckets in the
  next 120 minutes.
- Inputs are pair-local OHLCV, volume/trade/taker fields, returns, true range/ATR, volatility,
  rolling range, volume z-scores, RSI, EMA, MACD, Bollinger z-score, candle geometry, close
  location, and causal clock cycles. Scalers use pre-2026 rows only.
- The midnight selector can use current hourly predictions and strictly lagged 7/21-day model
  errors/outcomes. It cannot use current-day minute predictions because those are produced later
  at the predicted low/high anchors.
- All scheduled fills use one-minute opens; both fills receive half the configured round-trip cost.

## Predictive Findings

- Frozen validation hourly low MAE was 11.06 hours with 11.43% exact accuracy. Hourly ordered-high
  MAE was 4.42 hours with 21.21% exact accuracy.
- Minute low MAE was 5.29 ten-minute buckets and minute high MAE was 3.80 buckets. Exact accuracies
  were 22.53% and 36.26%.
- The frozen heads collapsed: hourly low predicted class 0 on 841/910 rows and class 23 on 69;
  ordered high predicted class 23 on 910/910; minute low predicted class 0 on 910/910; minute high
  predicted class 0 on 892/910 and class 11 on 18.
- The class-balanced run only weakly diversified low predictions. Its ordered-high prediction
  remained class 23 on 910/910 and its minute low remained class 0 on 899/910.
- Frozen hourly range regression had 139.82-bps MAE and 0.361 correlation. Useful range ranking did
  not imply executable timing accuracy.
- Across all frozen pair/day candidates, mean gross return was already -18.35 bps before costs;
  mean 31-bps return was -49.27 bps and only 3.74% met the joint positive-and-predictable label.
- Selector calibration was misleadingly strong in sample: net correlation 0.625 and good-label
  AUC 0.980. On April-June they fell to 0.069 and 0.525. Calendar features dominated the frozen
  selector, a clear regime-overfit symptom. Removing them in the balanced challenger did not
  restore edge; its validation correlation/AUC were only 0.117/0.588.

## What Worked

- The implementation is causal by construction: future extrema are physically separate labels,
  hourly maximum labels cannot precede the minimum, and current-day minute outputs do not leak
  into the midnight selector.
- It fulfilled the research constraint of one same-day buy and one sell on 91/91 days without an
  abstention/cash class.
- Pair-specific LSTMs, training-only robust scaling, local-only source loading, model/config/data
  hashes, checkpoints, prediction rows, and exact cost scenarios were all produced.
- Fail-closed checks exposed SHIB zero-volume taker ratios and TRX flat-window Bollinger values.
  Neutral values were added only for those mathematically undefined, fully observed states, with
  regression tests.
- A final order-alignment test exposed and corrected alphabetical selector-feature sorting against
  configured pair order. Both affected learned-selector artifacts were invalidated and regenerated;
  causal baselines and LSTM candidate predictions were unaffected.
- Independent reconciliation matched every artifact hash, all 91 unique UTC days, ordered
  same-day entry/exit times, 1,810 candidate rows, and exact 31-bps fees to below `2e-13` bps.

## What Failed

- Exact daily/hourly and two-hour/minute extrema timing was not predictably learned. The models
  mostly reproduced endpoint class priors.
- The full scheduled candidate universe had negative gross expectancy, so pair selection could
  not manufacture robust edge.
- The learned selector overfit January-March and underperformed the simpler highest-confidence
  baseline in April-June.
- Inverse-square-root class weighting, one extra epoch, calendar-feature removal, and stronger
  selector regularization did not solve the target problem. It improved selector PnL relative to
  the frozen selector but remained below the simpler highest-confidence baseline and concentrated
  69/91 trades in TRX.
- Mean holding time remained about 21.3-21.6 hours because the ordered-high head always selected
  the last hour. The 22:00 cap made execution finite but did not create timing information.
- The very profitable best-pair ceiling uses each day's realized candidate returns to choose the
  pair. It proves cross-sectional opportunity existed, not that it was causally identifiable.

## Verification

```bash
.venv/bin/python -m pytest -q tests/unit/test_hierarchical_extrema_lstm.py \
  tests/unit/test_public_archive.py
.venv/bin/ruff check src/quantbot/ml/hierarchical_extrema_lstm.py \
  scripts/run_hierarchical_extrema_lstm.py tests/unit/test_hierarchical_extrema_lstm.py
.venv/bin/mypy --strict src/quantbot/ml/hierarchical_extrema_lstm.py \
  scripts/run_hierarchical_extrema_lstm.py
.venv/bin/bandit -q src/quantbot/ml/hierarchical_extrema_lstm.py \
  scripts/run_hierarchical_extrema_lstm.py
make architecture-check
```

Result: 12 focused tests pass; Ruff, strict mypy, and focused Bandit pass; architecture check passes.
`import-linter` is not installed, so that optional part of the architecture target was not run.

## Decision

Reject this exact-extrema hierarchical LSTM strategy and stop tuning timing classes, weights,
epochs, pair exclusions, or selector thresholds on April-June. The mandatory research branch is
complete, but the operational action remains `NO_TRADE`. The learned selectors are worse than the
prior least-negative mandatory-daily shared-net regressor (-1951.89 summed bps at 31 bps), while
the -1791.12-bps highest-confidence baseline is still negative and unsupported.

## Next Action

- If the daily-action research objective continues, use policy-conditioned scheduled net-return
  distributions and continuation/giveback risk rather than exact low/high classes.
- Require a new prospective interval or genuinely new executable microstructure data before
  evaluating another selector; do not optimize against the positive hindsight ceiling.
