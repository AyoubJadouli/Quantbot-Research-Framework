# Local-Minima Model And Window Comparison

Status: completed; every active profile rejected; operational `NO_TRADE`

Last updated: 2026-07-14

## Compact Summary

Fourteen reproducible tabular and sequence variants were compared on BTCUSDT, ETHUSDT, and
SOLUSDT 5-minute public candles under one causal centered-minimum label, next-open entry, and
60/50-bps target/stop policy. A validation-only tree scout chose the least-bad 120-minute window,
but all 30/60/120-minute profiles lost heavily after 31 bps. The least-loss validation model was
the focal attention CNN-LSTM; it still lost 1,601.36 bps on validation and 178.91 bps on the short
July holdout. Logistic regression was the strongest holdout event detector, but its 15 paper trades
lost 401.58 bps. No model or window permits promotion; retain `NO_TRADE`.

## Key Results

| Profile | Period | Event result | Paper result at 31 bps | Trades | Decision |
|---|---|---|---:|---:|---|
| 30-minute HGB window scout | Apr-Jun validation | Window screen | -5499.99 bps | 263 | Reject |
| 60-minute HGB window scout | Apr-Jun validation | Window screen | -5301.27 bps | 230 | Reject |
| 120-minute HGB window scout | Apr-Jun validation | Least-bad window | -5044.30 bps | 235 | Select window only; gate failed |
| Attention CNN-LSTM | Apr-Jun validation | AP 0.0341; F1 0.0408 | -1601.36 bps | 69 | Least-loss model; gate failed |
| Attention CNN-LSTM | Jul 1-12 holdout | AP 0.0425; precision 0.0984 | -178.91 bps | 9 | Frozen selected diagnostic failed |
| Logistic regression | Jul 1-12 holdout | AP 0.3601; precision 0.7308; recall 0.1301 | -401.58 bps | 15 | Best detector, not profitable |
| HGB | Jul 1-12 holdout | AP 0.3343; F1 0.2396 | -933.82 bps | 27 | Best F1, not profitable |

The selected attention model also lost 89.98 bps at 21-bps cost and 354.63 bps at 51-bps cost.
It won 5 of 9 holdout trades, showing why win count alone is not an expectancy metric.

## Evidence

- Summary: `labs/results/local-minima-model-comparison-20260714/summary.json`
- Validation ranking: `labs/results/local-minima-model-comparison-20260714/model-comparison-validation.csv`
- Holdout diagnostics: `labs/results/local-minima-model-comparison-20260714/model-comparison-holdout.csv`
- Window scout: `labs/results/local-minima-model-comparison-20260714/window-scout.csv`
- Selected cost-stress trades:
  `labs/results/local-minima-model-comparison-20260714/selected-holdout-trades-31bps.csv`
- Checkpoints and fitted estimators: `labs/results/local-minima-model-comparison-20260714/models/`
- Source manifest:
  `labs/results/local-minima-model-comparison-20260714/source-manifest.json`
- Runner: `scripts/compare_local_minima_models.py`
- Model/labels/policy: `src/quantbot/ml/local_minima_campaign.py`
- Config: `config/local-minima-comparison.research.yaml`
- Tests: `tests/unit/test_local_minima_campaign.py`
- ExecPlan: `docs/exec-plans/completed/0076-local-minima-model-window-comparison.md`
- Research report: `docs/research/local-minima-model-comparison-2026-07-14.md`

## Parameters And Assumptions

- Official public Binance Spot 5-minute BTCUSDT, ETHUSDT, and SOLUSDT candles from 2025-03-01
  through 2026-07-12; 143,712 complete bars per pair and 84 source archives.
- Training: 2025-03-03 through 2026-03-31; validation: 2026-04-01 through 2026-06-30;
  short holdout: 2026-07-01 through 2026-07-12.
- Balanced training had 23,525 rows: 4,705 positives and four sampled negatives per positive.
  Validation had 78,552 rows and holdout had 10,293 rows.
- Label: the completed bar is a centered local low over 30, 60, or 120 minutes and the future
  high rebounds at least 40 bps. Future values exist only in labels.
- Inputs: 48 completed 5-minute bars of causal OHLCV, activity, indicator, PLR, and clock fields.
- Policy: next-open entry, +60-bps target, -50-bps stop, timeout at the window boundary, stop-first
  same-candle collision, one fully funded capital slot, 31-bps primary round-trip cost.
- Thresholds require at least 30 validation trades and are selected only on validation paper
  return; every profile failed the positive-return/positive-mean gate.
- The July interval is short; July 1-7 was already exposed by unrelated repository research, so
  this is a model-specific holdout rather than pristine project-wide prospective evidence.
- The comparison includes logistic, weighted linear SVM, random forest, histogram gradient
  boosting, Gaussian Bayes, MLP, CNN, GRU, LSTM, Transformer, CNN-GRU, focal attention CNN-LSTM,
  PLR attention CNN-LSTM, and GRU-hidden-feature boosting.
- HGB is an installed CPU-safe tree control, not exact XGBoost. GRU-feature boosting tests the
  deep-feature/tree-head concept, not a full WGAN-GP reproduction. Unspecified DBN, MPCNet, and
  wavelet-leader paper systems were not misrepresented as exact implementations.
- Config hash: `6324a3cf75f54b476092afaf4f54ca4ba8fbb339b7680b04bcf2f584fc4bf214`.
- Source-manifest hash: `07f4be2c3bbb715301c597e76d613a9ba1d97ac201f76d1654bc218aa08beede`.

## What Worked

- Split boundaries purge samples whose label/execution horizon crosses the boundary.
- A smoke run exposed and corrected an all-positive capped-sampling defect before the full run.
- Strong tabular discrimination generalized: logistic holdout ROC AUC was 0.9730 and PR-AUC was
  0.3601, while HGB reached 0.9740/0.3343.
- Matched logistic and HGB predictions had zero-bar median localization error at their frozen
  thresholds. This confirms that causal rolling-low context can identify some completed bottoms.
- The holdout was not used to choose the window, model, or threshold.

## What Failed

- Event detection did not imply a tradeable entry. Even the 73.1%-precision logistic threshold
  averaged -27.15 net bps/trade on holdout.
- All validation models were negative. The least-loss attention model averaged -25.13 net
  bps/trade; the best tabular detectors lost roughly 25-35 bps/trade.
- The attention/focal and PLR variants reduced trade count but had very low event AP. The selected
  attention model's holdout median matched localization error was 15 minutes.
- The fixed 60/50-bps policy has only +29 bps net upside after cost versus -81 bps net stop loss;
  the observed hit mix did not support that asymmetry.
- More architectural capacity did not repair the mismatch between centered-bottom labels and
  policy-conditioned net outcomes.

## Decision

Reject every active profile and keep operational `NO_TRADE`. The phrase “best model” has two
different answers here: logistic regression is the best holdout event detector, while attention
CNN-LSTM is the validation-selected least-loss economic diagnostic. Neither maximizes gain after
costs, so neither is a trading candidate.

## Verification

- Independent artifact audit loaded all 14 estimators/checkpoints, reconciled the config/source
  hashes, and matched the selected validation and holdout rows to `summary.json`.
- 13 focused campaign/public-archive tests pass; focused Ruff, strict mypy, Bandit, and secret scan
  pass; architecture and import-boundary checks pass.
- The full suite reached 668 passing tests and one unrelated existing UI failure because
  `data/klines/public_2y_top_halal_5m` is absent locally.
- The repository-wide Bandit target also reports pre-existing findings in Aegis, UI, and other
  research files; focused Bandit on this campaign reports no finding.

## Next Action

- Do not tune these thresholds, windows, target/stop levels, or architectures on April-July.
- If research continues, replace the centered-minimum objective with a pre-registered
  policy-conditioned net-return/downside target and evaluate on a new prospective interval.
- Prefer genuinely new executable microstructure evidence before another intraday capacity sweep.
