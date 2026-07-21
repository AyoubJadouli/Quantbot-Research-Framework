# Local-Maxima Model And Window Comparison

Status: completed; every active profile rejected; operational `NO_TRADE`

Last updated: 2026-07-14

## Compact Summary

Fourteen tabular and sequence variants were compared on BTCUSDT, ETHUSDT, and SOLUSDT 5-minute
public candles under a causal centered-maximum label and a Spot-only sell-to-cash/re-entry
diagnostic. A validation-only tree scout chose the least-bad 120-minute window, but all
30/60/120-minute profiles lost heavily after 31 bps. The validation-selected focal attention
CNN-LSTM lost 2,387.74 bps on validation and 280.24 bps on the July holdout. Histogram gradient
boosting was the strongest holdout maximum detector, but its 45 cash cycles lost 1,650.41 bps.
No model or window maximized gain after cost; retain `NO_TRADE`.

## Key Results

| Profile | Period | Event result | Cash-cycle advantage at 31 bps | Cycles | Decision |
|---|---|---|---:|---:|---|
| 30-minute HGB window scout | Apr-Jun validation | Window screen | -5182.10 bps | 263 | Reject |
| 60-minute HGB window scout | Apr-Jun validation | Window screen | -5299.32 bps | 256 | Reject |
| 120-minute HGB window scout | Apr-Jun validation | Least-bad window | -4917.81 bps | 250 | Select window only; gate failed |
| Attention CNN-LSTM | Apr-Jun validation | AP 0.0422; F1 0.0426 | -2387.74 bps | 89 | Least-loss model; gate failed |
| Attention CNN-LSTM | Jul 1-12 holdout | AP 0.0527; precision 0.1324 | -280.24 bps | 15 | Frozen diagnostic failed |
| HGB | Jul 1-12 holdout | AP 0.2881; F1 0.2324 | -1650.41 bps | 45 | Best detector, not economic |

The selected attention model won 8 of 15 holdout cycles, yet averaged -18.79 net bps per cycle.
It also lost 133.13 bps at a lower 21-bps cost and 568.32 bps at 51 bps. Its gross advantage was
only 12.21 bps per holdout cycle, below either tested realistic cost assumption.

## Evidence

- Summary: `labs/results/local-maxima-model-comparison-20260714/summary.json`
- Validation ranking:
  `labs/results/local-maxima-model-comparison-20260714/model-comparison-validation.csv`
- Holdout diagnostics:
  `labs/results/local-maxima-model-comparison-20260714/model-comparison-holdout.csv`
- Window scout: `labs/results/local-maxima-model-comparison-20260714/window-scout.csv`
- Selected cost-stress cycles:
  `labs/results/local-maxima-model-comparison-20260714/selected-holdout-trades-31bps.csv`
- Checkpoints and estimators: `labs/results/local-maxima-model-comparison-20260714/models/`
- Source manifest: `labs/results/local-maxima-model-comparison-20260714/source-manifest.json`
- Runner: `scripts/compare_local_maxima_models.py`
- Shared model/label/policy implementation: `src/quantbot/ml/local_minima_campaign.py`
- Config: `config/local-maxima-comparison.research.yaml`
- Tests: `tests/unit/test_local_maxima_campaign.py`
- ExecPlan: `docs/exec-plans/completed/0077-local-maxima-model-window-comparison.md`
- Research report: `docs/research/local-maxima-model-comparison-2026-07-14.md`

## Parameters And Assumptions

- Official public Binance Spot 5-minute BTCUSDT, ETHUSDT, and SOLUSDT candles from 2025-03-01
  through 2026-07-12; 143,712 complete bars per pair and 84 source archives.
- Training: 2025-03-03 through 2026-03-31; validation: 2026-04-01 through 2026-06-30;
  short holdout: 2026-07-01 through 2026-07-12.
- Balanced training had 23,295 rows: 4,659 positives and four sampled negatives per positive.
  Validation had 78,551 rows and holdout had 10,293 rows.
- Label: the completed bar is a centered local high over 30, 60, or 120 minutes and the future
  low pulls back at least 40 bps. Future values exist only in labels.
- Inputs: 48 completed 5-minute bars of causal OHLCV, activity, indicator, PLR, and clock fields.
- Diagnostic: assume an existing Spot holding; sell at the next open, remain in cash, re-enter at
  60 bps lower, re-enter adversely at 50 bps higher, or re-enter on timeout. Same-candle collisions
  are adverse-stop-first and a completed sell/re-entry cycle costs 31 bps.
- Advantage versus continuous holding is `sell_price / reentry_price - 1`, net of cost. This is
  not short P&L and the campaign contains no margin, borrowing, broker, or order path.
- Thresholds require at least 30 validation cycles and are selected only on validation paper
  advantage; every profile failed the positive-return/positive-mean gate.
- The July interval is short and already exposed by unrelated repository research; it is a
  model-specific holdout rather than pristine project-wide prospective evidence.
- HGB is the installed CPU-safe tree control, not exact XGBoost. GRU-feature boosting tests the
  deep-feature/tree-head concept, not a full WGAN-GP reproduction.
- Config hash: `a03fc25c31b8065416c3253360fd280a2669a6e57c7f696075b458658e2b6e14`.
- Source-manifest hash: `07f4be2c3bbb715301c597e76d613a9ba1d97ac201f76d1654bc218aa08beede`.

## What Worked

- The shared campaign retained causal features, split-boundary purging, next-open timing, and
  validation-only model/window/threshold selection while adding a direction-specific maximum
  target and PLR candidate.
- HGB discriminated maxima on holdout with ROC AUC 0.9687 and PR-AUC 0.2881; its matched
  predictions had a 10-minute median localization error.
- The frozen attention model had 20-minute median localization error and 8 winning cash cycles
  out of 15, demonstrating some weak timing information.
- Independent audit reconciled hashes and loaded all 14 saved model artifacts.

## What Failed

- Statistical maximum detection did not produce economic exit timing. HGB's 36.84% precision and
  best PR-AUC still averaged -39.89 net bps per holdout cycle.
- Every validation model was negative. Even the least-loss attention profile averaged -30.47 net
  bps per validation cycle and had very weak event discrimination.
- The selected profile was unprofitable even at 21-bps cost; fees are not the only failure.
- Capacity did not repair the mismatch between centered-maximum annotation and the value of
  temporarily leaving an already-held Spot asset.

## Decision

Reject every active profile and retain operational `NO_TRADE`. The best event detector was HGB;
the validation-selected least-loss economic profile was attention CNN-LSTM. Neither permits a
profitable sell/re-entry policy, and holdout diagnostics for non-selected models cannot be used to
reselect after the fact.

## Verification

- Independent artifact audit loaded all 14 estimators/checkpoints, reconciled the config/source
  hashes, and confirmed `NO_TRADE`, `trade_authorized=false`, and `deployment_ready=false`.
- 15 focused maxima/minima tests pass; focused Ruff, strict mypy, Bandit, secret scan,
  architecture, and import-boundary checks pass.
- The full suite has 672 passing tests and one unrelated existing UI failure because the optional
  `data/klines/public_2y_top_halal_5m` fixture is absent locally.

## Next Action

- Do not tune these windows, thresholds, or target/stop levels on April-July data.
- If exit research continues, use the already documented continuation/near-peak objective or a
  pre-registered policy-conditioned cash-cycle advantage target on a genuinely new period.
- Require an explicit portfolio holding state before any future paper exit observer; a maximum
  signal alone is not authorization to sell an asset the portfolio does not own.
