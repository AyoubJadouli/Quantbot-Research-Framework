# Local-Maxima Model Comparison Report

Date: 2026-07-14

Verdict: no tested model/window maximized Spot sell-to-cash/re-entry gain after conservative
costs. Operational action remains `NO_TRADE`.

## Result

The validation sweep selected a 120-minute centered-maximum window because it was less negative
than 30 and 60 minutes. It did not pass: its histogram-gradient-boosting scout compounded -49.18%
across 250 validation cash cycles at 31 bps.

Fourteen model variants were then trained at the frozen 120-minute window. The focal attention
CNN-LSTM had the least-negative validation policy but compounded -23.88% across 89 cycles. With
its validation threshold frozen, the July 1-12 holdout compounded -2.80% across 15 cycles; eight
won and seven lost, while mean net expectancy was -18.79 bps per cycle. It remained negative at
the lower 21-bps cost stress.

The strongest holdout event detector was histogram gradient boosting:

- PR-AUC 0.2881 and ROC AUC 0.9687.
- Precision 36.84%, recall 16.97%, and F1 0.2324 at its validation-frozen threshold.
- Ten-minute median localization error among matched predictions.
- Forty-five one-slot diagnostics, mean -39.89 net bps, compounded -16.50% at 31 bps.

No model passed positive validation return, positive average net advantage, minimum support, and
drawdown gates.

## Interpretation

The models can identify some completed bars that later become centered local maxima. That is not
the same as deciding when an existing Spot holding should be sold and repurchased. Cash-cycle
value depends on the next executable open, pullback path, adverse price continuation, timeout,
and two-sided transaction cost. The selected model's gross holdout advantage averaged just 12.21
bps, which was below both the 21-bps and 31-bps cost assumptions.

This experiment therefore reinforces the earlier near-peak design recommendation: an exit model
should learn continuation value or policy-conditioned net advantage, not exact peak annotation.
The diagnostic is explicitly not a short strategy and contains no broker or order path.

## Reproduction

```bash
.venv/bin/python scripts/compare_local_maxima_models.py --smoke --local-only \
  --out /private/tmp/local-maxima-smoke
.venv/bin/python scripts/compare_local_maxima_models.py --local-only
.venv/bin/python -m pytest -q tests/unit/test_local_minima_campaign.py \
  tests/unit/test_local_maxima_campaign.py
```

Primary artifacts are in `labs/results/local-maxima-model-comparison-20260714/`; the complete
contract and limitations are in `config/local-maxima-comparison.research.yaml` and
`docs/experiences/local-maxima-model-comparison-2026-07-14.md`.
