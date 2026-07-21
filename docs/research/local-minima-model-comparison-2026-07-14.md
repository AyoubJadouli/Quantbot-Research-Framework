# Local-Minima Model Comparison Report

Date: 2026-07-14

Verdict: no tested model/window maximized gain after conservative costs. Operational action remains
`NO_TRADE`.

## Result

The common validation sweep selected a 120-minute centered-minimum window because it was less
negative than 30 and 60 minutes. It did not pass: its histogram-gradient-boosting scout compounded
-50.44% across 235 validation trades at 31 bps.

Fourteen model variants were then trained at the frozen 120-minute window. The focal attention
CNN-LSTM had the least-negative validation policy, but it compounded -16.01% across 69 trades.
With its validation threshold frozen, the July 1-12 holdout compounded -1.79% across nine trades;
five won and four lost, but mean net expectancy was -19.89 bps/trade.

The strongest holdout event detector was regularized logistic regression:

- PR-AUC 0.3601 and ROC AUC 0.9730.
- Precision 73.08%, recall 13.01%, and F1 0.2209 at its validation-frozen threshold.
- Zero-bar median localization error among matched predictions.
- Fifteen one-slot paper trades, mean -27.15 net bps, compounded -4.02% at 31 bps.

HGB had the strongest holdout F1 (0.2396) but compounded -9.34%. No model passed positive
validation return, positive average net return, minimum support, and drawdown gates.

## Interpretation

The models can recognize a subset of bars that become labeled local minima, especially when the
current bar is already near a causal rolling low. That statistical skill is insufficient for this
entry/exit policy. A local-low label rewards temporal annotation, while paper gain depends on the
next executable open, path ordering, asymmetric target/stop outcomes, and 31-bps cost.

The experiment therefore confirms the repository's earlier lesson: exact or centered extrema are
poor optimization targets unless the model is trained on the net distribution of a fixed causal
policy. Higher-capacity recurrent/attention models did not rescue the target mismatch.

## Reproduction

```bash
.venv/bin/python scripts/compare_local_minima_models.py --smoke --local-only \
  --out /private/tmp/local-minima-smoke
.venv/bin/python scripts/compare_local_minima_models.py
.venv/bin/python -m pytest -q tests/unit/test_local_minima_campaign.py
```

Primary artifacts are in `labs/results/local-minima-model-comparison-20260714/`; the complete
contract and limitations are in `config/local-minima-comparison.research.yaml` and
`docs/experiences/local-minima-model-comparison-2026-07-14.md`.

