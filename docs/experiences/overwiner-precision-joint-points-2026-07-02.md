# OverWiner Precision, Joint Scenarios, And Set-Valued Points

Status: probabilistic precision improved; selector rejected; operational `NO_TRADE`

Last updated: 2026-07-02

## Compact Summary

The original GRU was undertrained: its December objective was still improving at the three-epoch
cap. Continuing the identical architecture selected epoch eight, and the final three-seed ensemble
significantly improved quantile pinball and both probability Brier scores on January and the
consumed February-June comparison while slightly worsening point-return MAE. The one-seed active
diagnostic lost 673.53 bps; the three-seed diagnostic made 85.08 bps but had only two January
trades, concentrated 82% in BNB, and failed at +10 bps friction. A Ledoit-Wolf Gaussian copula
materially improved joint ten-pair proper scores but its nominal q90 regret bound covered only
86.97%. The new target pipeline also retains one hindsight anchor plus up to five nearby/later
points that remain net-positive after 21 bps. Nothing passed trading gates.

## Model Results

| Evidence | Original 3-epoch / 3-seed | 8-epoch / 1-seed | 8-epoch / 3-seed |
|---|---:|---:|---:|
| December selection loss | 0.194309 | 0.192378 | 0.192378 |
| January mean pinball, bps | 7.844756 | 7.796953 | 7.790388 |
| January `P(net>0)` Brier | 0.134999 | 0.133979 | 0.133907 |
| January `P(net>=30)` Brier | 0.052043 | 0.051644 | 0.051646 |
| February-June mean pinball, bps | 8.185423 | 8.130633 | 8.123132 |
| February-June `P(net>0)` Brier | 0.142290 | 0.141776 | 0.141513 |
| February-June `P(net>=30)` Brier | 0.057440 | 0.057219 | 0.057119 |
| February-June MAE, bps | 26.544340 | 26.601020 | 26.596950 |

For the final three-seed candidate, paired UTC-day bootstrap intervals supported the
February-June pinball improvement `[-0.08302, -0.04461]` bps, positive-Brier improvement
`[-0.001013, -0.000541]`, and 30-bps-Brier improvement `[-0.000510, -0.000154]`. The MAE
deterioration was also supported `[+0.03416, +0.07135]` bps. The result is therefore a better
marginal probabilistic distribution, not a uniformly better point forecast.

The converged model still produced no accepted January policy. The one-seed rejected diagnostic
made 47 consumed February-June trades and summed -673.535 net bps. The final three-seed diagnostic
made 11 trades, won six, summed +85.078 bps, and retained +30.078 bps under +5 bps friction, but
turned negative (-24.922 bps) under +10 bps. January supplied only two selected trades, 81.8% of
test trades were BNB, and no April or May trade contributed. This validation-tuned consumed result
is a development candidate, not a passed policy.

## Joint Ten-Pair Baseline

A per-horizon ten-dimensional Ledoit-Wolf Gaussian copula was fitted to January PIT residuals from
the saved seven-quantile forecasts. Sixty-four deterministic antithetic scenarios retained the
same marginal quantile curves and added cash as a zero-return action. On hourly non-overlapping
consumed February-June diagnostics:

| Joint score | Independent quantiles | Gaussian copula | Change |
|---|---:|---:|---:|
| Energy score, bps | 73.638547 | 71.444147 | -2.98% |
| Variogram score | 5.781929 | 4.047294 | -30.00% |
| Best-action Brier | 0.796293 | 0.674756 | -15.26% |
| Best-action NLL | 2.118261 | 1.706463 | -19.44% |
| Cash-aware regret CRPS, bps | 16.936506 | 14.921520 | -11.90% |
| Selected-return CRPS, bps | 7.519486 | 7.411703 | -1.43% |

Every listed aggregate score improved, and the direction also appeared in the nested January
development slice. However, nominal q90 cash-aware-regret coverage was only 0.869686. The candidate
is more precise jointly but fails its safety-tail requirement and cannot select trades.

Applying the same copula to the final three-seed converged GRU improved that model relative to
independence, but did not beat the original-GRU copula on most joint scores: energy was 71.552356,
variogram 4.119842, best-action Brier 0.677412, and regret CRPS 14.978977 bps. It did improve
best-action NLL to 1.689052, selected-return CRPS to 7.310595 bps, and q90 coverage to 0.891011.
Coverage remained below 0.90. The marginal and joint champions are therefore different, which is
another reason not to collapse validation to one convenient score.

## Anchor Plus Five Near/Later Points

Each complete row/pair opportunity surface now yields a compact set:

- slot zero: the highest baseline-cost net-return anchor;
- up to five distinct `(entry_delay, actual_exit_offset)` alternatives;
- every retained point is strictly above the configured net floor after the included 21 bps;
- every alternative is within 20 bps of the anchor and either within +/-1 entry and +/-3 exit
  minutes or no earlier on both coordinates;
- equal-net ties prefer the later entry and then later exit;
- incomplete surfaces and surfaces with no positive point yield an empty set.

The extraction never selects across pairs and never creates a runtime action. It is set-valued
future supervision. A model should be rewarded for assigning probability mass to any acceptable
point, rather than imitating the exact anchor.

Real public-candle smoke evidence for 2026-01-30 00:00 through 2026-01-31 02:00 UTC:

| Net floor | Complete row/pairs with a non-empty set | Avg additional points when non-empty | Full anchor + five |
|---|---:|---:|---:|
| `>0` bps after 21 bps | 11,271 / 14,920 (75.54%) | 3.64 | 6,072 / 11,271 (53.87%) |
| `>30` bps after 21 bps | 6,716 / 14,920 (45.01%) | 3.34 | 3,074 / 6,716 (45.77%) |

These are future-label availability statistics, not causal predictability or strategy returns. The
smallest retained `>0` point was only 0.0035 bps and would not survive unmodelled spread/slippage;
the configurable 30-bps floor is the more defensible training experiment.

## Evidence

- Frozen development decision:
  `labs/results/overwiner-precision/final-candidate-decision-20260702.json`
- Converged one-seed run: `labs/results/overwiner-precision/longer-gru-full-20260702/summary.json`
- Final converged three-seed run:
  `labs/results/overwiner-precision/longer-gru-ensemble3-full-20260702/summary.json`
- January paired comparison:
  `labs/results/overwiner-precision/longer-gru-selection-20260702/comparison-vs-baseline.json`
- February-June paired comparison:
  `labs/results/overwiner-precision/longer-gru-full-20260702/comparison-vs-baseline.json`
- Original-GRU joint evaluation:
  `labs/results/overwiner-joint/baseline-copula-20260702/summary.json`
- Converged-GRU joint evaluation:
  `labs/results/overwiner-joint/longer-gru-copula-20260702/summary.json`
- Final ensemble joint evaluation:
  `labs/results/overwiner-joint/longer-gru-ensemble3-copula-20260702/summary.json`
- Opportunity-point smoke:
  `labs/results/overwiner-opportunity-points/jan30-smoke/summary.json`
- Stricter 30-bps smoke:
  `labs/results/overwiner-opportunity-points/jan30-smoke/summary-min30.json`
- Precision configuration: `config/overwiner-precision.research.yaml`
- Marginal comparison code: `src/quantbot/ml/overwiner_precision.py`
- Joint scenario code: `src/quantbot/ml/overwiner_joint.py`
- Opportunity target code: `src/quantbot/ml/overwiner_opportunity_surface.py`

## Leakage And Multiplicity

- December, January, and February-June have all influenced model-development decisions.
- The longer-epoch run adaptively extends an architecture already selected on December.
- January fits the copula; February-June is a consumed comparison, not a pristine holdout.
- The joint audit considered multiple dependence/calibration variants before freezing this
  reproducible baseline.
- The point-set smoke uses future prices and cannot become a feature.
- A new prospective paper period is mandatory for a promotion claim.

## Decision

Retain the converged three-seed GRU as the current marginal-distribution research candidate and the
original-GRU plus Gaussian copula as the current joint-distribution research candidate. Reject both
for selection authority: the former has only two January selections and a concentrated,
friction-fragile consumed diagnostic; the latter undercovers q90 regret. Operational behavior
remains `NO_TRADE`.

## Next Action

- Generate set-valued point targets in bounded chunks without copying the dense surface.
- Train with set-valued likelihood, not exact-anchor classification.
- Produce strict walk-forward first-stage OOF forecasts before fitting the copula or regret bound.
- Freeze on a new prospective paper period and require simultaneous tail coverage plus fee/delay
  robustness before reconsidering selection.
