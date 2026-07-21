# OverWiner Hybrid Recurrent Screen

Status: parallel hybrid rejected; retained GRU research candidate; operational `NO_TRADE`

Last updated: 2026-07-02

## Compact Summary

A bounded causal comparison tested the epoch-eight GRU control, a parallel gated GRU/LSTM, a
GRU-to-LSTM residual stack, and an LSTM-to-GRU residual stack on the unchanged ten-pair,
44-feature, fixed-horizon distributional task. The parallel recipe barely improved the December
selection loss, `0.19237819 -> 0.19231328`, but a same-seed January replay made pinball and both
probability Brier scores worse. The Brier deteriorations were supported by paired UTC-day
intervals. The hybrid improved point MAE and quantile coverage, but failed the predeclared primary
proper-score gate. It was not expanded to three seeds and February-June was not inspected to
repair it.

## Architecture And Contract

All variants consume causal `[time, 10 pairs, 44 features]` panels and retain the existing outputs:
mean net bps, seven ordered net-return quantiles, `P(net>0)`, and coherent `P(net>=30)` for 5, 15,
30, and 60 minute exits. Added variants are:

- parallel GRU/LSTM branches with a learned per-timestamp sigmoid fusion gate;
- GRU followed by LSTM with residual layer normalization;
- LSTM followed by GRU with residual layer normalization.

Hybrid recurrent states are nested and serializable. All five supported encoders passed output,
monotone-quantile, future-causality, one-pass-versus-chunked-state, gradient, and checkpoint replay
tests. Production parameter counts are 24,928 for GRU, 29,632 for LSTM, 48,400 for the parallel
hybrid, and 43,840 for either sequential hybrid. Legacy GRU/LSTM checkpoint keys were preserved.

The separate timing bridge defines a deterministic action vocabulary with `NO_OPPORTUNITY` plus
distinct `(entry_delay, actual_exit_offset)` cells. Its set likelihood rewards total probability
assigned to any retained anchor-plus-five point and does not privilege the hindsight anchor. This
bridge was tested but was not trained in the fixed-horizon architecture screen.

## December Architecture Screen

All candidates used April-November training, December selection, 60-minute purges, one fixed
selection seed, eight epochs maximum, and the same distributional loss. GRU used the predeclared
learning rate `0.0010`; hybrids used `0.0007`, so this compares architecture-plus-optimizer recipes,
not architecture alone.

| Recipe | Selected epoch | December total loss | Versus GRU |
|---|---:|---:|---:|
| GRU control | 8 | 0.19237819 | -- |
| Parallel gated GRU/LSTM | 8 | 0.19231328 | -0.00006491 |
| GRU -> LSTM residual | 8 | 0.19261797 | +0.00023978 |
| LSTM -> GRU residual | 7 | 0.19262123 | +0.00024304 |

The parallel improvement was only 0.034% relative, barely above the declared `0.00005` minimum
delta. The LSTM-to-GRU raw epoch-eight loss was 0.192597, but its improvement from epoch seven was
smaller than that same stopping delta and did not alter the decision.

## Same-Seed January Gate

The parallel winner and GRU control were both refit on April-December for eight epochs with seed
`20260720`. Checkpoints were causally replayed from dataset row zero over the identical January
timestamps. There were 44,580 minutes, 1,783,200 valid pair/horizon outcomes, and 20,000 paired
UTC-day bootstrap samples.

| Metric | GRU | Parallel hybrid | Hybrid - GRU | 95% paired-day interval |
|---|---:|---:|---:|---:|
| Mean pinball, bps | 7.79528658 | 7.80962112 | +0.01433454 | [-0.00487993, +0.03493210] |
| `P(net>0)` Brier | 0.13386102 | 0.13432199 | +0.00046097 | [+0.00014181, +0.00078281] |
| `P(net>=30)` Brier | 0.05148729 | 0.05167958 | +0.00019230 | [+0.00002077, +0.00037853] |
| MAE, bps | 25.31231479 | 25.26568232 | -0.04663246 | [-0.07735248, -0.01582087] |

Hybrid quantile-coverage mean absolute error improved from 0.00310926 to 0.00165850, and RMSE
improved from 44.52643 to 44.48795 bps. Those secondary gains do not override worse calibration
and pinball under the declared distributional objective. Against the previous three-seed
epoch-eight GRU champion, the one-seed hybrid was also worse on all three primary January scores.

The hybrid's validation-tuned diagnostic happened to select two winning trades for +441.64 summed
bps. This is not strategy evidence: two trades fail the minimum count, selected-trade Brier scores
were poor, and no operational rule passed all gates. The operational action remained `NO_TRADE`.

## Artifacts

- Campaign configuration: `config/overwiner-hybrid.research.yaml`
- Four-candidate screen: `labs/results/overwiner-hybrid/selection-20260702/summary.json`
- Candidate ledger: `labs/results/overwiner-hybrid/selection-20260702/trials.csv`
- Matched GRU refit: `labs/results/overwiner-hybrid/matched-gru-seed20260720/summary.json`
- Direct paired comparison:
  `labs/results/overwiner-hybrid/selection-20260702/comparison-validation-vs-matched-gru-seed20260720.json`
- Hybrid checkpoint replay: `labs/results/overwiner-hybrid/selection-20260702/predictions-validation.npz`
- GRU checkpoint replay:
  `labs/results/overwiner-hybrid/matched-gru-seed20260720/predictions-validation.npz`
- Hybrid code: `src/quantbot/ml/overwiner_model.py`
- Research checkpoint exporter: `src/quantbot/ml/overwiner_checkpoint_export.py`
- Set-valued target bridge: `src/quantbot/ml/overwiner_set_valued.py`

An interrupted duplicate control directory contains no epoch ledger or checkpoint and is not
evidence: `labs/results/overwiner-hybrid/gru-control-seed20260720-20260702/`.

## Decision And Next Action

Reject the tested parallel and sequential hybrid recipes. Do not spend three-seed compute or use
the already-consumed February-June period to rescue them. Retain the epoch-eight three-seed GRU as
the marginal-distribution research candidate, still without trading authority.

The next bounded experiment should change the supervision rather than add recurrent capacity:
materialize compact anchor-plus-five acceptable-action targets and train the retained GRU with the
set-valued likelihood. Promotion still requires newly prospective paper evidence, supported tail
calibration, cost/delay robustness, and concentration control.
