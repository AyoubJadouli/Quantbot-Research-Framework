# OverWiner Action-Utility And Selection-Aware Return Report

Date: 2026-07-03

Decision: no supported fee-positive action policy; operational `NO_TRADE`

## Outcome

Three increasingly direct output designs were evaluated over the same bounded 1-minute,
ten-pair research prefix. The distributional model learned the return surface better than a
constant baseline, but its calibrated lower bounds never beat cash. The direct expected-net head
and the final cross-pair selection-aware head both collapsed to one BTC/action candidate and were
worse than their constant baselines on December selection metrics.

| Iteration | December evidence | Result |
|---|---|---|
| Five net-return quantiles | Pinball 8.9724 vs 9.7574 bps baseline | Proper score improved 8.05%, but all corrected +10-bps scores were negative; zero trades |
| Direct winsorized mean | MSE 1,764.75 vs 1,744.74 bps2 | Worse absolute and centered error; zero preliminary candidates; expected-policy January unscored |
| 0.25 absolute + 0.75 cross-pair-centered mean | Absolute MSE 1,757.79 vs 1,744.92; centered MSE 448.56 vs 444.43 bps2 | Failed centered-skill and correction-supply gates; expected-policy January unscored |

The final model predicted only -23.98 to -17.41 bps net mean for its row winners. All 44,572
December winners were BTCUSDT/action 1, and none remained eligible after the frozen optimism and
+10-bps admission margin. This is a model-collapse result, not a threshold problem.

## Final December Gate

| Criterion | Required | Observed | Result |
|---|---:|---:|---|
| Preliminary supply | at least 30 trades and 15 active days | 0 trades, 0 days | Fail |
| Absolute MSE ratio | at most 1.0200 x constant | 1.007375 x | Pass |
| Cross-pair-centered MSE | strictly below constant | 448.5624 vs 444.4296 bps2 | Fail |
| Weighted 25/75 objective | diagnostic only | 775.8683 vs 769.5515 bps2 | Worse |
| Predicted-best-pair regret | diagnostic only | 30.0706 vs 29.0764 bps | Worse |

The paired-day centered-MSE delta was +4.1326 bps2; its one-sided 95% bootstrap interval was
[+2.3329, +5.8787]. Thus the centered deterioration was broad across days rather than one outlier.
The candidate's mean bias was -1.2612 bps, within the non-veto two-bps diagnostic band, but good
global bias did not create pair-ranking skill.

## Frozen Architecture And Replay

```mermaid
flowchart LR
    D[1m causal features<br/>10 pairs] --> E[Causal GRU encoder<br/>all earlier rows]
    E --> Q[Five-quantile<br/>pair x action head]
    E --> M[Absolute expected-net<br/>pair x action head]
    E --> S[Selection-aware expected-net head<br/>0.25 absolute + 0.75 centered]
    A[140 action coordinates<br/>delay, exit, duration] --> Q
    A --> M
    A --> S
    T[Exact target<br/>future close / delayed open<br/>gross - 21 bps] --> L[Complete 10-pair loss cells]
    L --> Q
    L --> M
    L --> S
    S --> G{Frozen December gate}
    G -- fail --> N[NO_TRADE<br/>expected-policy January unscored]
    G -- pass --> C[Freeze corrections and cadence]
    C --> J[One-shot January expected-policy replay]
    J --> P[One slot, 5m cooldown,<br/>max 4 entries/day]
    P --> X[+5/+10/+20 bps stress gates]
```

The action target for signal row `t`, pair `p`, and action `a` was:

```text
Y[t,p,a] = 10,000 * (close[t + exit[a], p]
                     / open[t + delay[a] + 1, p] - 1) - 21
```

The final head used targets winsorized to +/-500 bps and centered only across the ten pairs for
each time/action cell:

```text
loss = 0.25 * MSE(mean, Y) + 0.75 * MSE(center_pairs(mean), center_pairs(Y))
```

Only cells with all ten pairs valid contributed. The +10 bps admission margin was separate from
the 21 bps target fee. Replay results subtract 21 bps exactly once, then report independent
+5/+10/+20 bps friction stresses.

## Data Boundaries And Validation Integrity

- Model fit: rows 0:351292, April-November 2025.
- December calibration/model gate: rows 351360:395932.
- January legacy quantile replay: rows 396000:440572.
- A 68-minute purge separates every stage.
- The selection-aware expected branch failed in December, so its final December and January
  prediction artifacts were not generated.
- The hard prefix ceiling was row 440640, February 1, 2026. February-June were never opened.
- The direct expected branch was evidence-only and had no path to model advancement.
- A pre-replay audit removed legacy global-MSE and bootstrap diagnostics from the veto set; the
  declared gate alone controlled whether the expected branch could score January.

The quantile head retained its proper-score gain on the already consumed January quantile replay:
9.3176 vs 10.1849 bps mean pinball. That result does not rescue the strategy: all nine corrected
q10/q25/q50 cadence policies made zero trades because every stressed lower bound was cash-negative.

## Interpretation

The training objective improved on each of seven April-November action shards, yet reversed on
December. The most likely limitation is not insufficient recurrent depth; it is that candle-only
features do not contain stable one-to-68-minute cross-pair information large enough to overcome a
31-bps hurdle (21-bps declared round trip plus the 10-bps safety margin). Reusing December or
January to relax that hurdle would select noise and invalidate the evidence.

Further architecture tests must therefore use internal April-November walk-forward folds and a
fixed multiple-comparison rule. January cannot be used to choose the next architecture. New
microstructure inputs such as spread, book imbalance, depth, trade flow, and executable fill
quality are more promising than another unconstrained recurrent sweep, but require new data.

## Evidence

- Full final summary: `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/summary.json`
- Selection-aware training history: `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/selection-aware-expected-history.csv`
- Selection-aware preliminary predictions: `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/predictions-selection-aware-expected-preliminary-december.npz`
- Checkpoint SHA-256: `df04d68bdd5dc921f3c6d8fcb9c29705d9a059d919370f07ab83bc52797814a0`
- Dataset-prefix hashes: `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/dataset-prefix-hashes.json`
- Runner: `scripts/train_overwiner_action_utility.py`
- Configuration: `config/overwiner-action-utility.research.yaml`
- Experience memory: `docs/experiences/overwiner-action-utility-2026-07-03.md`
- ExecPlan: `docs/exec-plans/completed/0049-overwiner-action-utility-cadence.md`

This remains historical research only. It adds no broker dependency, paper authorization, testnet
authorization, or mainnet order path.
