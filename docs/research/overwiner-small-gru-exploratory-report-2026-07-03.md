# OverWiner Small-GRU Exploratory Check

Date: 2026-07-03

Decision: exploratory model rejected; operational `NO_TRADE`

## Outcome

One deliberately small recurrent model was tested on the same July, September, and November 2025
pre-December folds used by the frozen architecture screen. The GRU has one layer, hidden size 32,
and 13,696 trainable parameters. Its pooled complete-surface loss was 1,258.1512 bps2 versus
1,257.7309 bps2 for the matched fit-only pair/action constant, a ratio of `1.000334`.

This is the closest neural architecture to the constant on these folds so far, improving on the
prior-screen Patch Mixer's `1.000993` ratio. It still did not beat the constant, missed the frozen
`0.995` diagnostic threshold, and chose cash on every validation decision.

| Model | Parameters | Pooled loss | Constant loss | Ratio | Favorable folds | Result |
|---|---:|---:|---:|---:|---:|---|
| Small GRU | 13,696 | 1,258.1512 | 1,257.7309 | 1.000334 | 1 / 3 | Reject |
| Patch Mixer reference | 92,216 | 1,258.9801 | 1,257.7309 | 1.000993 | 1 / 3 | Reject |
| TCN/action-graph reference | 71,705 | 1,264.3708 | 1,257.7309 | 1.005279 | 1 / 3 | Reject |
| Axial-attention reference | 182,361 | 1,267.0503 | 1,257.7309 | 1.007410 | 0 / 3 | Reject |

The GRU comparison was requested after the three reference results were visible. It is therefore
post-hoc and cannot retroactively join that frozen model family or become a selected winner.

## Fold Results

| Fold | GRU total MSE | Constant MSE | Ratio | Cash rate |
|---|---:|---:|---:|---:|
| July | 1,410.6146 | 1,409.3565 | 1.000893 | 100% |
| September | 864.4672 | 864.3548 | 1.000130 | 100% |
| November | 1,494.5006 | 1,494.6371 | 0.999909 | 100% |

The November gain was about 0.0091%, while July and September were worse. Pooled pair-centered MSE
was 684.5588 versus 684.5391 for constant. Pooled action-centered MSE was 1,098.6109 versus
1,098.5101. Both centered diagnostics therefore also missed their required improvement.

Candidate and baseline cash-aware regret were identical in all three folds. The regret difference,
bootstrap standard error, and one-sided 98.33% upper bound were all `0.0` bps. A bound equal to zero
does not pass the requirement that it be below zero.

## Architecture

```mermaid
flowchart LR
    X[128 completed 1m rows<br/>10 pairs x 44 features] --> P[Shared per-pair input<br/>+ 4-d pair identity]
    P --> G[One unidirectional GRU<br/>hidden size 32]
    G --> S[Ten pair states]
    S --> M[Synchronized market mean]
    S --> C[Pair + market + relative context<br/>rank 16]
    M --> C
    A[140 canonical timing coordinates] --> E[Coordinate decoder<br/>rank 16]
    C --> D[Dot-product surface + -21 bps prior]
    E --> D
    D --> Y[10 x 140 expected net bps]
    Y --> H{Cash hurdle<br/>prediction - 10 bps > 0?}
    H -- no on all rows --> N[NO_TRADE]
```

The `-21 bps` parameter is a conservative initialization prior, not a second fee subtraction.
Realized targets subtract the 21 bps round-trip cost exactly once. The separate 10 bps margin is
applied only by the stressed cash-aware regret diagnostic.

## Validation And Safety

- Exactly 4,096 deterministic fit decisions per fold, two epochs, batch 32, seed `20260760`.
- A 128-minute causal feature window and the full ten-pair by 140-action target surface.
- The same 0.25 absolute / 0.375 pair-centered / 0.375 action-centered loss and analytic fit-only
  constant as the prior screen.
- Validation counts were 646, 626, and 626 decisions on the fixed 69-minute lattice.
- The November last decision was row 351285 and its latest target was row 351353, below the hard
  exclusive ceiling 351360.
- December and January numeric data were not read or scored.
- All three checkpoints strict-loaded with finite state and scaler tensors.
- The full run took 46.24 seconds on CPU.
- The smoke run exposed July mechanics before the full run. No source or configuration changed
  afterward, but this reinforces that the result is exploratory rather than confirmation.
- The runner contains no broker or order path and always emits `NO_TRADE`.

## Interpretation

Reducing capacity helped approximation slightly: 13,696 parameters came closer to the constant
than models with 71,705 to 182,361 parameters. That is evidence that larger architecture was not
the bottleneck. The remaining difference is economically decisive: the GRU did not improve the
pooled or centered errors and found no prediction above the stressed cash alternative.

The result is `EXPLORATORY_SMALL_GRU_REJECTED`. It does not justify another hidden-size, layer,
seed, epoch, or threshold sweep on the consumed folds. A scientifically distinct next test needs
prospective executable microstructure data or a new predeclared shadow period.

## Evidence

- Summary: `labs/results/overwiner-small-gru-screen/full-20260703-v1/summary.json`
- Three checkpoints: `labs/results/overwiner-small-gru-screen/full-20260703-v1/checkpoint-*.pt`
- Prefix/source/config/manifest hashes:
  `labs/results/overwiner-small-gru-screen/full-20260703-v1/*-hashes.json`
- Training history:
  `labs/results/overwiner-small-gru-screen/full-20260703-v1/training-history.csv`
- Model: `src/quantbot/ml/overwiner_small_gru.py`
- Runner: `scripts/screen_overwiner_small_gru.py`
- Configuration: `config/overwiner-small-gru-screen.research.yaml`
- ExecPlan: `docs/exec-plans/completed/0051-overwiner-small-gru-exploratory.md`

This is consumed historical research only. It does not authorize paper, testnet, or mainnet
trading.
