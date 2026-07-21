# OverWiner Pre-December Architecture Screen

Date: 2026-07-03

Decision: no supported architecture; operational `NO_TRADE`

## Outcome

Three materially different non-recurrent models were trained and scored on fixed July, September,
and November 2025 walk-forward folds. Every numeric array was truncated before December. None beat
the matched pair/action constant by the frozen loss gate, and every model chose cash at every
+10-bps-stressed validation decision.

| Architecture | Parameters | Pooled total MSE | Constant MSE | Ratio | Favorable folds | Gate |
|---|---:|---:|---:|---:|---:|---|
| Patch Mixer | 92,216 | 1,258.9801 bps2 | 1,257.7309 bps2 | 1.000993 | 1 / 3 | Fail |
| Dilated TCN + action graph | 71,705 | 1,264.3708 bps2 | 1,257.7309 bps2 | 1.005279 | 1 / 3 | Fail |
| Axial set attention | 182,361 | 1,267.0503 bps2 | 1,257.7309 bps2 | 1.007410 | 0 / 3 | Fail |

The pass threshold was at most `0.995` times constant, plus separate pair/action-centered gains,
at least two favorable folds, no fold above `1.02`, and a negative multiplicity-adjusted regret
upper bound. Patch Mixer was numerically closest to the baseline; it is not a supported model.

![Architecture loss ratios](../../labs/results/overwiner-architecture-screen/full-20260703-v1/plots/architecture-loss-ratios.png)

## Fold Results

| Fold | Patch Mixer ratio | TCN graph ratio | Axial ratio | Best point result |
|---|---:|---:|---:|---|
| July | 1.001650 | 1.008678 | 1.003091 | Constant |
| September | 1.001793 | 1.009849 | 1.026878 | Constant |
| November | 0.999892 | 0.999329 | 1.000353 | TCN graph, but only a 0.067% point gain |

Pooled pair-centered MSE also worsened or tied: constant was 684.5391 bps2, versus 685.0613 for
Patch Mixer, 684.5588 for TCN graph, and 688.9597 for axial attention. Pooled action-centered MSE
was 1,098.5101 for constant, versus 1,100.2220, 1,100.3173, and 1,099.0226 respectively.

The axial model additionally breached the frozen single-fold ceiling in September with a 1.026878
loss ratio.

## Cash-Aware Result

All three architectures chose cash on 100% of the 1,898 non-overlapping validation decisions.
The matched constant also chose cash, so candidate-minus-baseline regret was exactly 0.0 bps in
all 91 UTC-day clusters. The one-sided 98.33% bootstrap upper bound was therefore 0.0, not below
zero, and all models failed the regret gate.

This abstention avoided unproven trades, but it did not identify the historical oracle
opportunities. The common cash-aware regret was 86.13 bps in July, 69.17 bps in September, and
67.98 bps in November on the fixed 69-minute lattice.

![Cash and regret results](../../labs/results/overwiner-architecture-screen/full-20260703-v1/plots/architecture-cash-regret.png)

## Frozen Screen Architecture

```mermaid
flowchart LR
    X[128 completed 1m rows<br/>10 pairs x 44 features] --> A[Patch Mixer]
    X --> B[Dilated depthwise TCN<br/>+ band-aware action graph]
    X --> C[Axial temporal attention<br/>+ cross-pair set attention]
    V[140 delay/holding coordinates] --> A
    V --> B
    V --> C
    A --> Y[10 x 140 expected net bps]
    B --> Y
    C --> Y
    T[Delayed next-open to future-close<br/>gross - 21 bps] --> L[0.25 absolute<br/>0.375 pair-centered<br/>0.375 action-centered]
    Y --> L
    L --> G{Three-fold futility gate}
    G -- no survivor --> N[NO_SUPPORTED_ARCHITECTURE<br/>NO_TRADE]
    G -- survivor --> F[Separate 6-fold/3-seed<br/>confirmation required]
```

The two-axis loss was added specifically to prevent the earlier pair/action collapse. It did not
create stable out-of-sample skill: training losses fell, but the constant remained better when
the next untouched month was scored.

## Chronology And Safety

- Fit/validate folds were April-June to July, April-August to September, and April-October to
  November.
- Each boundary had a 68-minute purge and every validation target ended inside its own month.
- Each model used exactly 4,096 deterministic fit decisions per fold, two passes, seed 20260760,
  and the same analytic fit-only constant.
- Validation used a fixed 69-minute non-overlap lattice.
- Targets subtract 21 bps exactly once. Regret applies the separate +10 bps safety friction once.
- Numeric array views and prefix hashes ended at row 351360, December 1 exclusive.
- December and January were not scored, predicted, hashed, or used for selection.
- Full immutable manifests and `.npy` shape/dtype headers were parsed only to validate schemas;
  post-ceiling numeric pages were not indexed.
- No code path reaches a broker or constructs an order.

An initial run was interrupted before the first TCN metric because its source changed after process
startup. The completed campaign restarted from frozen source and embedded those hashes in every
checkpoint. All nine final checkpoints reload strictly under the current source; their hashes,
parameter counts, finite tensors, fold metadata, and safety flags were independently verified.

## Interpretation And Terminal Decision

The best new architecture was merely the one that lost least to a constant. More importantly, all
three independently rediscovered that expected post-fee utility was below the cash alternative.
This agrees with the earlier GRU/LSTM/hybrid/action-head evidence: the current candle-only inputs
do not reveal a stable short-horizon edge large enough to overcome 21 bps plus the safety margin.

Plan 0050 therefore reaches its predeclared terminal condition: stop architecture changes on this
candle-only input contract and do not open December. The next scientifically distinct experiment
requires new information—spread, executable depth, order-book imbalance, trade flow, queue/fill
quality, or a genuinely prospective shadow period—not another capacity or threshold sweep.

## Evidence

- Summary: `labs/results/overwiner-architecture-screen/full-20260703-v1/summary.json`
- Prefix hashes: `labs/results/overwiner-architecture-screen/full-20260703-v1/prefix-hashes.json`
- Source hashes: `labs/results/overwiner-architecture-screen/full-20260703-v1/source-hashes.json`
- Nine checkpoints: `labs/results/overwiner-architecture-screen/full-20260703-v1/checkpoint-*.pt`
- Training history: `labs/results/overwiner-architecture-screen/full-20260703-v1/training-history.csv`
- Plot generator: `scripts/generate_overwiner_architecture_screen_plots.py`
- Screen runner: `scripts/screen_overwiner_architectures.py`
- Model module: `src/quantbot/ml/overwiner_architecture_screen.py`
- Statistics module: `src/quantbot/ml/overwiner_architecture_stats.py`
- Configuration: `config/overwiner-architecture-screen.research.yaml`
- ExecPlan: `docs/exec-plans/completed/0050-overwiner-predecember-architecture-screen.md`

This is consumed historical research only. It does not authorize paper, testnet, or mainnet
trading.
