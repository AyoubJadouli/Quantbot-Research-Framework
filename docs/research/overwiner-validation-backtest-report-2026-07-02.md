# OverWiner January 2026: Perfect-Possibility Oracle vs Causal Validation

Status: research-only comparison complete; operational result `NO_TRADE`

Date: 2026-07-02

Pair-chart update: 2026-07-05

## Executive Conclusion

The future-aware “perfect possibility” and the causal OverWiner model were compared on exactly the
same strict validation interval: `2026-01-01 00:00 UTC` through `2026-01-31 22:59 UTC`, or 44,580
one-minute rows. Both use next-minute-open entry, non-overlapping positions, and net returns after
the same 21 bps completed buy/sell cost.

The oracle turned 100 USDT into 3,835,538.43 USDT with 3,660/3,660 winning trades. This is an
unattainable dynamic-programming ceiling created by knowing the future pair and exit. It is not
model performance.

The causal model's validation-tuned diagnostic turned 100 into 101.98 USDT with only three trades.
It failed the minimum-trade, Brier, and calibration-error requirements. Therefore zero of 1,536
candidates were accepted and the actual operational result was `NO_TRADE`, preserving 100 USDT.

## Exact Comparison Contract

| Item | Contract |
|---|---|
| Window | 2026-01-01 00:00 through 2026-01-31 22:59 UTC inclusive |
| Rows | 44,580 synchronized one-minute decisions |
| Universe | BTC, ETH, SOL, XRP, BNB, DOGE, SHIB, ADA, AVAX, TRX against USDT |
| Information time | After a completed one-minute candle |
| Entry | Next minute open |
| Oracle exit | Future close 1–60 minutes later, selected with hindsight |
| Causal diagnostic exit | Globally frozen 60-minute close |
| Portfolio | One fully allocated, non-overlapping paper position |
| Starting equity | 100 USDT |
| Cost | 21 bps total round trip, already included in every realized target |
| Additional friction | Spread 0, slippage 0, latency/capacity/missed fills unmodeled |
| Authority | Research only; no order authority or mainnet path |

The strict boundary requires both signal and exit to remain within the 44,580-row validation frame.
The final admissible signal therefore depends on its holding time. Allowing an exit into the
23:00–23:59 purge would raise the oracle to 3,662 trades, but would no longer be the same-window
comparison and is deliberately excluded.

## Headline Results

| Metric | Future-aware oracle | Rejected causal diagnostic | Operational policy |
|---|---:|---:|---:|
| Status | Unattainable ceiling | Validation-tuned, rejected | `NO_TRADE` |
| Accepted authority | None | None | Capital-preserving abstention |
| Trades | 3,660 | 3 | 0 |
| Wins / losses | 3,660 / 0 | 2 / 1 | 0 / 0 |
| Win rate | 100.00% | 66.67% | N/A |
| Sum net bps | 105,938.16 | 197.82 | 0.00 |
| Compounded return bps | 383,543,843.36 | 197.78 | 0.00 |
| 100 USDT ending equity | 3,835,538.43 | 101.98 | 100.00 |
| Maximum closed-trade drawdown | 0.00 bps | 45.92 bps | 0.00 bps |
| Exposure | 58.77% | 0.40% | 0.00% |
| Average net/trade | 28.94 bps | 65.94 bps | N/A |
| Median net/trade | 17.96 bps | 59.28 bps | N/A |

## Image 1: Perfect-Possibility Backtest

![Future-aware perfect-possibility oracle](../../labs/results/overwiner-validation-visual-report-20260702/oracle-perfect-possibility-validation.png)

The equity chart uses `log10(USDT)` because the oracle compounds 3,660 hindsight-selected positive
trades. Average/median/p90 holding time was 7.16/5/16 minutes, and 76,860 aggregate trade-bps of
declared fees were already removed. Pair selections were SHIB 1,436; ADA 514; AVAX 462; XRP 344;
DOGE 311; SOL 293; ETH 145; TRX 89; BNB 57; and BTC 9.

The 100% win rate follows mechanically from future knowledge and the ability to abstain unless a
positive future path exists. It does not show that any causal learner can identify those trades.

## Pair-Level Perfect-Possibility Trade Map

![Ten-pair close series with oracle buys and sells](../../labs/results/overwiner-perfect-win-pair-chart-20260705/perfect-possibility-pair-close-buy-sell.png)

The ten panels show the same strict January oracle ledger on each pair's one-minute close series.
Green upward triangles are the actual simulated buys at the next-minute **open**; red downward
triangles are the hindsight-selected sells at a future **close** one to sixty minutes later. Marker
prices independently reconstruct all 3,660 stored net returns after 21 bps to within 0.0011 bps.

The trade counts are SHIB 1,436; ADA 514; AVAX 462; XRP 344; DOGE 311; SOL 293; ETH 145; TRX 89;
BNB 57; and BTC 9. These are executed points on the unattainable dynamic-programming path. The
separate anchor-plus-five near-point target sets are alternative, often overlapping hindsight
labels and are deliberately not drawn as additional trades.

### Two-day zoom

![Two-day ten-pair oracle zoom](../../labs/results/overwiner-perfect-win-pair-chart-2d-20260705/perfect-possibility-pair-close-buy-sell-2d.png)

This view shows only January 1–2, 2026 UTC from the unchanged month-wide oracle path: 265 trades
and the exact January 3 00:00 close needed to display the final January 2 exit. It is a visual
slice, not a separately optimized two-day backtest.

## Image 2: Causal Validation Backtest

![Causal operational and rejected diagnostic backtest](../../labs/results/overwiner-validation-visual-report-20260702/causal-validation-backtest.png)

The green line is the actual operational result: `NO_TRADE`, flat at 100 USDT. The orange line is
the rejected diagnostic and must not be reported as an approved strategy:

| Exit time | Pair | Realized net | Result |
|---|---|---:|---|
| 2026-01-08 17:14 UTC | ETHUSDT | +59.28 bps | Win |
| 2026-01-26 01:31 UTC | ADAUSDT | +184.46 bps | Win |
| 2026-01-30 13:37 UTC | SOLUSDT | -45.92 bps | Loss |

The diagnostic rule required a 60-minute horizon, predicted mean at least -20 bps, q10 at least
-100 bps, `P(net>0)` at least 0.35, and `P(net>=30)` at least 0.005. It failed:

- minimum trades: 3 observed versus 30 required;
- positive-event Brier: 0.32165 versus maximum 0.30;
- positive-event ECE: 0.31552 versus maximum 0.20.

All 1,536 candidates failed at least one validation constraint. Fee stress was not the deciding
gate because no candidate first passed the base constraints.

## Model Architecture

The selected ensemble contains three independently seeded copies of the same 24,928-parameter
model. Each minute is a synchronized `[10 pairs, 44 features]` slice. Shared pair processing keeps
the model small while the cross-pair projection allows relative selection.

```mermaid
flowchart LR
    A[Completed Binance Spot 1m candles] --> B[Synchronized panel<br/>10 pairs]
    B --> C[Causal features<br/>T × 10 × 44]
    C --> D[Train-only robust scaler]

    D --> E[Shared market projection<br/>44 → 8]
    P[Pair embedding<br/>10 × 8] --> F[Pair tokens<br/>10 × 8]
    E --> F
    F --> G[Flatten cross-pair state<br/>80]
    G --> H[Cross projection<br/>80 → 48]
    H --> I[One-layer causal GRU<br/>hidden 48]

    I --> J[Temporal state 48]
    F --> K[Per-pair token 8]
    J --> L[Concatenate per pair<br/>48 + 8]
    K --> L
    L --> M[Shared pair head<br/>56 → 64]

    M --> N[Mean net<br/>4 horizons]
    M --> O[Monotone quantiles<br/>4 × 7]
    M --> Q[P net greater than 0<br/>4 horizons]
    M --> R[P net at least 30 given positive<br/>4 horizons]
    Q --> S[Coherent P net at least 30]
    R --> S

    N --> T[Average three seeds]
    O --> T
    Q --> T
    S --> T
    T --> U[Validation gates and pair ranking]
    U --> V{Every preservation gate passes?}
    V -- No --> W[Operational NO_TRADE]
    V -. Diagnostic only .-> X[Rejected candidate]
```

### Selected configuration

| Component | Value |
|---|---:|
| Architecture | One-layer GRU |
| Pair embedding | 8 |
| Recurrent hidden size | 48 |
| Pair-head width | 64 |
| Dropout | 0.10 |
| Learning rate | 0.001 AdamW |
| Selected epoch | 3 |
| Parameters/model | 24,928 |
| Final seeds | 20260702, 20260703, 20260704 |
| Output horizons | 5, 15, 30, 60 minutes |
| Quantiles | q05, q10, q25, q50, q75, q90, q95 |

The mean head uses MSE on returns winsorized at ±500 bps. Quantiles use pinball loss. Probability
heads use unweighted proper BCE; the 30-bps head is trained as
`P(net>=30 | net>0)`, then multiplied by `P(net>0)` to maintain coherence.

## Data, Target, and Authority Separation

```mermaid
flowchart TB
    A[Public completed candles] --> B[Causal 44-feature tensor]
    B --> C[Model input]
    C --> D[Distribution forecasts]

    A --> E[Future next-open to future-close outcomes]
    E --> F[terminal_net_bps<br/>5, 15, 30, 60m]
    E --> G[best pair and 1–60m exit targets]

    F --> H[Training loss and realized scoring only]
    G --> I[Oracle upper-bound computation only]

    I -. never an input .-> J[Future-aware perfect possibility]
    H -. never an input .-> C
    D --> K[Validation-only rule grid]
    K --> L[Fail-closed policy]
    L --> M[NO_TRADE]
```

Feature and target arrays are physically separate. Future best-pair/exit labels feed only the
oracle computation; they never enter model inference. The causal model uses only features available
at or before the decision candle.

## Training and Validation Chronology

```mermaid
flowchart LR
    A[Apr–Nov 2025<br/>candidate training] -->|60m purge| B[Dec 2025<br/>architecture and epoch selection]
    B --> C[Apr–Dec refit<br/>three seeds]
    C -->|60m purge| D[Jan 1–31 22:59<br/>policy validation]
    D --> E{1,536 candidate gates}
    E -- 0 accepted --> F[Freeze NO_TRADE]
    E -. rejected diagnostic .-> G[Three validation trades]
    F -->|60m purge| H[Feb–Jun mechanically locked test]
```

The architecture search stopped after five of eight declared candidates because three consecutive
candidates failed to improve December proper loss. The winner was trial 2 at December loss
0.194309. January selected only the trading rule; February-June did not select or repair it.

The January grid was widened after a one-trial selection-only smoke run showed that the first grid
was mechanically too restrictive. February-June remained unopened, but January is therefore
adaptively reused rather than a pristine one-shot calibration period.

## Aggregate Forecast Quality on January

| Metric | Value |
|---|---:|
| Mean-return MAE | 25.24 bps |
| Mean-return RMSE | 44.49 bps |
| `P(net>0)` Brier / ECE | 0.1350 / 0.0116 |
| `P(net>=30)` Brier / ECE | 0.0520 / 0.0078 |
| Seven-quantile mean absolute coverage error | 0.0041 |

Aggregate calibration was strong, but the high-confidence tail contained too few trades and was
not calibrated well enough to authorize selection. Good distribution forecasts do not by
themselves prove a fee-positive trading edge.

## Later Locked Diagnostic Context

The operational February-June result remained `NO_TRADE`. Applying the rejected January diagnostic
without changing it produced four trades, two wins, and -21.15 summed net bps after the included
fee; +5 bps extra friction reduced this to -41.15 bps. This later evidence supports the January
rejection but does not retroactively alter the same-window charts above.

## Limitations and Safety

- The oracle has complete future pair and exit knowledge and unlimited notional scalability. Its
  terminal equity is not a forecast, achievable target, or model result.
- Candle labels cannot measure spread, slippage, latency, capacity, queueing, or missed fills. These
  are zero even though the 21 bps declared cost is included.
- The causal diagnostic is tuned on January itself; it is not an out-of-sample return.
- The current policy freezes one global exit horizon. It does not learn `EXIT_NOW` versus
  `HOLD_ONE_MINUTE` for an open position.
- Realtime work validates input/state preparation only. It is not an end-to-end inference or paper
  execution bridge.
- The ten assets remain mechanically pre-screened research candidates with
  `needs_scholar_review`; this report is not a halal ruling.
- No output in this report grants live, testnet, or paper-order authority.

## Reproducible Artifacts

- Oracle image: `labs/results/overwiner-validation-visual-report-20260702/oracle-perfect-possibility-validation.png`
- Causal image: `labs/results/overwiner-validation-visual-report-20260702/causal-validation-backtest.png`
- Comparison metrics: `labs/results/overwiner-validation-visual-report-20260702/comparison.json`
- Oracle trades: `labs/results/overwiner-validation-visual-report-20260702/oracle-validation-trades.csv`
- Artifact hashes: `labs/results/overwiner-validation-visual-report-20260702/artifact-manifest.json`
- Generator: `scripts/generate_overwiner_validation_report.py`
- Pair close/buy/sell chart: `labs/results/overwiner-perfect-win-pair-chart-20260705/perfect-possibility-pair-close-buy-sell.png`
- Exact marker ledger: `labs/results/overwiner-perfect-win-pair-chart-20260705/oracle-buy-sell-markers.csv`
- Pair-chart summary and hashes: `labs/results/overwiner-perfect-win-pair-chart-20260705/summary.json`
  and `labs/results/overwiner-perfect-win-pair-chart-20260705/artifact-manifest.json`
- Pair-chart generator: `scripts/generate_overwiner_oracle_pair_chart.py`
- Two-day zoom, marker ledger, and generator:
  `labs/results/overwiner-perfect-win-pair-chart-2d-20260705/perfect-possibility-pair-close-buy-sell-2d.png`,
  `labs/results/overwiner-perfect-win-pair-chart-2d-20260705/oracle-buy-sell-markers-2d.csv`, and
  `scripts/generate_overwiner_oracle_pair_zoom_2d.py`
- Oracle optimizer: `src/quantbot/research/overwiner_validation_report.py`
- Causal campaign summary: `labs/results/overwiner-causal-training/full-20260702-v1/summary.json`
- Full causal experience: `docs/experiences/overwiner-causal-training-2026-07-02.md`

Reproduction command:

```bash
.venv/bin/python scripts/generate_overwiner_validation_report.py
.venv/bin/python scripts/generate_overwiner_oracle_pair_chart.py
.venv/bin/python scripts/generate_overwiner_oracle_pair_zoom_2d.py
```

## Decision

Accept the oracle only as an upper-bound visualization. Reject the causal diagnostic as operational
evidence despite its three profitable validation trades. Preserve the actual policy as `NO_TRADE`
and do not continue tuning on January or February-June. A new attempt requires prospective data or
a newly predeclared nested validation protocol.
