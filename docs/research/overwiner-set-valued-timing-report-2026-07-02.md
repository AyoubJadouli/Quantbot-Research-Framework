# OverWiner Set-Valued Timing Model Report

Date: 2026-07-02

Decision: best timing-target predictor so far; economic selector rejected; operational `NO_TRADE`

## Outcome

The frozen eight-epoch GRU plus a three-seed factorized timing head learned the new unordered
anchor-plus-five target better than a train-only pair-constant baseline on both December and
January. The gain is statistically supported for joint set likelihood and also improves opportunity
calibration and conditional acceptable-action likelihood.

It is not a profitable selector. On January, independently applying the model's MAP action to each
pair produced 70,311 selected pair-rows with a mean -18.03 bps after the included 21 bps cost.
Only 41.40% were positive and q90 cash-aware regret was 170.07 bps. These overlapping per-pair
outcomes are diagnostics, not a portfolio backtest.

## Architecture

```mermaid
flowchart LR
    X[Completed 1m panel<br/>10 pairs x 44 causal features] --> G[Frozen 8-epoch GRU]
    G --> R[Pair representation<br/>10 x 64]
    R --> O[Opportunity logit]
    R --> A[140 conditional timing logits]
    O --> P[Coherent hurdle distribution]
    A --> P
    T[Compact unordered target set<br/>0 or up to 6 action IDs] -. loss only .-> L[Factorized proper set NLL]
    P --> L
    P --> D[Research diagnostics]
    D --> N[NO_TRADE<br/>no cross-pair authority]
```

The existing fixed-horizon forecast heads and encoder are unchanged. Only a 9,165-parameter linear
timing head trains. `P(NO_OPPORTUNITY)=1-sigmoid(z)` and each timing action receives
`sigmoid(z)*softmax(action_logits)`. Non-empty targets reward total probability assigned to any
retained point; no anchor receives special status.

## Target And Chronology

- 140 distinct `(entry_delay, actual_exit_offset)` actions.
- Strictly greater than 30 net bps after 21 bps round-trip cost.
- Maximum 20 bps regret; one anchor plus at most five near/later alternatives.
- Required target purge: 68 minutes.
- April-November: inner encoder/head training.
- December: head epoch selection and expansion gate.
- April-December: final head training on three frozen GRU checkpoints.
- January: corroboration gate.
- February-June: not read by this campaign; configured off.

## Proper-Score Results

| Period / metric | Pair-constant baseline | Frozen-GRU timing head | Change |
|---|---:|---:|---:|
| December joint set NLL | 1.418245 | 1.320633 | -6.88% |
| December opportunity Brier | 0.204499 | 0.165623 | -19.01% |
| December conditional set NLL | 3.126434 | 3.108117 | -0.59% |
| January joint set NLL | 1.354600 | 1.275916 | -5.81% |
| January opportunity Brier | 0.183352 | 0.155065 | -15.43% |
| January conditional set NLL | 3.096594 | 3.077477 | -0.62% |

The 20,000-sample paired UTC-day intervals for candidate-minus-baseline joint NLL were:

- December: `[-0.12210, -0.07419]` across 31 days.
- January: `[-0.09791, -0.06143]` across 31 days.

Both declared expansion gates passed. January occurrence ECE improved from 0.03698 to 0.01243.
However, conditional top-one hit rate was unchanged at 19.12%, and top-three hit rate declined from
28.24% to 27.05%. Most of the useful gain is therefore opportunity occurrence/calibration, not
precise action ranking.

## Economic Diagnostic

| January per-pair MAP diagnostic | Result |
|---|---:|
| Valid pair rows | 445,720 |
| Selected pair rows | 70,311 (15.77%) |
| Positive selected rows | 29,110 (41.40%) |
| Mean net | -18.03 bps |
| Sum of overlapping pair-row net | -1,267,479 bps |
| Mean cash-aware regret | 81.60 bps |
| q90 cash-aware regret | 170.07 bps |
| +10 bps stress sum | -1,970,589 bps |

The large summed number must not be interpreted as portfolio PnL: rows and pairs overlap, capital
constraints are absent, and the head is not a calibrated joint ten-pair selector. The negative mean
and regret are sufficient to reject action authority.

## Interpretation And Next Model

The hurdle model answers “is there a robust opportunity somewhere in this pair's 140-action
surface?” better than a constant prior. It does not yet answer “which exact action has positive
expected net value?” well enough. Set membership assigns the same penalty to every wrong action,
whether its realized net is mildly or severely negative.

The next justified model is a structured utility surface, not another GRU/LSTM sweep: retain the
frozen representation, encode action coordinates, and predict cost-stressed net-return
distribution or conservative utility for all 140 actions. Train it with leakage-safe action-return
supervision generated chunkwise from aligned prices, and evaluate through new walk-forward OOF or
prospective data. A joint pair/cash selector and selected-regret calibration remain separate gates.

## Evidence

- Full result: `labs/results/overwiner-set-model/full-20260702-v1/summary.json`
- December gate: `labs/results/overwiner-set-model/full-20260702-v1/december-gate.json`
- January gate: `labs/results/overwiner-set-model/full-20260702-v1/january-gate.json`
- Economic diagnostic:
  `labs/results/overwiner-set-model/full-20260702-v1/january-economic-diagnostic.json`
- Target manifest: `data/processed/overwiner-15m-1m-set-v1/manifest.json`
- Configuration: `config/overwiner-set-model.research.yaml`
- Experience memory: `docs/experiences/overwiner-set-valued-timing-2026-07-02.md`

No output has paper, testnet, or mainnet authority.
