# OverWiner Set-Valued Timing Targets And Hurdle Head

Status: timing predictor passed proper-score gates; economic selector rejected; `NO_TRADE`

Last updated: 2026-07-02

## Compact Summary

The hybrid encoder screen was rejected, so the next experiment changes the supervision rather
than adding recurrent capacity. A direct generator now materializes an unordered set of one anchor
plus at most five nearby/later timing actions that remain strictly above 30 net bps after the
included 21 bps round-trip cost and within 20 bps of the anchor. The full 15-month store is only
94 MiB, is byte/set-equivalent to the dense oracle in focused tests, erases anchor rank, and keeps
the final 68 minutes invalid. A factorized `NO_OPPORTUNITY`/conditional-action head is implemented
on a frozen GRU representation. Historical model gates are not yet evidence of trading authority.

## Full Target Store

Path: `data/processed/overwiner-15m-1m-set-v1/`

| Item | Result |
|---|---:|
| Decision rows | 656,640 |
| Pair rows | 6,566,400 |
| Valid pair rows | 6,565,720 |
| Invalid tail pair rows | 680 = 68 minutes x 10 pairs |
| Valid `NO_OPPORTUNITY` rows | 4,450,035 |
| Non-empty acceptable sets | 2,115,685 (32.22% of valid) |
| Full anchor plus five sets | 967,528 (45.73% of non-empty) |
| Distinct timing actions | 140 |
| Stored capacity | 6 IDs per row/pair |
| On-disk size | 94 MiB |

The store contains canonical ascending `uint8` action IDs `1..140`, sentinel `255`, an explicit
validity mask, and aligned float32 opens/closes for scoring wrong predicted actions. It does not
contain anchor flags, action rank, returns, regret, pair winners, or runtime actions. A valid empty
set means `NO_OPPORTUNITY`; an invalid row is excluded from loss.

All ten public archive loads returned 656,640 rows with zero missing days. The builder stopped at
the authoritative 2026-06-30 23:59 UTC boundary and did not fetch later candles to repair the
final 68 labels.

Array hashes:

- acceptable IDs: `83c398208d3ea2dba16f2c23f130d1dfb9ada488a9ad09a9c94daa464fb01536`
- target validity: `bca12ff08d595635fc3fc215c2d93c31d4c428a1e8333079529bf5f66c26c742`
- aligned opens: `739555e03626643d5ba5f3cf0f7ed719453e260a4c4418c32797d747da76646c`
- aligned closes: `c4816592feb6ba823dfa44cb323585a0334aa8ac481b5baec735f5ff61d94db6`

## Generator Validation

The optimized generator computes only the 140 unique zero-friction actions in bounded chunks.
Extra cost stress is a later constant subtraction. It was compared with the existing dense
5-delay x 4-hold x 7-jitter x 4-friction oracle across multiple chunk sizes, randomized price
paths, pair availability gaps, timestamp gaps, incomplete tails, equal-return ties, and the strict
30-bps boundary. Stored action sets and validity masks matched exactly.

The compact-store suite passed 20 direct tests and 51 combined opportunity/set tests. A synthetic
4,096-decision chunk completed in 0.268 seconds with about 100 MiB bounded working memory.

## Timing Model Contract

The retained sequence model exposes its unchanged `[batch,time,10,64]` pair representation.
Legacy output math, state keys, and strict checkpoint loading remain identical. A separate linear
hurdle head emits:

```text
opportunity_logit:          [batch, time, 10]
conditional_action_logits: [batch, time, 10, 140]
```

The coherent law is `P(NO_OPPORTUNITY)=1-sigmoid(z)` and
`P(action)=sigmoid(z)*softmax(action_logits)`. The proper loss is occurrence log loss plus, for a
non-empty set, negative log probability assigned to any acceptable action. There is no exact
anchor target, class weighting, or cross-pair selection.

A real-store smoke exposed and fixed an action-ID boundary bug: padding sentinel 255 originally
clamped to the same conditional position as valid action 140 and could overwrite membership. The
implementation now accumulates only true membership, with a regression for
`[137,138,139,140,255,255]`.

## Artifacts And Code

- Store manifest: `data/processed/overwiner-15m-1m-set-v1/manifest.json`
- Direct/store code: `src/quantbot/ml/overwiner_set_target_store.py`
- Builder: `scripts/build_overwiner_set_targets.py`
- Timing head/loss: `src/quantbot/ml/overwiner_timing.py`
- Campaign metrics/gates: `src/quantbot/ml/overwiner_set_campaign.py`
- Campaign plan: `docs/exec-plans/completed/0047-overwiner-set-valued-timing-head.md`

## Current Decision And Next Step

The target store and model contract are accepted as research infrastructure. The model also passed
the declared predictability gates:

| Metric | December baseline -> candidate | January baseline -> candidate |
|---|---:|---:|
| Joint set NLL | 1.418245 -> 1.320633 | 1.354600 -> 1.275916 |
| Opportunity Brier | 0.204499 -> 0.165623 | 0.183352 -> 0.155065 |
| Conditional set NLL | 3.126434 -> 3.108117 | 3.096594 -> 3.077477 |

Paired UTC-day NLL intervals were `[-0.12210,-0.07419]` in December and
`[-0.09791,-0.06143]` in January. The three-seed final head therefore becomes the best current
predictor for the unordered timing-set target.

Economic selection failed. January MAP actions selected 70,311 overlapping pair rows, only 41.40%
were positive, mean net was -18.03 bps after the included fee, and q90 cash-aware regret was
170.07 bps. Conditional top-one hit rate was unchanged from the baseline and top-three hit rate was
worse. February-June remained unopened by configuration.

Retain the target predictor for research but reject action authority. A next model should predict a
structured, cost-stressed return/utility surface over action coordinates rather than only set
membership. It requires new OOF/prospective validation. Operational behavior remains `NO_TRADE`.

Full evidence: `labs/results/overwiner-set-model/full-20260702-v1/summary.json` and
`docs/research/overwiner-set-valued-timing-report-2026-07-02.md`.
