# OverWiner After-Minimum Buy And Sell-Policy Campaign

Status: v1 stopped for support; underpowered v2 trained and failed all economic gates; operational `NO_TRADE`

Last updated: 2026-07-05

## Compact Summary

ExecPlan 0060 changed the buy output to a literal hindsight label: a next-open purchase must have
at least +40 gross bps available at a later next-open within one hour, and the decision must occur
after the earliest minimum in its centered `[-60,+60]` minute low window. Centered/future values
are targets only. A bounded two-epoch hard-negative buy refiner is followed by a sell model trained
only on frozen out-of-fold buy selections, including losses. The v1 buy campaign selected round 3
but produced only 243 July sell-fit episodes versus the frozen 500 minimum, so it correctly stopped
before sell fitting or opening December/January-June. No model is authorized to trade.

## V1 Result

| OOF month | Frozen episodes | Symbols | Buy-label precision | Purpose |
|---|---:|---:|---:|---|
| July 2025 | 243 | 6 | 58.02% | sell fit; failed 500-episode floor |
| September 2025 | 108 | 6 | 53.70% | sell-model selection |
| November 2025 | 248 | 5 | 56.45% | would be joint validation |

Terminal status: `INSUFFICIENT_BUY_SELECTED_EPISODES`. The reason was exactly `July=243 < 500`;
September exceeded its v1 minimum of 30 and had six symbols. December and the consumed 2026 score
period remained unopened by the full v1 campaign.

June calibration froze hard-negative round 3. Its best supported target frontier used threshold
0.65 with 1,883 decisions, 57.04% label precision, and a 54.79% Wilson lower bound. The OOF episode
ledger is smaller because sell training reserves one full 61-minute horizon per entry.

## Support-Adjusted V2 Result

V2 lowered only the July fit floor from 500 to 200, tightened September validation from 30 to 60,
and retained every model, replay, cost, gate, and split. This amendment followed observation of v1
counts, so its permanent status is
`SUPPORT_ADJUSTED_UNDERPOWERED_POSTHOC_NEVER_PROMOTABLE`.

| Window / policy | Trades/day | Gross mean | Net mean @21 | Final 100 USDT | Intratrade DD |
|---|---:|---:|---:|---:|---:|
| November learned | 18.57 | -0.07 bps | -21.07 bps | 30.55 | -69.87% |
| November fit-only constant | 8.27 | -6.20 bps | -27.20 bps | 50.10 | -52.97% |
| December learned | 8.00 | -0.71 bps | -21.71 bps | 75.61 | -25.42% |
| December fit-only constant | 4.94 | -6.09 bps | -27.09 bps | 80.47 | -21.09% |
| Jan-Jun learned, consumed | 10.60 | -0.28 bps | -21.28 bps | 1.61 | -98.45% |
| Jan-Jun constant, consumed | 5.65 | +1.86 bps | -19.14 bps | 13.40 | -87.93% |

The 14,014-parameter `167 -> 64 -> 32 -> 30` MLP was selected on September complete-surface
Huber loss (46.89 versus 47.03 for the larger MLP and 74.48 for ridge). Selection was not
economically aligned: ridge had the least-negative September selected-action mean (-13.17 bps)
and lower regret than the selected MLP (-18.16 bps). Per-episode predictions for all candidates
were not retained, so model-selection stability is formally inconclusive.

The learned model used many actions rather than collapsing to one: maximum action share was 27.47%
in November, 23.44% in December, and 22.51% in the consumed diagnostic. Average holds were
18.82, 18.89, and 16.91 minutes. Timeout shares were 77.20%, 88.28%, and 81.34%; the remaining
exits were low-triggered following-open stops. Dense replay allowed a new decision at the prior
exit candle and verified zero overlap, so shorter holds genuinely raised cadence. They did not
raise gross edge enough to pay fees.

All November and December economic gates failed: returns and mean net were negative at 21 and 31
bps, profit factor was below one, learned total return was worse than its fit-only constant,
drawdown failed 25%, and symbol exposure failed 35%. Count, symbol, and action-diversity gates
passed. AVAX/ADA concentration was still material.

A 20,000-draw paired UTC-day bootstrap confirmed that November 21-bps learned log return was
negative (`[-1.5505,-0.8340]`) and worse than constant (`[-0.7487,-0.2629]` for the difference).
December learned return remained negative (`[-0.3999,-0.1780]`), while its learned-minus-constant
interval crossed zero (`[-0.1998,+0.0967]`). Consumed January-June learned return and its difference
from constant were decisively negative. These are descriptive post-hoc intervals, not new evidence.

## Frozen Design

- Data: complete synchronized ten-pair one-minute panel used by prior OverWiner campaigns.
- Entry/exit: next open; future exit horizons 1-60 minutes.
- Buy event: after centered-window minimum and maximum future gross return at least 40 bps.
- Costs: 21 bps primary, immutable-trade stress at 31 and 41 bps.
- Buy fitting: exactly two epochs per round, maximum five deterministic hard-negative rounds.
- Sell actions: holds `[5,10,15,30,45,60]` × stops `[none,30,60,90,120]` bps.
- Sell targets: full action utility surface from the same low-trigger/following-open simulator used
  by replay.
- Evidence: November and December pre-score gates; January-June 2026 is consumed post-hoc evidence
  and cannot tune the design.

## Evidence

- [ExecPlan](../exec-plans/active/0060-overwiner-after-min-buy-sell-policy.md)
- [Frozen config](../../config/overwiner-after-min-buy-sell.research.yaml)
- [V1 summary](../../labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/summary.json)
- [OOF buy episodes](../../labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/frozen-oof-buy-episodes.csv)
- [Buy rounds](../../labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/buy-rounds.csv)
- [Threshold frontier](../../labs/results/overwiner-after-min-buy-sell/posthoc-20260705-v1/threshold-frontier.csv)
- [V2 summary](../../labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2/summary.json),
  [sell-model comparison](../../labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2/sell-model-selection.csv), and
  [fee scenarios](../../labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2/scenario-summary.csv)
- [V2 uncertainty summary](../../labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2-analysis/summary.json)
  and [paired day bootstrap](../../labs/results/overwiner-after-min-buy-sell/support-adjusted-posthoc-20260705-v2-analysis/paired-day-bootstrap.csv)
- [V2 wrapper](../../scripts/train_overwiner_after_min_policy_v2.py),
  [uncertainty analyzer](../../scripts/analyze_overwiner_after_min_v2_uncertainty.py), and
  [v2 ExecPlan](../exec-plans/active/0061-overwiner-after-min-sell-underpowered-diagnostic.md)
- [Research report](../research/overwiner-after-min-buy-sell-report-2026-07-05.md)
- [Model](../../src/quantbot/ml/overwiner_after_min_policy.py),
  [v1 runner](../../scripts/train_overwiner_after_min_policy.py), and
  [tests](../../tests/unit/test_overwiner_after_min_policy.py)

Commands:

```bash
PYTHONPATH=src .venv/bin/python -m scripts.train_overwiner_after_min_policy --validate-only --workers 4
PYTHONPATH=src .venv/bin/python -m scripts.train_overwiner_after_min_policy --smoke --out /tmp/quantbot-after-min-smoke-acceptance-final-20260705-2135 --workers 4
PYTHONPATH=src .venv/bin/python -m scripts.train_overwiner_after_min_policy --workers 4
PYTHONPATH=src .venv/bin/python -m scripts.train_overwiner_after_min_policy_v2 --workers 4
PYTHONPATH=src .venv/bin/python -m scripts.analyze_overwiner_after_min_v2_uncertainty
```

Verification: 64 focused v1/v2 tests passed. Ruff and strict MyPy passed for all new source files;
the architecture boundary check and secret scan passed. Bandit, import-linter, and pip-audit were
not installed. The sealed v2 result has 16/16 matching artifact hashes, its selection seal matches
the selection manifest, all v2 source hashes match, and all six embedded v1 lineage hashes remain
unchanged.

## Key Cautions

- The centered local minimum cannot be known at decision time. It is a supervised target, not an
  input or runtime entry rule.
- +40 gross bps leaves +19 net bps at the primary cost and becomes -1 bp at 41-bps stress.
- A hindsight-best hold/stop action is not itself predictable. The sell model must beat a
  training-only constant action on later chronological evidence.
- All existing history has already been consumed by other model searches, so even a positive
  January-June diagnostic would not be promotable.

## Next Decision

Reject this centered-min buy plus duration/stop sell policy. V2 completed the requested sell fit
and showed that higher cadence still captures roughly zero gross bps before a 21-bps fee. Do not
tune thresholds, action grids, or models on December or January-June. Keep operational action
`NO_TRADE`; require genuinely prospective evidence and preferably executable microstructure data
for any new campaign.
