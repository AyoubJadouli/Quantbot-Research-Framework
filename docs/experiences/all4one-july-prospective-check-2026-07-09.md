# All4One Frozen Mandatory-Daily July Check — 2026-07-09

Status: frozen 19-day prospective campaign failed; operational `NO_TRADE`

The least-negative causal candidate from the completed January-March selection campaign was frozen before downloading July data: ten-pair shared extra-trees realized-net ranking, 16:00 UTC decision, four-hour horizon, +100 bps target, and -150 bps stop.

It was retrained only through June 30 and evaluated once on July 1-7, 2026.

| Cost | Return | Fills/days | Wins/losses | Average net |
|---|---:|---:|---:|---:|
| 20 bps | -254.16 bps | 7 / 7 | 1 / 6 | -36.67 bps |
| 31 bps | -329.23 bps | 7 / 7 | 0 / 7 | -47.67 bps |
| 51 bps | -464.46 bps | 7 / 7 | 0 / 7 | -67.67 bps |

Selected symbols were TRX three times, ADA twice, AVAX once, and BTC once. Seven days are too few to estimate stable performance, but they provide no positive forward evidence.

Artifacts:

- [Prospective summary](../../labs/results/all4one-1m-july-prospective-20260709/summary.json)
- [Frozen-check runner](../../scripts/evaluate_all4one_1m_july_prospective.py)
- [31 bps trades](../../labs/results/all4one-1m-july-prospective-20260709/trades_31bps.csv)
- [Extended historical search](all4one-1m-mandatory-extended-search-2026-07-09.md)

Decision: keep collecting unseen days with the specification frozen. Do not tune on these seven outcomes.

## Frozen Extension Through 2026-07-19

On 2026-07-20, the exact July 1 model artifact was loaded by SHA-256
`484d501bd477d8960ce79f722c3e46c39f3ce72330f941117b5c2a06b00f2eae`.  No feature, universe,
decision time, target, stop, model, training cutoff, or fee was changed.  The disjoint July 8--19
segment was evaluated once.

| Cost | Extension return | Fills | Wins/losses | Average net |
|---|---:|---:|---:|---:|
| 20 bps | -225.79 bps | 12 | 4 / 8 | -18.83 bps |
| 31 bps | -354.28 bps | 12 | 3 / 9 | -29.83 bps |
| 51 bps | -583.93 bps | 12 | 2 / 10 | -49.83 bps |

At the primary 31-bps assumption, the two disjoint segments compound to 93.2815 USDT from 100,
or -671.85 bps over 19 mandatory daily cycles.  Only 3 of 19 cycles were positive and mean net was
-36.40 bps/cycle.  The extension remains too short for a stable performance estimate, but it adds
no positive forward evidence and must not be used for retuning.

Extension artifacts:

- `labs/results/all4one-1m-july-prospective-extension-20260720/summary.json`
- `labs/results/all4one-1m-july-prospective-extension-20260720/trades_31bps.csv`
- `scripts/evaluate_all4one_1m_july_prospective.py`

Updated decision: stop model selection on the July campaign.  Preserve the frozen failure as
prospective negative evidence and retain operational `NO_TRADE`.
