# All4One 1m Mandatory-Daily Fixed-Time Campaign — 2026-07-08

Status: rejected; research-only mandatory paper action

Thirty-two fixed-time policies were evaluated: eight UTC decision hours and four target/stop/horizon variants. Models were retrained only on the selected decision hour, with March 2026 validation selecting the policy at 31 bps.

The selected policy was 20:00 UTC with target-first `+50 / -100 bps` over a 60-minute horizon. On the untouched April-June 2026 holdout it produced:

| Cost | Return | Fills / trade days | Win rate |
|---|---:|---:|---:|
| 20 bps | -1657.50 bps | 91 / 91 | 35.16% |
| 31 bps | -2454.08 bps | 91 / 91 | 25.27% |
| 51 bps | -3714.42 bps | 91 / 91 | 0.00% |

The daily-action requirement was met, but profitability failed. The economic-label and inverse-ranking follow-up also failed. The campaign remains paper-only and does not change the operational safety state.

Artifacts:

- [Campaign summary](../../labs/results/all4one-1m-mandatory-daily-fixed-time-20260708/summary.json)
- [Campaign runner](../../scripts/optimize_all4one_1m_mandatory_daily.py)
- [Economic-label follow-up](../../labs/results/all4one-1m-mandatory-economic-label-20260708/summary.json)
- [Full refinement audit](all4one-1m-refinement-audit-2026-07-08.md)
