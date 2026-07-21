# ChronosEdge 40 Input/Output Fine-Tuning

Status: calibration candidate found; not deployment-ready

Last updated: 2026-07-01

## Compact Summary

ChronosEdge fine-tuning compared four causal input sets and 972 coarse input/output combinations,
then refined the winning threshold over 51 additional values. A positive April-June calibration
candidate was found, but those months were already exposed by V1 and were used for selection. The
safe model remains `NO_TRADE`; the candidate is saved only for prospective paper evaluation.

## Key Results

| Profile | Period | Return | Trades | >=19 bps wins | Goal win rate | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned candidate | 2026-04 through 2026-06 | +243.85 bps | 14 | 9 | 64.29% | 50 bps |
| Same profile | 2026-03 | -66.15 bps | 10 | 4 | 40.00% | 180.30 bps |
| April slice | 2026-04 | +56.13 bps | 5 | 2 | 40.00% | 44.13 bps |
| May slice | 2026-05 | -0.19 bps | 3 | 2 | 66.67% | 50 bps |
| June slice | 2026-06 | +186.86 bps | 6 | 5 | 83.33% | 14.37 bps |

## Evidence

- Full variant comparison: `labs/results/chronos-edge-40-finetuning/variant-winners.csv`
- Refined summary: `labs/results/chronos-edge-40-finetuning-refined/summary.json`
- Fine threshold grid: `labs/results/chronos-edge-40-finetuning-refined/winner-threshold-fine-grid.csv`
- Monthly results: `labs/results/chronos-edge-40-finetuning-refined/winner-monthly.csv`
- Trades: `labs/results/chronos-edge-40-finetuning-refined/winner-trades.csv`
- Candidate checkpoint: `labs/checkpoints/chronos-edge-40-calibration-candidate.joblib`
- Tuner: `scripts/tune_chronos_edge_40.py`

## Parameters And Assumptions

- Training remained 2025-03-01 through 2026-02-28 with a four-hour end purge.
- Calibration was 2026-04-01 through 2026-06-30; it is not an untouched validation period.
- Winner used all 33 inputs, threshold 0.653, TP cap 80 bps, SL cap 60 bps, and horizon cap 120m.
- Fees remained 20 bps round trip; entry remained next-bar open; collisions remained stop-first.
- Search required at least 10 trades and preserved chronological one-position-at-a-time replay.
- Candidate artifact explicitly sets `deployment_ready=false` and `holdout_available=false`.

## What Worked

- Output constraints removed the loss-heavy 100 bps TP, 80 bps SL, and over-120m predictions.
- Fine threshold calibration improved the coarse +123.88 bps result to +243.85 bps.
- Nine of fourteen trades hit dynamic TP; three timed out and two hit dynamic stops.
- The replay optimization reduced tuning time without changing tested trade semantics.

## What Failed

- The profile lost 66.15 bps in March and depended heavily on June for aggregate profit.
- No-calendar and risk-regime variants remained negative; short-term was positive but weaker.
- BTC produced no selected trades; ten trades were ETH and four were SOL.
- Average net was 17.28 bps, below the requested 19 bps average even though 9 trades exceeded it.
- The 0.003 threshold change materially altered results, indicating selection sensitivity.

## Decision

Keep the candidate for forward paper testing only. Do not replace the V1 threshold-1.0 checkpoint,
call this out-of-sample, or use the calibration return as an expected live return.

## Post-Tuning Robustness Audit

- A deterministic 200,000-resample naive trade bootstrap put the 95% interval for average net
  trade at -1.18 to +34.42 bps. This ignores temporal dependence and selection, so it is optimistic.
- Leave-one-trade-out average net ranged from +14.00 to +22.46 bps; removing the largest trade
  still left +181.94 arithmetic bps before compounding.
- Added round-trip cost stress produced +172.49 bps at +5 bps cost, +101.60 bps at +10 bps, and
  -38.80 bps at +20 bps. The edge is not robust to another 20 bps of friction.
- Thresholds 0.648 through 0.658 remained positive, but return varied from +63.13 to +243.85 bps
  as trade count fell from 18 to 11-14. Use a stability band, not the single peak, in future work.
- Only 11 of 576 coarse profiles with at least 10 trades were positive (1.91%). The median coarse
  profile lost 3,635.42 bps, which is strong evidence of selection risk.

## Next Action

- Freeze the candidate now and collect July-September 2026 without further parameter changes.
- Build V3 as a policy-conditioned competing-risk model with calibrated probabilities, explicit
  timeout return quantiles, and a conservative fee/slippage-adjusted utility lower bound.
- Add CPCV/PBO and deflated performance checks before selecting another profile.
- Promote only if the prospective quarter is fee-positive with controlled drawdown and sufficient
  trades; otherwise reject the pocket as calibration overfit.
