# Regime Rotation Fine-Tune Diagnostic

Status: post-hoc historical candidate found; operational `NO_TRADE`

Last updated: 2026-07-06

## Compact Summary

A bounded post-hoc sweep fine-tuned the monthly regime-rotation selector over consumed official
Binance Spot daily history. The best 31-bps baseline turned 100 USDT into 1,309.79 USDT versus the
canonical 413.01 USDT, with better Calmar, Sharpe, leave-one-month-out equity, and largest-winner
dependence. This is not promotion evidence: the result is selected after observing consumed data,
still allows 100% single-pair target months, and remains `NO_TRADE`.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Fine-tuned best baseline, 31 bps | Oct 2022-Jun 2026 | 100 -> 1,309.79 USDT | Equal-weight hold 100 -> 178.69 USDT | 22 traded months | 10 / 12 months | Post-hoc selected; 17 target-active months; max target weight 100% |
| Canonical guard12 baseline, 31 bps | Same | 100 -> 413.01 USDT | Same | 21 traded months | 8 / 13 months | Frozen historical baseline |
| Fine-tuned cap2 challenger, 31 bps | Same best spec | 100 -> 719.71 USDT | Same | 22 traded months | 11 / 11 months | Lower risk than best baseline but fails to beat it |
| No-trade | Same | 100 -> 100.00 USDT | N/A | 0 | 0 / 0 | Mandatory benchmark |

## Evidence

- ExecPlan: `docs/exec-plans/active/0062-regime-rotation-fine-tune-diagnostic.md`
- Runner: `scripts/fine_tune_regime_rotation.py`
- Summary: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/summary.json`
- Ranked baseline leaderboard: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/ranked-baseline31.csv`
- Full leaderboard: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/leaderboard.csv`
- Skipped specs: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/skipped-specs.csv`
- Best-spec artifacts: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/best-spec-artifacts/`

## Parameters And Assumptions

- Data: official public Binance Spot daily archives, same ten-pair universe as robust rotation.
- Score window: complete months from 2022-10-01 through 2026-07-01 exclusive.
- Costs: 21, 31, and 51 bps round-trip scenarios; primary ranking used 31 bps.
- Sweep: 1,296 requested specs, 864 valid specs, 432 skipped for insufficient closed monthly
  calibration history.
- Ranking: 31-bps `guard12_baseline` ending equity, then Calmar, leave-one-out equity, and drawdown.
- Best spec:
  - calibration windows: 6
  - formation days: `45,60,90,120,180`
  - top-k: `1`
  - market gate bps: `-1000,-500,0,500`
  - selected-symbol formation gate bps: `0,500,1000,2000`
  - drawdown weight: `0.3`
  - loss penalty: `150`
  - low-trade penalty: `250`
  - concentration limit: `0.45`
  - concentration penalty: `2000`
- Safety/compliance: research-only, long-only, fully funded spot simulation. No broker, credential,
  order path, paper authorization, or mainnet path.

## What Worked

- The fine-tuned best historical profile improved 31-bps ending equity by 896.78 USDT over the
  canonical baseline.
- Calmar improved from 0.95 to 2.04 and annualized Sharpe from 0.95 to 1.44.
- Minimum leave-one-traded-month-out equity improved from 158.59 to 502.95 USDT.
- Largest winning month log-gain share fell from 67.48% to 37.21%, reducing dependence on one
  outlier month.
- The 51-bps stress remained positive in the best-spec artifact.

## What Failed

- This is post-hoc tuning on consumed data, so it is not promotion evidence.
- Maximum pair target weight remains 100%; concentration risk is not solved.
- The best baseline still loses 12 of 22 traded months and has the same roughly 48.38% maximum
  drawdown as the canonical baseline.
- The cap2 challenger improves diversification and drawdown but ends at 719.71 USDT, below the
  best baseline, so the artifact decision remains `historical_challenger_rejected`.
- Many 12-month plus 180-day and 18-month calibration specs lacked enough closed pre-score monthly
  history and were skipped.

## No-Future-Leak Audit

Checked on 2026-07-06 after the fine-tune run.

- Replay causality passed: 408 decision rows had zero cases where `max_input_time`,
  `signal_time`, or `calibration_last_known_time` was at or after `execution_time`.
- Hold windows passed: zero rows had `hold_end` at or before `execution_time`.
- Validation bounds passed: zero decisions executed before `2022-10-01` or on/after
  `2026-07-01`; zero non-terminal equity rows existed on/after `2026-07-01`; zero weight rows
  existed after `2026-07-01`.
- Data coverage passed: all 10 symbols had complete daily grids, valid OHLC, identical
  `2021-06-01` first timestamps, identical `2026-07-01` last timestamps, and 1,857 rows each.
- Implementation anchors: monthly snapshots use `signal_index = execution_index - 1`; policy
  calibration history is `snapshots[position - calibration_windows : position]`, excluding the
  current and future month; artifact rows record `calibration_last_known_time` as the last closed
  day of the previous calibration month.

Important distinction: the individual monthly replays are causal, but the fine-tuned parameter set
was selected by ranking 864 valid specs on the same validation interval. This is validation-period
selection, not future leakage inside a candidate replay, and it means the result remains consumed
post-hoc evidence rather than out-of-sample validation.

## Decision

Freeze the fine-tuned best as a post-hoc historical candidate only. Do not authorize paper or live
trading. If studied further, pre-register the exact spec before a new prospective epoch and evaluate
once after the required prospective window.

## Next Action

- Add a prospective lock document for this exact spec if future paper observation is requested.
- Compare the best baseline against a pre-registered 50% cap or top-2 risk variant only on future
  unseen months, not by repairing the consumed interval.
