# All4One Market-Breadth-Blacklist Winning Strategy

Status: validation-tuned research champion, not promoted

Date: 2026-06-27

Chosen keyword: `market-breadth-blacklist`

## Compact Summary

The current best latest-3-month validation result is an All4One ZEC/TAO dynamic-stop policy with a generic bad-regime blocker. It does not hardcode `2026-04-01`; instead it rejects candidate entries when short-term market return and market breadth are both weak. This made the former date-cut clue actionable as a general blacklist condition.

This is still validation-tuned and research-only. It must not be treated as a live trading strategy or a promoted paper-production policy until the blocker thresholds are selected on calibration data and validated on unseen folds.

## Winning Profile

Primary artifact:

- Summary: `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/summary.json`
- Trades: `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/rank_01_trades.csv`
- Candidate source: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/cascade_scored_candidates.csv`
- Runner: `scripts/optimize_all4one_candidate_policy_v2.py`

Dataset and window:

- Candidate validation window: 2026-03-24 02:40 UTC to 2026-06-23 01:40 UTC.
- Executed trade entry window: 2026-03-24 02:55 UTC to 2026-06-22 18:15 UTC.
- Symbols: `ZECUSDT`, `TAOUSDT`.
- Market: Binance Spot research data only.

Entry gates:

- `buy_probability >= 0.75`
- `high_mfe_probability >= 0.62`
- `stop_hit_risk_probability <= 0.70`
- `ret_4h_bps >= -180`
- `predicted_peak_net_bps >= 80`

Generic blacklist condition:

- Reject the candidate when `x_market_ret_1h_mean_bps < -50` and `x_market_breadth_1h < 0.125`.

Exit shape:

- Dynamic stop mode: tighten.
- Target cap: 260 bps net.
- Stop-loss ceiling: 260 bps.
- Minimum dynamic stop: 140 bps.
- Max trades per day: inherited from optimizer config.
- Roundtrip fee assumption: 20 bps in the simulator.

## Validation Result

| Metric | Value |
|---|---:|
| Return | +3828.80 bps |
| Return vs ZEC/TAO equal-weight hold in harness | +424.70 bps |
| Fills | 87 |
| Wins/losses | 60 / 27 |
| Win rate | 68.97% |
| Realized loss | 4498.12 bps |
| Stop exits | 16 |
| Target exits | 52 |
| Timeout exits | 19 |
| Max entry gap | 253.92h |

Comparison:

| Profile | Return | Fills | Wins/losses | Win rate | Decision |
|---|---:|---:|---:|---:|---|
| ZEC/TAO baseline | +3220.56 bps | 94 | 62 / 32 | 65.96% | Beaten |
| April date-cut diagnostic | +3692.31 bps | 84 | 57 / 27 | 67.86% | Beaten by generic blocker |
| Market-breadth-blacklist | +3828.80 bps | 87 | 60 / 27 | 68.97% | Current validation-tuned champion |

## Why This Helped

The earlier April date-cut result showed that the bad trades were not just a bad pair or a single symbol failure. The pre-April slice had weaker short-term market return and weaker market breadth. Simple minimum filters were too blunt because they removed many good trades. The winning blocker is conditional: it only rejects entries when weak 1h market return and weak market breadth happen together.

This makes the strategy closer to the intended behavior:

- Do not blacklist a pair forever.
- Do not hardcode a date.
- Detect a generic bad situation.
- Preserve trades when the market is mixed but not broadly weak.

## Known Risks

- The blocker thresholds were selected on the validation window.
- The policy is concentrated in `ZECUSDT` and `TAOUSDT`.
- The max entry gap is still large at 253.92h.
- The result depends on saved candidate predictions, not a freshly retrained causal run.
- It has not yet survived walk-forward threshold selection.
- It has not yet been tested under stronger fee/slippage stress.

## Calibration Plan

Goal: determine whether `market-breadth-blacklist` is a causal edge or a validation overfit.

### Stage 0: Artifact Freeze

Freeze the current profile as the validation-tuned reference:

- Save exact summary and trade artifacts.
- Record entry gates, blacklist condition, exit shape, fees, and source candidates.
- Do not change the champion row while calibration is running.

Status: started. Artifact audit confirmed the summary and trade count.

### Stage 1: Causal Threshold Calibration

Use prior data only to choose blacklist thresholds, then validate the next unseen block.

Candidate threshold grid:

- `block_market_1h_below_bps`: `-100,-80,-50,-25,0`
- `block_market_breadth_below`: `0.0625,0.125,0.25,0.375`
- Optional 4h condition: `block_market_4h_below_bps`: `-80,-40,0,40`
- Optional symbol condition: `block_symbol_1h_below_bps`: `-180,-120,-80,-50`

Initial fixed gates:

- Keep `buy_probability >= 0.75`.
- Keep `high_mfe_probability >= 0.62`.
- Keep `stop_hit_risk_probability <= 0.70`.
- Keep `ret_4h_bps >= -180`.
- Keep `target_net_bps = 260`.
- Keep `stop_loss_bps = 260`.
- Keep `min_dynamic_stop_bps = 140`.

Selection utility:

```text
score =
  return_bps
  - 0.28 * realized_loss_bps
  - 80 * stop_loss_count
  - 80 * max(0, min_fills - fills)
  - 1500 * max(0, 0.58 - win_rate)
```

### Stage 2: Walk-Forward Test

Split the latest validation history into chronological folds:

- Calibration fold: choose thresholds.
- Validation fold: freeze thresholds and evaluate unseen trades.
- Repeat over multiple folds.

Required outputs:

- Fold-by-fold return.
- Fold-by-fold wins/losses.
- Fold-by-fold realized loss.
- Stop exits and timeout exits.
- Positive fold count.
- Aggregate result.
- Cost-stress result.

### Stage 3: Replacement Quality Test

When a candidate is blocked, test whether the next-best candidate at the same timestamp or day can safely replace it.

Compare:

- Skip blocked candidate entirely.
- Replace with next same-symbol candidate.
- Replace with next cross-symbol candidate.
- Replace only if replacement passes the same blocker.

Reject replacement if it increases realized loss faster than return.

### Stage 4: Cost Stress

Re-run the calibrated policy under:

- 20 bps roundtrip baseline.
- 30 bps roundtrip stress.
- 40 bps roundtrip harsh stress.

The strategy must remain positive at 30 bps to stay a serious candidate.

### Stage 5: Symbol Concentration Check

Evaluate:

- ZEC-only.
- TAO-only.
- ZEC+TAO.
- ZEC+TAO with one-symbol dropout calibration.

The blocker is stronger if it works as a condition, not only as an accidental ZEC/TAO slice.

## Promotion Criteria

This profile can become a stronger research champion only if:

- Thresholds are chosen before each validation fold.
- Aggregate after-fee return stays positive.
- It beats the ZEC/TAO baseline and no-trade.
- It does not depend only on hold underperformance.
- It has at least 50 validation fills or a clear sparse-mode justification.
- It reduces stops or realized loss versus the unblocked baseline.
- It survives 30 bps roundtrip fee stress.
- It is fully documented in `docs/experiences/strategy-research-results.md`.

## Current Decision

Continue, but do not promote. The next action is to implement or adapt a causal calibration runner for saved All4One candidate policies and run the Stage 1 threshold calibration.

## Previous-Window Validation Attempt

Date run: 2026-06-27

User request: validate the strategy on the 3 months immediately before the current latest-3-month validation window, while training on the 1 year before that validation window.

Implementation:

- Created a filtered candle snapshot ending at `2026-03-24T00:15:00Z`.
- Snapshot path: `labs/data/all4one_prev3m_train1y_snapshot_20260324_0015`.
- Two newer symbols, `MEGAUSDT` and `REUSDT`, had no rows before the cutoff, so the fresh run used 8 available symbols instead of the latest-window 10-symbol universe.
- Trained the sequence model with `train_months=12`, `validation_months=3`, `calibration_months=0`.
- Trained fresh outcome heads and fresh dynamic-stop model on the same previous-window split.
- Built a ZEC/TAO cascade with the same 4h symbol momentum filter.
- Applied the fixed `market-breadth-blacklist` policy without retuning thresholds.

Split:

- LSTM train start: `2024-12-22T10:45:00+00:00`.
- LSTM validation start: `2025-12-22T16:45:00+00:00`.
- LSTM validation end: `2026-03-24T00:15:00+00:00`.

Artifacts:

- LSTM: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/lstm_fast_focal/summary.json`
- Outcome targets: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/outcome_targets/summary.json`
- Dynamic stop: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/dynamic_stop/summary.json`
- Cascade: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/cascade_zec_tao_sym4h_m150/summary.json`
- No-blocker comparable policy: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/no_blocker_fixed_policy_comparable/summary.json`
- Fixed blocker policy: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/market_breadth_blacklist_fixed_policy/summary.json`

Model diagnostics:

- LSTM buy AUC: 0.9353.
- LSTM market-confidence AUC: 0.9358.
- LSTM pair-max mean AUC: 0.9708.
- LSTM pair-blacklist mean AUC: 0.9811.
- Best outcome classifier: `high_mfe`, ROC AUC 0.7104.
- Dynamic stop `stop_260_auc`: 0.6883.

Comparable policy results:

| Policy | Return | Hold comparison | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| No blocker | -1622.72 bps | -495.90 bps vs ZEC/TAO hold | 59 | 23 / 36 | 38.98% | 5610.58 bps | 35 |
| Fixed `market-breadth-blacklist` blocker | -1426.11 bps | -299.28 bps vs ZEC/TAO hold | 31 | 10 / 21 | 32.26% | 3210.58 bps | 20 |

Decision:

- The fixed winning blocker did not validate on the previous 3-month window.
- It reduced trade count, realized loss, and stop exits, but the remaining selected trades were still negative and underperformed ZEC/TAO hold.
- This result argues that the latest-window champion is regime-specific and must not be promoted.
- Next calibration should search for prior-window blocker thresholds on calibration data only, but the fixed `-50 / 0.125` blocker is not a robust universal rule.
