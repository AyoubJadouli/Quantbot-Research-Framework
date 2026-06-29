# ExecPlan 0018 Market-Breadth-Blacklist Calibration

Objective: test whether the All4One `market-breadth-blacklist` validation champion remains profitable when blacklist thresholds are selected causally on calibration data and then frozen for unseen validation folds.

Status: active

Started: 2026-06-27

## Safety Boundary

- Research and paper simulation only.
- No Binance mainnet order path.
- No credential examples.
- No broker-native order requests.
- Strategies may emit only research candidates or `SignalProposal`-style proposals.
- Unknown data, stale screening, missing artifacts, or model mismatch fail closed.

## Reference Strategy

Primary document:

- `docs/research/all4one-market-breadth-blacklist-winning-strategy-2026-06-27.md`

Reference artifacts:

- `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/summary.json`
- `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/rank_01_trades.csv`
- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/cascade_scored_candidates.csv`

Reference result:

- Return: +3828.80 bps.
- Fills: 87.
- Wins/losses: 60 / 27.
- Win rate: 68.97%.
- Realized loss: 4498.12 bps.
- Stops: 16.

## Work Plan

1. Freeze and document the validation-tuned reference profile.
2. Add a causal calibration runner or mode for saved All4One candidate policies.
3. Calibrate blocker thresholds on prior chronological slices only.
4. Validate frozen thresholds on the next unseen slice.
5. Compare against the unblocked ZEC/TAO baseline and April date-cut diagnostic.
6. Run 30 bps and 40 bps fee stress.
7. Test replacement behavior for blocked candidates.
8. Test symbol concentration with ZEC-only, TAO-only, and dropout checks.
9. Update the research document and experience memory after each run.

## Calibration Grid

Initial blocker thresholds:

- `block_market_1h_below_bps`: `-100,-80,-50,-25,0`
- `block_market_breadth_below`: `0.0625,0.125,0.25,0.375`
- `block_market_4h_below_bps`: disabled first, then `-80,-40,0,40`
- `block_symbol_1h_below_bps`: disabled first, then `-180,-120,-80,-50`

Fixed initial entry and exit shape:

- `buy_probability >= 0.75`
- `high_mfe_probability >= 0.62`
- `stop_hit_risk_probability <= 0.70`
- `ret_4h_bps >= -180`
- `predicted_peak_net_bps >= 80`
- Target: 260 bps.
- Stop: 260 bps.
- Minimum dynamic stop: 140 bps.

## Acceptance Criteria

- The calibration runner writes `summary.json`, fold results, policy frontier, and selected trades.
- Thresholds are selected only from prior calibration folds.
- Aggregate unseen validation return is positive after fees.
- Result beats the unblocked ZEC/TAO baseline on at least one of return, realized loss, or stop count without collapsing trade count.
- At least one cost-stress pass at 30 bps remains positive.
- Docs and experience memory are updated before finalizing.

## Evidence Log

### 2026-06-27 Plan Started

Created strategy document:

- `docs/research/all4one-market-breadth-blacklist-winning-strategy-2026-06-27.md`

Artifact audit:

- Candidate rows: 11,057.
- Candidate range: 2026-03-24 02:40 UTC to 2026-06-23 01:40 UTC.
- Trade rows: 87.
- Trade entry range: 2026-03-24 02:55 UTC to 2026-06-22 18:15 UTC.
- Symbols: `TAOUSDT`, `ZECUSDT`.
- Exit counts: 52 targets, 19 timeouts, 16 stops.

Verification:

```bash
.venv/bin/python -m py_compile scripts/optimize_all4one_candidate_policy_v2.py
```

Next step: implement or adapt a causal calibration runner for saved All4One candidate policies.

### 2026-06-27 Previous 3-Month Validation Attempt

Request tested: train on the 1 year before the previous 3-month validation window, then validate on the 3 months immediately before the current latest-3-month champion window.

Setup:

- Candle snapshot: `labs/data/all4one_prev3m_train1y_snapshot_20260324_0015`
- Cutoff: `2026-03-24T00:15:00Z`
- LSTM train window: `2024-12-22T10:45:00Z` to `2025-12-22T16:45:00Z`
- LSTM validation window: `2025-12-22T16:45:00Z` to `2026-03-24T00:15:00Z`
- Available symbols: 8, because `MEGAUSDT` and `REUSDT` had no rows before the cutoff.

Artifacts:

- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/lstm_fast_focal/summary.json`
- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/outcome_targets/summary.json`
- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/dynamic_stop/summary.json`
- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/cascade_zec_tao_sym4h_m150/summary.json`
- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/no_blocker_fixed_policy_comparable/summary.json`
- `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/market_breadth_blacklist_fixed_policy/summary.json`

Results:

| Policy | Return bps | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|
| No blocker | -1622.72 | 59 | 23 / 36 | 38.98% | 5610.58 | 35 |
| Fixed `market-breadth-blacklist` blocker | -1426.11 | 31 | 10 / 21 | 32.26% | 3210.58 | 20 |

Interpretation:

- The blocker reduced realized loss and stops, but did not make the strategy profitable.
- The fixed latest-window blocker failed this previous-window validation.
- Do not promote the strategy.
- Next work should test causal threshold selection, not fixed threshold reuse.
