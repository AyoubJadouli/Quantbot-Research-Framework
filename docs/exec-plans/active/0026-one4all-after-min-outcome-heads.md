# ExecPlan 0026: One4All After-Min Outcome Heads

Status: active, evidence recorded, not promoted

Date: 2026-06-28

## Goal

Continue the after-min single-model One4All experiment by adding direct trade-outcome heads. The model should still choose one pair from 10 pairs after the recent low, but selection must account for expected realized net bps and downside-tail risk, not only after-min +30 bps viability.

## Safety Constraints

- Research and paper backtest only. No Binance mainnet order path, credentials, or broker-native order requests.
- Strategies emit predictions, accepted candidates, and paper trades only.
- Unknown data, stale labels, insufficient rows, or model mismatch fail closed by producing no accepted candidates.
- Do not promote unless causal walk-forward validation beats no-trade and hold benchmarks after fees.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: exactly 10 public halal spot pairs present in the candle directory.
- Split: latest 3 months validation, prior 12 months training, 5m timeframe.
- Lookback: 96 bars.
- Label horizon: next 4h.

## Label Definition

- `pair_after_min`: pair is after the 4h low, not the exact low bar.
- `pair_can_sell_30`: pair is after-min and reaches +30 bps net in the next 4h.
- `pair_expected_net_bps`: realized first-touch net bps under the configured target/stop/timeout path from that entry bar.
- `pair_tail_loss`: after-min entry whose realized first-touch net bps is at or below the configured loss-tail threshold.
- `best_pair`: among can-sell30 pairs, choose highest future peak; selection score additionally penalizes predicted downside tail and low expected net.

## Checklist

- [x] Add expected-net and tail-loss heads to the shared LSTM.
- [x] Add acceptance gates for minimum predicted expected net and maximum predicted tail probability.
- [x] Run compile/smoke.
- [x] Run 12m train / 3m validation experiment.
- [x] Record evidence in experience memory and strategy ledger.

## Acceptance Criteria

- A single model consumes all 10-pair OHLCV+indicator windows and outputs one selected pair or no-trade.
- Selection can reject candidates that are after-min and can hit +30 bps but have poor predicted net or high tail risk.
- Summary records expected-net and tail metrics, fills, wins/losses, returns, and artifacts.

## Results

- Script: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- Smoke summary: `labs/results/one4all_after_min_outcome_heads_smoke_20260628/summary.json`
- No-stop outcome-head summary: `labs/results/one4all_after_min_outcome_heads_12m3m_nostop30_20260628/summary.json`
- No-stop outcome-head sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_nostop30_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Risk-strong summary: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/summary.json`
- Risk-strong sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Stop120 risk-strong summary: `labs/results/one4all_after_min_outcome_heads_12m3m_stop120_riskstrong_20260628/summary.json`
- Stop120 risk-strong sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_stop120_riskstrong_20260628/outcome_head_top_confidence_exit_simulations.csv`
- Experience memory: `docs/experiences/one4all-after-min-outcome-heads-lstm-2026-06-28.md`
- Compile check passed: `python -m py_compile scripts/train_one4all_first_touch_best_peak_lstm.py`

Outcome heads found the first positive after-min pocket in this line of research. The best profile is the risk-strong model ranked by selected-pair score, top 200 candidates, stop120, predicted-peak target multiplier 1.0: 63 fills, 33 wins / 30 losses, +1478.30 bps. However, every 2+/day style profile remained negative. The least-bad >=182-fill row was risk-strong top 800, stop120, predicted-peak multiplier 0.65: 225 fills, 111 wins / 114 losses, -1197.52 bps. Do not promote; next step is causal calibration and loss-quantile / distributional net-bps heads.
