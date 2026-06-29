# ExecPlan 0024: One4All First-Touch Best-Peak LSTM

Status: active, evidence recorded, not promoted

Date: 2026-06-28

## Goal

Replace the loose min/max label experiment with a research-only single-model One4All LSTM that chooses one pair from 10 pairs only when the pair is a current-min/dip candidate and can reach at least +30 bps net within the next 4h. Among viable pairs at a timestamp, the training target is the pair with the highest next-4h future peak.

## Safety Constraints

- Research and paper backtest only. No Binance mainnet order path, credentials, or broker-native order requests.
- The model emits predictions and paper candidates only.
- Unknown data, stale labels, insufficient rows, or model mismatch fail closed by producing no accepted candidates.
- Do not promote unless causal walk-forward validation beats no-trade and hold benchmarks after fees.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: exactly 10 public halal spot pairs present in the candle directory.
- Split: latest 3 months validation, prior 12 months training, 5m timeframe.
- Lookback: 96 bars.
- Label horizon: next 4h.

## Label Definition

- `pair_is_min`: pair is a current 4h dip/min candidate.
- `pair_can_sell_30`: pair is a current-min candidate and the +30 bps net target is reached before the stop or 4h timeout.
- `pair_future_peak_net_bps`: highest possible net bps at the next-4h high.
- `best_pair`: among `pair_can_sell_30` pairs, choose the symbol with the highest `pair_future_peak_net_bps`.
- `market_good`: at least one pair is viable.
- The backtest must use first-touch stop/target semantics that match the training label.

## Checklist

- [x] Add a standalone trainer/backtester with one shared 10-pair model.
- [x] Save validation predictions, accepted candidates, trades, and summary JSON.
- [x] Run compile/smoke.
- [x] Run the 12m train / 3m validation experiment if feasible.
- [x] Update experience memory and strategy ledger with positive or negative results.

## Acceptance Criteria

- A single model consumes all 10-pair OHLCV+indicator windows and outputs one selected pair or no-trade.
- The model can abstain when no pair is expected to reach +30 bps net within 4h.
- The best-pair label is selected by highest next-4h future peak among viable min pairs.
- Summary records label rates, ranking metrics, fills, wins/losses, returns, and artifacts.

## Results

- Script: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- Main no-stop result: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/summary.json`
- Stop40 result: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_stop40_20260628/summary.json`
- Stop10 result: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_stop10_20260628/summary.json`
- Experience memory: `docs/experiences/one4all-first-touch-best-peak-lstm-2026-06-28.md`
- Compile check passed: `python -m py_compile scripts/train_one4all_first_touch_best_peak_lstm.py`

The exact first-touch objective corrected the earlier label/simulator mismatch. However, the model is still not promotable. Stop40 and stop10 versions were strongly negative. The literal no-stop +30 bps version produced wins greater than losses, 586 / 253 over 839 fills, but lost -8136.11 bps because timeout losses were too large. Top-confidence overlays also stayed negative: the best >=182-fill stop-overlay profile was 154 / 32 but -1845.96 bps, and the best >=182-fill predicted-peak profile was 113 / 76 but -1141.50 bps. The next iteration must learn expected net bps and downside tails from the executed first-touch path, not just can-sell30 viability.
