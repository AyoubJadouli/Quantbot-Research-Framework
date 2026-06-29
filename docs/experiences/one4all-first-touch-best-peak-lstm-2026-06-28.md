# One4All First-Touch Best-Peak LSTM

Status: active research, not promoted

Last updated: 2026-06-28

## Compact Summary

Built a research-only single One4All LSTM over 10 pairs that directly matches the requested objective: select one pair that is a current 4h min/dip candidate, can sell for at least +30 bps net within the next 4h, and has the highest next-4h future peak among viable pairs. This fixed the earlier unordered-min/max label mismatch and produced win-dominant no-stop profiles, but no tested exit policy became capital-positive. The remaining failure is expectancy: +30 bps wins are too small against timeout tails or stopout frequency, pair-best ranking remains weak, and predicted peak targets are noisy.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Fixed first-touch stop40 / target30 | Latest 3m validation, 12m train | -9808.54 bps | +914.80 bps equal-weight hold | 1939 | 846 / 1093 | Exact first-touch labels; too many stopouts |
| Fixed first-touch stop10 / target30 | Same 3m validation | -9818.99 bps | +914.80 bps equal-weight hold | 2109 | 388 / 1721 | Tight stop makes the label too hard and collapses precision |
| Literal no-stop target30 | Same 3m validation | -8136.11 bps | +914.80 bps equal-weight hold | 839 | 586 / 253 | Wins exceed losses at 69.85%, but worst timeout was -1452.39 bps |
| No-stop accepted stream plus protective stops | Same 3m validation | Best -8136.11 bps | +914.80 bps equal-weight hold | 839+ | 586 / 253 best row | Adding stops reduced tail exposure but created enough stopouts to worsen return |
| Top-confidence stop overlay, best return | Same 3m validation | -677.70 bps | +914.80 bps equal-weight hold | 85 | 66 / 19 | 77.65% win rate, still negative |
| Top-confidence stop overlay, best >=182 fills | Same 3m validation | -1845.96 bps | +914.80 bps equal-weight hold | 186 | 154 / 32 | Meets about 2/day and has 82.80% wins, but average trade stayed negative |
| Predicted-peak exit, best return | Same 3m validation | -201.98 bps | +914.80 bps equal-weight hold | 75 | 44 / 31 | Target uses predicted peak multiplier; closer but too sparse and still negative |
| Predicted-peak exit, best >=182 fills | Same 3m validation | -1141.50 bps | +914.80 bps equal-weight hold | 189 | 113 / 76 | Meets about 2/day and wins exceed losses, but still loses money |

## Evidence

- Trainer/backtester: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- ExecPlan: `docs/exec-plans/active/0024-one4all-first-touch-best-peak.md`
- Stop40 summary: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_stop40_20260628/summary.json`
- Stop10 summary: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_stop10_20260628/summary.json`
- No-stop summary: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/summary.json`
- No-stop accepted candidates: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/accepted_candidates.csv`
- No-stop trades: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/validation_trades.csv`
- First-touch actual rows: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/first_touch_actual_rows.csv`
- Protective stop overlay simulations: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/protective_stop_overlay_simulations.csv`
- Top-confidence stop overlay simulations: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/top_confidence_stop_overlay_simulations_fast.csv`
- Top-confidence predicted-peak exit simulations: `labs/results/one4all_first_touch_best_peak_lstm_12m3m_nostop30_20260628/top_confidence_predicted_peak_exit_simulations.csv`
- Related failed predecessor: `docs/experiences/one4all-false-minmax-lstm-2026-06-28.md`

## Academic Context Checked

- Triple-barrier / first-touch labeling is the right framing because labels must encode target barrier, stop barrier, and time barrier, not unordered extrema: https://arxiv.org/abs/2504.02249 and https://arxiv.org/abs/2411.12753.
- Forecast-to-trade conversion after costs is often the hard part, which matches this run: the model found target-hit rows but exits still lost money: https://arxiv.org/abs/2606.00060.
- High-frequency crypto noise and calibration risk explain why high trade-count thresholds degrade quickly: https://arxiv.org/abs/2306.17095 and https://arxiv.org/abs/1706.04599.
- Treat validation-tuned profiles as research-only because crypto backtests overfit easily: https://arxiv.org/abs/2209.05559.

## Parameters And Assumptions

- Dataset: `data/klines/public_2y_top_halal_5m`
- Split: latest 3 months validation, prior 12 months training.
- Timeframe: 5m candles.
- Symbols: `BNBUSDT`, `BTCUSDT`, `ETHUSDT`, `MEGAUSDT`, `REUSDT`, `SOLUSDT`, `TAOUSDT`, `WLDUSDT`, `XRPUSDT`, `ZECUSDT`.
- Model: one shared 10-pair LSTM, hidden 128, 3 LSTM layers, FFN width 192, 4 FFN layers, dropout 0.25, lookback 96 bars.
- Outputs: per-pair current-min probability, per-pair can-sell30 probability, per-pair future peak prediction, best-pair softmax, market-good probability, best peak prediction.
- Label horizon: next 4h.
- Entry label: pair must be a current 4h min/dip candidate.
- Sell label: pair must hit at least +30 bps net inside 4h before configured stop or timeout.
- Best-pair label: among viable min pairs, choose the highest next-4h future peak.
- Safety/compliance: paper simulator only; no broker-native request or Binance mainnet order path.

## What Worked

- The trainer now implements the user's requested single-model design over all 10 pairs.
- The label is no longer unordered future max/min; it is first-touch target/stop/timeout aligned to the paper simulator.
- The model can abstain and emits one selected pair or no-trade.
- The no-stop target30 run achieved wins greater than losses: 586 wins / 253 losses, 69.85% win rate.
- High-confidence slices can reach very high win rates, including 154 wins / 32 losses over 186 fills.
- Predicted-peak exits reduced the best loss to -201.98 bps in a sparse profile, showing target sizing matters.

## What Failed

- Stop40 and stop10 first-touch training did not find enough true positives; fixed backtests were strongly negative.
- Literal +30 bps no-stop training satisfied the "can sell in 4h" objective but left rare large timeout losses that destroyed capital.
- Protective stops reduced tail risk mechanically but introduced enough stopouts to erase the win-rate edge.
- Best-pair accuracy among market-good validation rows stayed weak: 0.2693 to 0.2873 across full runs.
- Pair future-peak regression stayed noisy with about 92 bps MAE, so predicted-peak exits were not reliable enough.
- No tested profile met both 2+ trades/day and positive return. The best >=182-fill predicted-peak profile still lost -1141.50 bps.

## Decision

Do not promote this model or any threshold profile. Keep the script and artifacts as the correct objective baseline for future work. The root cause has moved from "wrong labels" to "negative expectancy under realistic exits": the model can find many +30 bps target hits, but it cannot yet price the downside tail, target size, and best-pair replacement quality well enough.

## Next Action

- Train direct trade-level expected net bps and downside quantile heads from the executed first-touch path, not only can-sell30 and future peak.
- Calibrate probabilities on a trailing slice before validation, then freeze thresholds for unseen validation.
- Add a loss-tail label for timeout drawdown and a replacement-opportunity label: do not buy if another pair has a better risk-adjusted first-touch peak.
- Require any next run to pass both gates: at least 2 trades/day and positive expectancy after fees, compared to no-trade and equal-weight hold.
