# ExecPlan 0025: One4All After-Min First-Touch LSTM

Status: active, evidence recorded, not promoted

Date: 2026-06-28

## Goal

Refine the single-model One4All first-touch experiment so it does not buy the exact min signal. The model should choose one pair from 10 pairs only after the recent 4h low has already occurred, while the pair can still reach at least +30 bps net within the next 4h.

## Safety Constraints

- Research and paper backtest only. No Binance mainnet order path, credentials, or broker-native order requests.
- The model emits predictions, accepted paper candidates, and simulated paper trades only.
- Unknown data, stale labels, insufficient rows, or model mismatch fail closed by producing no accepted candidates.
- Do not promote unless causal walk-forward validation beats no-trade and hold benchmarks after fees.

## Dataset And Split

- Dataset: `data/klines/public_2y_top_halal_5m`
- Symbols: exactly 10 public halal spot pairs present in the candle directory.
- Split: latest 3 months validation, prior 12 months training, 5m timeframe.
- Lookback: 96 bars.
- Label horizon: next 4h.

## Label Definition

- `pair_after_min`: pair is no longer the exact 4h low bar; `bars_since_low_4h >= 1`, bounded by the configured max-after-min bars and still near the 4h low.
- `pair_can_sell_30`: pair is an after-min candidate and the +30 bps net target is reached within the next 4h under the configured first-touch path.
- `pair_future_peak_net_bps`: highest possible net bps at the next-4h high from the after-min entry bar.
- `best_pair`: among `pair_can_sell_30` pairs, choose the symbol with the highest `pair_future_peak_net_bps`.
- `market_good`: at least one pair is viable.

## Checklist

- [x] Add explicit after-min label support to the first-touch trainer.
- [x] Save after-min candidate diagnostics, validation predictions, trades, and summary JSON.
- [x] Run compile/smoke.
- [x] Run a 12m train / 3m validation after-min experiment if feasible.
- [x] Update experience memory and strategy ledger with positive or negative results.

## Acceptance Criteria

- A single model consumes all 10-pair OHLCV+indicator windows and outputs one selected pair or no-trade.
- Exact low bars are excluded from the entry label by default.
- The model can abstain when no after-min pair is expected to reach +30 bps net within 4h.
- Summary records after-min label rates, ranking metrics, fills, wins/losses, returns, and artifacts.

## Results

- Script: `scripts/train_one4all_first_touch_best_peak_lstm.py`
- Smoke summary: `labs/results/one4all_after_min_first_touch_smoke_20260628/summary.json`
- No-stop after-min summary: `labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628/summary.json`
- Stop120 after-min summary: `labs/results/one4all_after_min_first_touch_12m3m_stop120_20260628/summary.json`
- Top-confidence simulations: `labs/results/one4all_after_min_first_touch_12m3m_nostop30_20260628/after_min_top_confidence_exit_simulations.csv`
- Experience memory: `docs/experiences/one4all-after-min-first-touch-lstm-2026-06-28.md`
- Compile check passed: `python -m py_compile scripts/train_one4all_first_touch_best_peak_lstm.py`

The after-min formulation excludes exact-low entries and is closer to the requested trade event. It increased trade count and raw win dominance: no-stop target30 produced 1232 fills with 902 wins / 330 losses, a 73.21% win rate. It still lost -8985.09 bps because timeout tails were too large. A stop120 first-touch label/backtest produced 1549 fills with 1012 wins / 537 losses, but lost -9735.07 bps because 436 stop losses at -140 bps net overwhelmed +30 bps wins. A top-confidence exit scan did not find a positive profile; the best sparse row was -103.24 bps over 29 fills, and the best >=182-fill row was -2179.26 bps over 223 fills. The next iteration must learn downside tail and expected-net outcomes, not only after-min +30 bps viability.
