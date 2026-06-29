# All4One DL Cascade And Megamesh Summary

Date: 2026-06-25

Status: research / paper validation only. No result in this document is a live-trading approval.

## Summary

The best latest-3-month validation result came from the All4One DL cascade, not standalone Megamesh.

Current best validation-tuned pocket:

- Strategy: ZEC+TAO All4One DL cascade with dynamic stop tighten and 4h symbol momentum filter.
- Symbols: `ZECUSDT`, `TAOUSDT`.
- Entry gates:
  - `buy_probability >= 0.75`
  - `high_mfe_probability >= 0.62`
  - `stop_hit_risk_probability <= 0.70`
  - `ret_4h_bps >= -150`
- Dynamic stop mode: `tighten`.
- Dynamic stop floor: `140 bps`.
- Latest-3-month return: `+3220.56 bps`.
- Equal-weight hold comparison: `+2305.76 bps`.
- Fills: `94`.
- Wins / losses: `62 / 32`.
- Win rate: `65.96%`.
- Realized loss: `5298.12 bps`.
- Stop exits: `21`.

Primary artifact:

- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`
- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/grid_b0.75_m0.62_s0.70_trades.csv`

## Data Split

Local candle coverage:

- Start: `2024-06-23 07:50:00+00:00`
- End: `2026-06-23 07:45:00+00:00`
- Symbols: 10
- Rows: 1,698,800

Because the latest 3 months are reserved for validation, the clean pre-validation training span is about 21 months, not a full 24 months.

## Main Models

### Outcome Heads

Fresh long-window outcome models were trained on available pre-validation history and tested on the latest 3 months.

Best outcome evidence:

- `stop_hit_risk` ROC AUC: `0.8130`
- `stop_hit_risk` average precision: `0.4863`
- `future_realized_vol_bps` regression correlation: `0.8304`

Artifact:

- `labs/results/all4one_outcome_targets_train21m_last3m_20260625/summary.json`

### Multi-Pair LSTM Buy / Pair Ranker

Fast long-window LSTM was trained on the same 21m/3m split after a larger 5-epoch run proved too slow interactively.

Metrics:

- Buy AUC: `0.5686`
- Best threshold: `0.80`
- Buy precision at best threshold: `45.11%`
- Symbol accuracy on selected true buys: `43.11%`

Artifact:

- `labs/results/all4one_multipair_lstm_best_min_train21m_last3m_fast_focal_v1_20260625/summary.json`

### Dynamic Stop LSTM

A dedicated dynamic-stop LSTM was trained on permissive dip/loss situations to predict stop probabilities at several adverse-excursion levels and future trough severity.

Validation metrics:

- `stop_140_auc`: `0.7225`
- `stop_180_auc`: `0.7421`
- `stop_220_auc`: `0.7665`
- `stop_260_auc`: `0.7879`
- Trough correlation: `0.4175`
- Trough MAE: `122.51 bps`

Artifacts:

- `scripts/train_all4one_dynamic_stop_lstm.py`
- `labs/results/all4one_dynamic_stop_lstm_train21m_last3m_fast_v1_20260625/summary.json`
- `labs/results/all4one_dynamic_stop_lstm_train21m_last3m_fast_v1_20260625/validation_dynamic_stop_predictions.csv`

## Cascade Progression

### Baseline Long-Window Cascade

Rules:

- `buy >= 0.75`
- `high_mfe >= 0.65`
- `stop_hit_risk <= 0.70`

Result:

- Return: `+1698.84 bps`
- Vs hold: `+784.04 bps`
- Fills: `120`
- Wins / losses: `75 / 45`
- Win rate: `62.50%`
- Realized loss: `8563.07 bps`
- Stop exits: `25`

Artifact:

- `labs/results/all4one_dl_cascade_train21m_last3m_fast_v1_20260625/summary.json`

### Dynamic Stop Tighten

Dynamic stop tighten improved max return.

- Return: `+2371.25 bps`
- Vs hold: `+1456.45 bps`
- Fills: `133`
- Wins / losses: `79 / 54`
- Win rate: `59.40%`
- Realized loss: `8658.87 bps`
- Stop exits: `41`

Artifact:

- `labs/results/all4one_dl_cascade_dynamic_stop_tighten_v1_20260625/summary.json`

### Dynamic Stop Skip

Dynamic stop skip was more capital-preserving.

- Return: `+1786.49 bps`
- Vs hold: `+871.69 bps`
- Fills: `55`
- Wins / losses: `37 / 18`
- Win rate: `67.27%`
- Realized loss: `3359.57 bps`
- Stop exits: `9`

Artifact:

- `labs/results/all4one_dl_cascade_dynamic_stop_skip_v1_20260625/summary.json`

## Loss Diagnosis

The original cascade loss problem was mostly full stop hits.

For the baseline long-window cascade:

- Losing trade damage: `-8563.07 bps`
- Full stop damage: `25 x -280 bps = -7000 bps`
- Timeout losses: about `-1042.22 bps`
- Target-hit gains: about `+9802.44 bps`

Winner/loser probabilities were too similar:

- Winner average stop probability: `0.6483`
- Loser average stop probability: `0.6484`
- Winner average MFE probability: `0.6875`
- Loser average MFE probability: `0.6871`

This justified the dedicated dynamic-stop model and later symbol/regime filtering.

## Symbol Specialization

Symbol attribution showed that performance was strongly symbol-dependent.

Dynamic-tighten broad-symbol result:

- `ZECUSDT`: positive
- `TAOUSDT`: slightly positive after refinement
- `WLDUSDT`: hurt return under tighten
- `SOLUSDT`: consistently poor

Key symbol-filtered runs:

### ZEC Only

- Return: `+2635.89 bps`
- Vs hold: `+1721.09 bps`
- Fills: `91`
- Wins / losses: `59 / 32`
- Win rate: `64.84%`
- Realized loss: `5697.56 bps`

Artifact:

- `labs/results/all4one_cascade_symbol_zec_tighten_v1_20260625/summary.json`

### ZEC + TAO

Coarse:

- Return: `+2767.69 bps`
- Vs hold: `+1852.89 bps`
- Fills: `112`
- Wins / losses: `69 / 43`

Refined:

- Return: `+3052.33 bps`
- Vs hold: `+2137.53 bps`
- Fills: `139`
- Wins / losses: `85 / 54`
- Win rate: `61.15%`
- Realized loss: `8367.92 bps`

Artifacts:

- `labs/results/all4one_cascade_symbol_zec_tao_tighten_v1_20260625/summary.json`
- `labs/results/all4one_cascade_symbol_zec_tao_tighten_refine_v1_20260625/summary.json`

## Regime And Momentum Filters

Several filters were tested on top of the ZEC+TAO refined pocket.

### Filters That Did Not Improve Max Return

Market-wide filters reduced risk but also reduced total return:

- `x_market_ret_1h_mean_bps >= -50`
- `x_market_breadth_1h >= 0.25`

Symbol 1h momentum also hurt return:

- `ret_1h_bps >= -100`

### Winning Filter

The useful filter was symbol 4h momentum:

- `ret_4h_bps >= -150`

Result:

- Return: `+3220.56 bps`
- Vs hold: `+2305.76 bps`
- Fills: `94`
- Wins / losses: `62 / 32`
- Win rate: `65.96%`
- Realized loss: `5298.12 bps`
- Stop exits: `21`

Neighboring cutoffs:

- `ret_4h >= -200`: `+2636.14 bps`
- `ret_4h >= -150`: `+3220.56 bps`
- `ret_4h >= -125`: `+2412.34 bps`
- `ret_4h >= -100`: `+1376.22 bps`

Artifacts:

- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`
- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/grid_b0.75_m0.62_s0.70_trades.csv`

## Megamesh

Megamesh was implemented as a 50-minute cross-pair-min / pair-max research strategy.

Design:

- 50-minute cross-pair minimum window.
- 50-minute future max detection per pair.
- Same 10-pair wide OHLCV+indicator input family.
- One all-pair LSTM model.
- One lightweight LSTM per pair.
- Blended all-pair and per-pair probabilities.
- Dynamic stop layer added.

Script:

- `scripts/train_megamesh.py`

### Standalone Megamesh Failed

Permissive 50m run:

- Best threshold: `0.80`
- Fills: `1353`
- Wins / losses: `551 / 802`
- Return: `-9079.82 bps`

Strict 50m run:

- Best threshold: `0.95`
- Fills: `51`
- Wins / losses: `26 / 25`
- Return: `-871.76 bps`

The main failure was timeout churn, not stop loss.

At strict threshold `0.95`:

- Timeout exits: `34`
- Target hits: `13`
- Stop losses: `4`

### Longer Megamesh Windows Also Failed

2h no-move:

- Fills: `192`
- Wins / losses: `65 / 127`
- Return: `-2341.89 bps`

4h soft no-move:

- Fills: `90`
- Wins / losses: `33 / 57`
- Return: `-1700.65 bps`

Conclusion: Megamesh has some predictive signal but is not a working standalone strategy. The target/exit design produces too many no-move or timeout trades.

### Megamesh As Confirmation

Megamesh was also tested as an entry confirmation filter for the stronger cascade.

Result:

- It did not improve the best cascade.
- The best profile remained the no-Megamesh baseline.
- Some filtered profiles reduced risk or had high tiny-sample win rates, but they did not beat the main return.

Artifacts:

- `labs/results/all4one_cascade_megamesh50_confirm_tighten_v1_20260625/summary.json`
- `labs/results/all4one_cascade_megamesh50_confirm_skip_v1_20260625/summary.json`

## Current Decision

Do not promote any strategy to live trading. This project remains research / paper-only.

The current best validation-tuned research profile is:

- ZEC+TAO dynamic-tighten cascade with 4h symbol momentum filter.
- Return: `+3220.56 bps`.
- Fills: `94`.
- Win rate: `65.96%`.

However, it is:

- Validation-tuned.
- Symbol-concentrated.
- Dependent on ZEC/TAO behavior in the latest 3 months.

## Required Next Validation

Before treating this as a durable champion:

1. Freeze thresholds:
   - `buy>=0.75`
   - `high_mfe>=0.62`
   - `stop_hit_risk<=0.70`
   - `ret_4h_bps>=-150`
   - symbols `ZECUSDT,TAOUSDT`
   - dynamic stop tighten with 140 bps floor

2. Run walk-forward validation with fixed thresholds.

3. Run symbol holdout:
   - ZEC only
   - TAO only
   - ZEC+TAO
   - exclude ZEC

4. Report:
   - fold returns
   - win/loss counts
   - realized loss
   - stop exits
   - timeout exits
   - return versus equal-weight hold

5. Promote only if multiple folds stay positive and the edge is not solely a single-symbol regime artifact.
