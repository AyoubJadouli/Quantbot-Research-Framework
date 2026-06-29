# All4One Deep Learning Data Presentation

Access date: 2026-06-24.

This document records the current best deep-learning architecture choice, input representation, indicators, and first training result for All4One. It is research-only and does not create a Binance mainnet order path.

## Recommended Data Presentation

Use candidate-centered temporal tensors:

- One sample per candidate trade or candidate timestamp.
- Shape: `samples x lookback_bars x channels`.
- For each sample, use the predicted symbol's own indicator sequence over the lookback window.
- Add All4One model outputs as static context channels repeated across the sequence.
- Fit normalization on training folds only.
- Split chronologically. Never scale or tune on future folds.

The first implemented TCN uses already-executed frozen benchmark trades. This is intentionally limited. The next better dataset should include all eligible timestamp-level candidates, including opportunities skipped because another paper position was open.

## Architecture Choice

The first deep-learning architecture is a small Temporal Convolutional Network (TCN):

- Causal 1D convolutions.
- Residual dilated blocks.
- Dilation stack: 1, 2, 4.
- GELU activations.
- Dropout.
- Binary output for SL acceptance.

Reasoning:

- TCNs are strong sequence-modeling baselines and are cheaper to train than attention-heavy models.
- For this project, the sample count is still small, so a large Transformer would be easier to overfit.
- TFT-style architectures are interesting later when the project has a larger candidate dataset and richer known-future covariates.
- LSTM/GRU can be tested later, but the first priority is a small convolutional sequence baseline with transparent fold metrics.

## Indicator Channels

The current TCN uses:

- Multi-horizon returns: 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h.
- Volatility: 1h volatility, 4h volatility, 4h downside volatility.
- Range and risk: 1h ATR, 4h ATR, candle range, candle body, wick structure.
- Dip position: distance to 4h low/high, bars since 4h low, 4h position, drawdown and rebound.
- Momentum/oscillators: RSI 1h/4h, MACD-style 1h-vs-4h spread, EMA trend.
- Mean-reversion context: Bollinger z-score, VWAP distance 1h/4h.
- Cross-sectional state: return ranks, volume rank, position rank, drawdown rank, volatility rank, VWAP rank.
- Market context: market 1h/4h mean return, breadth, median 4h volatility.
- Static model context: All4One buy probability, symbol probability, predicted peak net bps, predicted peak timing, target bps, model score, candidate count.

Recommended next indicators:

- Realized volatility slope and volatility regime bucket.
- Liquidity shock features from quote-volume changes.
- Spread/proxy liquidity if bid/ask data becomes available.
- Candidate opportunity rank versus other symbols at the same timestamp.
- Model disagreement/margin features: best-vs-second symbol probability and predicted peak gap.
- Time features: UTC hour, weekday, and session bucket.
- Prior-fold model error features only when computed from past folds.

## First Training Result

Script:

`scripts/train_all4one_tcn_acceptance.py`

Best run in the first sweep:

```bash
.venv/bin/python scripts/train_all4one_tcn_acceptance.py --epochs 35 --lookback 12 --out labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12
```

Result over comparable folds 2 and 3:

- Baseline return sum: **-3228.23 bps**.
- TCN-filtered return sum: **-1612.25 bps**.
- Improvement: **+1615.98 bps**.
- Baseline fills: **165**.
- Filtered fills: **83**.
- Baseline losses: **87**.
- Filtered losses: **46**.
- Baseline realized loss: **17457.25 bps**.
- Filtered realized loss: **8868.94 bps**.
- Positive filtered folds: **0 / 2**.

Lookback sweep:

| Run | Lookback | Filtered return | Improvement | Fills | Losses | Positive folds |
|---|---:|---:|---:|---:|---:|---:|
| TCN lookback 12 | 1h | -1612.25 bps | +1615.98 bps | 83 | 46 | 0 / 2 |
| TCN lookback 24 | 2h | -2040.39 bps | +1187.84 bps | 93 | 51 | 0 / 2 |
| TCN lookback 48 | 4h | -1688.92 bps | +1539.31 bps | 90 | 49 | 0 / 2 |
| TCN hidden 48 / 60 epochs | 2h | -2198.86 bps | +1029.37 bps | 93 | 49 | 0 / 2 |

Interpretation: the 1h TCN data presentation is the best first DL filter, but it is still negative. It reduces damage but does not create a promotable strategy.

## Decision

Do not promote the TCN. Keep it as the current best deep-learning filter experiment.

The next model-training step should use a broader timestamp-level candidate dataset with backfilling. Filtering only already-executed trades discards the most important behavior: after rejecting a bad trade, the simulator should be allowed to take the next valid opportunity.

## CNN+LSTM Turn-Focused Upgrade

On 2026-06-24, the model input was expanded from a selected-symbol-only tensor to an all-symbol cross-pair tensor. The new input includes every available symbol's sequence features, repeated All4One static context, predicted-symbol identity channels, and a time-position channel.

The label geometry was also tightened:

- Buy candidates: only the exact trailing 4h low or one 5m bar after it, using `min_buy_after_trough_bars=0` and `max_buy_after_trough_bars=1`.
- Sell label: one 5m bar before the future 6h peak, using `sell_before_peak_bars=1`.

Focused fold command:

```bash
.venv/bin/python scripts/test_all4one_walkforward_sl_supervisor.py --folds 3 --skip-plots --model-max-iter 80 --min-buy-after-trough-bars 0 --max-buy-after-trough-bars 1 --sell-before-peak-bars 1 --out labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus
```

Focused baseline result:

- Folds: **3**.
- Positive return folds: **1 / 3**.
- Fills: **176**.
- Wins/losses: **89 / 87**.
- Win rate: **50.57%**.
- Compounded return: **-3198.34 bps**.
- Equal-weight hold: **+1192.77 bps**.
- Return versus hold: **-4391.12 bps**.

Hybrid model:

- Script: `scripts/train_all4one_cnn_lstm_acceptance.py`
- Architecture: 1D CNN with dilations 2 and 4, followed by a unidirectional LSTM and binary acceptance head.
- Purpose: let CNN layers detect local indicator motifs and let the LSTM model their temporal order.
- Input channels in the first turn-focused run: all symbols x sequence features, plus static context and identity channels.

First aggregate CNN+LSTM run:

```bash
.venv/bin/python scripts/train_all4one_cnn_lstm_acceptance.py --frozen-dir labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus --lookback 24 --epochs 45 --conv-channels 48 --lstm-hidden 32
```

Result over comparable folds 2 and 3:

- Baseline return sum: **-2231.90 bps**.
- Filtered return sum: **-719.97 bps**.
- Improvement: **+1511.93 bps**.
- Baseline fills: **116**.
- Filtered fills: **54**.
- Baseline losses: **56**.
- Filtered losses: **26**.
- Baseline realized loss: **11961.30 bps**.
- Filtered realized loss: **5600.29 bps**.
- Positive filtered folds: **0 / 2**.

Best fold-stability variant:

```bash
.venv/bin/python scripts/train_all4one_cnn_lstm_acceptance.py --frozen-dir labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus --lookback 12 --epochs 45 --conv-channels 48 --lstm-hidden 32 --out labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l12
```

Result over comparable folds 2 and 3:

- Filtered return sum: **-1208.81 bps**.
- Improvement: **+1023.09 bps**.
- Positive filtered folds: **1 / 2**.

## CNN+LSTM Lookback Sweep

After the first 2h all-symbol CNN+LSTM run, a wider lookback sweep tested both shorter and longer sequence windows while keeping the same turn-focused fold artifacts, model family, and training budget.

Sweep artifact:

- `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_lookback_sweep.csv`

Best sweep result:

```bash
.venv/bin/python scripts/train_all4one_cnn_lstm_acceptance.py
```

Result over comparable folds 2 and 3:

- Lookback: **9 bars / 45 minutes**.
- Epochs: **45**.
- Conv channels: **48**.
- LSTM hidden: **32**.
- Dropout: **0.20**.
- Learning rate: **0.0012**.
- Input channels: **468**.
- Baseline return sum: **-2231.90 bps**.
- Filtered return sum: **+93.86 bps**.
- Improvement: **+2325.76 bps**.
- Filtered fills: **64**.
- Filtered losses: **28**.
- Filtered realized loss: **5559.35 bps**.
- Positive filtered folds: **1 / 2**.
- Improved folds: **2 / 2**.

Top sweep rows by filtered return:

| Lookback | Filtered return | Improvement | Fills | Losses | Positive folds | Improved folds |
|---:|---:|---:|---:|---:|---:|---:|
| 45m | +93.86 bps | +2325.76 bps | 64 | 28 | 1 / 2 | 2 / 2 |
| 55m | -356.99 bps | +1874.90 bps | 61 | 27 | 1 / 2 | 1 / 2 |
| 50m | -510.81 bps | +1721.08 bps | 51 | 22 | 1 / 2 | 2 / 2 |
| 40m | -617.34 bps | +1614.56 bps | 60 | 28 | 1 / 2 | 2 / 2 |
| 120m | -719.97 bps | +1511.93 bps | 54 | 26 | 0 / 2 | 1 / 2 |

Interpretation: the all-symbol CNN+LSTM input is smarter and more expressive than the selected-symbol-only TCN, and the 45m lookback is now the best sequence window found in this branch. However, the evidence is still too thin for promotion because only one of two comparable folds is positive and the model still filters already-executed candidates rather than allowing backfilled opportunities after rejection.

## Fixed 45m Parameter Verification

The trainer default was pinned to the 45m candidate:

- Default lookback: **9 bars / 45 minutes**.
- Default output: `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09`.
- Default model parameters: **45 epochs**, **48 conv channels**, **32 LSTM hidden**, **0.20 dropout**, **0.0012 learning rate**.

Parameter sweep artifact:

- `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_45m_parameter_sweep.csv`

Top parameter rows:

| Variant | Return | Improvement | Fills | Wins/Losses | Positive folds | Improved folds |
|---|---:|---:|---:|---:|---:|---:|
| 60 epochs | +476.76 bps | +2708.66 bps | 60 | 35 / 25 | 1 / 2 | 2 / 2 |
| 25 epochs | +262.02 bps | +2493.91 bps | 55 | 32 / 23 | 1 / 2 | 2 / 2 |
| Fixed 45m default, 45 epochs | +93.86 bps | +2325.76 bps | 64 | 36 / 28 | 1 / 2 | 2 / 2 |
| 60 epochs, seed 20260626 | -503.93 bps | +1727.97 bps | 51 | 27 / 24 | 1 / 2 | 2 / 2 |
| 60 epochs, larger model | -682.49 bps | +1549.41 bps | 72 | 39 / 33 | 1 / 2 | 2 / 2 |

Verification notes:

- `min_fills` values **5**, **20**, **40**, and **70** selected the same accepted trades for the fixed 45m/45-epoch run.
- The 60-epoch run had the best single-seed return, but seed checks were unstable: one alternate seed returned **-1887.88 bps** and another returned **-503.93 bps**.
- Smaller/larger capacity, lower/higher dropout, and lower/higher learning rate all underperformed the medium **48/32**, **0.20 dropout**, **0.0012 learning rate** setup.

Decision: keep 45m fixed and keep the medium 45-epoch defaults for reproducibility. Treat 60 epochs as an exploratory high-return but unstable variant until it survives more folds and seeds.

## Reproducible Notebooks

The fixed 45m branch has two notebooks:

- `labs/notebooks/all4one_cnn_lstm_45m_research_pipeline.ipynb`: full parameter-first workflow for dataset creation, chronological validation selection, training, testing, and ten-pair visualization.
- `labs/notebooks/all4one_cnn_lstm_45m_visual_audit.ipynb`: lighter fold/date-window visual audit.

Generated visual artifact:

- `labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/notebook_visuals/all10_pairs_fold3_trade_dots.png`

Plot convention: buy entries are blue triangles, winning sell exits are green downward markers, and losing sell exits are red downward markers.

## Two-Stage Failure Blocker

On 2026-06-24, a two-stage rescue filter was tested to address low trade count while improving precision:

1. Stage 1: fixed 45m all-symbol CNN+LSTM buy acceptance score.
2. Stage 2: simple tabular failure model trained to predict likely losing buys from stage-1 scored candidates.

Tested variants:

- Simple logistic stage 1 plus logistic/HGB failure blocker.
- HGB stage 1 plus logistic/HGB failure blocker.
- CNN+LSTM stage 1 plus logistic/HGB failure blocker.

The pure tabular cascades kept more trades but did not improve return. The best validation-tuned result used the fixed CNN+LSTM as stage 1 and an HGB failure detector as stage 2.

Best validation-tuned cascade:

- Summary: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/summary.json`
- Threshold frontier: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_threshold_frontier.csv`
- Fills: **60**.
- Wins/losses: **34 / 26**.
- Win rate: **56.67%**.
- Return: **+195.14 bps**.
- Final paper cash: **101.95 USDT** from 100 USDT.
- Average net: **+5.20 bps**.
- Realized loss: **5091.97 bps**.
- Worst trade: **-280.00 bps**.

Frequency frontier:

| Minimum fills | Best return | Fills | Wins/Losses | Win rate |
|---:|---:|---:|---:|---:|
| 60 | +195.14 bps | 60 | 34 / 26 | 56.67% |
| 64 | +63.42 bps | 64 | 36 / 28 | 56.25% |
| 65 | -218.36 bps | 65 | 36 / 29 | 55.38% |
| 70 | -404.13 bps | 72 | 40 / 32 | 55.56% |

Generated visual audits:

- `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold2_trade_dots.png`
- `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold3_trade_dots.png`

Decision: the second failure model is useful for precision, but the current candidate set does not support both materially higher frequency and higher return. The +195.14 bps result is validation-tuned and must not be promoted.

## High-Win-Rate Frontier

The next test explicitly maximized win rate, including a comparison against the historical high-win-rate reference around 84-86%.

Artifacts:

- CNN+failure high-win-rate frontier: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_frontier.csv`
- Simple-model high-win-rate benchmark: `labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_benchmark/high_winrate_frontier_by_model.csv`
- Nominal 86%+ profile: `labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_86/summary.json`
- Practical high-win-rate profile: `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/summary.json`

Result:

- A nominal profile above 86% exists, but only with **2 trades**, **2 / 0** wins/losses, **100%** win rate, and **+526.76 bps**. This is too sparse to trust.
- The best practical CNN+failure high-win-rate profile produced **24 trades**, **17 / 7** wins/losses, **70.83%** win rate, and **+1203.85 bps**.
- With at least **10** trades, independent simple models reached only **70.00%** win rate.
- With at least **20** trades, the CNN+failure frontier still reached **70.83%**, but independent simple models dropped below **55%**.

Practical high-win-rate plots:

- `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold2_trade_dots.png`
- `labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold3_trade_dots.png`

Decision: the current All4One candidate set does not support a meaningful **86%+** win-rate mode. A 2-trade validation-tuned result can exceed it, but the practical high-win-rate ceiling found so far is about **70.83%**.

## Sources

- Bai, Kolter, and Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling", arXiv:1803.01271: https://arxiv.org/abs/1803.01271
- Lim et al., "Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting", International Journal of Forecasting, 2021: https://doi.org/10.1016/j.ijforecast.2021.03.012
- Zhang, Zohren, and Roberts, "DeepLOB: Deep Convolutional Neural Networks for Limit Order Books", IEEE Transactions on Signal Processing, 2019: https://arxiv.org/abs/1808.03668
- Liu and Tsyvinski, "Risks and Returns of Cryptocurrency", NBER Working Paper 24877, 2018: https://www.nber.org/papers/w24877
