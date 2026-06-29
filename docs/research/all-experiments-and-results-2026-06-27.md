# Quantbot Strategy Experiments And Results

Date: 2026-06-27

Status: research and paper backtesting only. Nothing in this document is a live-trading approval, an income claim, or a Binance mainnet order path.

## Executive Summary

This file consolidates the strategy experiments run so far for the Binance Spot research MVP, including the All4One / One4All model family, cascade filters, dynamic stops, Megamesh, hard 24h coverage, EV policy tests, bad-trade analysis, blacklist heads, and training-period selection.

The main conclusion is conservative:

- There are many positive validation pockets, but most are validation-tuned and not promotable.
- Causal validation is the deciding rule. A model, threshold, symbol league, or training period is not "best" unless it was selected before the validation block it is judged on.
- The newest causal One4All history-window screen did not find a positive aggregate strategy after fees. It selected 12 months as the least-bad training window, while rejecting 60 months as a hard bad-history condition.
- The strongest validation-tuned ROI artifact remains the ZEC+TAO All4One DL cascade with dynamic stop tightening and 4h symbol momentum, but it is not promoted because it is symbol-concentrated and validation-tuned.
- The strongest practical One4All blacklist trade sweep is positive, but it still used validation-selected gates and symbol exclusions, so it needs causal/staged validation.
- Bad pair conditions should be learned generically with blacklist/risk heads. Hardcoding ADAUSDT, ETHUSDT, BTCUSDT, XRPUSDT, WLDUSDT, ZECUSDT, TAOUSDT, or any other pair is only a diagnostic, not a final fix.

All reported trade returns and win rates should be read as after the configured paper-simulator fee assumptions when the simulator was used. The latest causal history-window run used `roundtrip_fee_bps=20`.

## Policy And Safety Context

The project policy is capital-preserving, halal-policy-aware, and research-only unless an explicit future safety review changes that.

Important constraints:

- No Binance mainnet order path.
- No credential example or command capable of submitting mainnet orders.
- Strategies emit only research predictions or `SignalProposal`-style candidates.
- Unknown data, stale screening, unreconciled paper state, expired screening, or model mismatch must fail closed.
- LLM code is shadow-only and receives sanitized summaries.
- This project does not issue a fatwa. It supports configurable compliance positions and defaults to research-only/no orders.

Rejected broad approaches from the feasibility review:

- Micro-scalping.
- Passive market making.
- Triangular arbitrage.
- Deep order-book first strategies.
- Reinforcement-learning market making.
- LLM-directed trading.
- Blind grid, martingale, or averaging-down recovery logic.

## Main Data Universes

### Two-Year Top-Halal Universe

Used for several blacklist and trade-sweep experiments.

Key artifact:

- `data/klines/public_2y_top_halal_5m`

The screening is mechanical and not a scholarly ruling.

### Five-Year Volume Universe

Used for the newer All4One / One4All long-history experiments.

Symbols:

`ADAUSDT`, `AVAXUSDT`, `BNBUSDT`, `BTCUSDT`, `DOGEUSDT`, `ETHUSDT`, `SHIBUSDT`, `SOLUSDT`, `TRXUSDT`, `XRPUSDT`

Coverage:

- Five-minute candles.
- 525,794 rows per pair.
- Approximate range: 2021-06-26 to 2026-06-26.

Primary artifacts:

- `data/klines/public_5y_top_halal_volume_5m`
- `labs/results/all4one_5y_volume/halal_top10_5y_volume_5m.json`
- `labs/results/all4one_5y_volume/candle_coverage_audit.json`

The screening is mechanical and marked `needs_scholar_review`; it is not a halal ruling.

## Strategy Families Tested

### Early Baselines And Rejections

Several early single-pair and broad-search experiments failed or were not competitive after costs:

| Family | Result | Decision |
|---|---:|---|
| Single-pair ML and early synthetic/replay profiles | Sparse, flat, or weaker than hold | Rejected |
| Top-100 broad search | More opportunities but still weak after fee drag | Rejected |
| Buy-precision-only All4One | Best full candidate around -5334.84 bps | Rejected |
| Best-pair min/+1 0.4% strategy | Medium -2718.83 bps, strict -1159.64 bps | Rejected |
| High-frequency timestamp 20x mode | -5995.10 bps, 563 fills | Rejected despite frequency |
| Megamesh standalone 50m/2h/4h | Best strict 50m still -871.76 bps | Rejected as standalone |

Main lesson: label precision, high fill count, or symbol-prediction accuracy does not matter unless the complete paper trade path beats fees, stops, and hold/no-trade baselines.

## Historical All4One Results

All4One started as a cross-pair strategy family using engineered features and later deep-learning filters.

Important positive but validation-tuned results:

| Strategy | Period | Return | Hold comparison | Fills | Wins/losses | Status |
|---|---:|---:|---:|---:|---:|---|
| All4One enriched min-loss | Validation period | +5948.23 bps | +5033.43 bps | 82 | 61 / 21 | Validation-tuned |
| All4One enriched local refine | Validation period | +5993.09 bps | +5078.29 bps | 82 | 59 / 23 | Validation-tuned |
| All4One min-loss tiny local refine | Validation period | +6294.39 bps | +5379.59 bps | 82 | 60 / 22 | Highest old validation return, in-sample refine |
| All4One turn-offset win/loss | Validation period | +1320.67 bps | +405.87 bps | 36 | 29 / 7 | More realistic labels, weak diagnostic |
| Cross-pair volume/perturbation optimizer | 1 year | +679.19 bps | Not best vs strong hold period | 75 | 63 / 12 | Best older robust baseline |
| 15m dip-peak cross-pair ML | Validation period | +950.87 bps | -568.08 bps vs hold | 19 | 15 / 4 | Useful, not leading |

Critical frozen test:

| Strategy | Period | Return | Hold comparison | Fills | Wins/losses | Decision |
|---|---:|---:|---:|---:|---:|---|
| Frozen All4One champion walk-forward | 3 recent 1-month folds | -4258.84 bps | -5451.61 bps | 252 | 119 / 133 | Failed |

Decision: the older All4One min-loss champion remains historical validation evidence only. It is not credible as a promoted strategy after frozen walk-forward failure.

## DL Acceptance And Loss-Reducer Experiments

After the frozen champion failed, several filters tried to reduce realized losses.

| Filter/model | Period | Result | Hold/comparison | Fills | Wins/losses | Decision |
|---|---:|---:|---:|---:|---:|---|
| SL acceptance logistic v1 | Folds 2-3 | -1937.98 bps | +1151.45 bps improvement vs frozen comparable folds | 65 | 31 / 34 | Reduced damage, still rejected |
| SL acceptance HGB v1 | Folds 2-3 | -4049.50 bps | Worse than baseline | 108 | 47 / 61 | Rejected |
| TCN acceptance lookback 12 | Folds 2-3 | -1612.25 bps | +1615.98 bps improvement vs sequence baseline | 83 | 37 / 46 | Best first DL filter, still rejected |
| Turn-focused All4One baseline | 3 recent 1-month folds | -3198.34 bps | Better labels, still weak | 176 | 89 / 87 | Rejected |
| All-symbol CNN+LSTM turn focus | Folds 2-3 | +93.86 bps | +2325.76 bps improvement | 64 | 36 / 28 | Positive but fragile |
| Robust FFN+LSTM turn focus | Folds 2-3 | -934.42 bps | +1297.48 bps improvement | 78 | 43 / 35 | Improved both folds, still negative |
| Stop-heavy weighted Robust FFN+LSTM | Folds 2-3 | -766.40 bps | +1465.49 bps improvement | 53 | 26 / 27 | Best weighted reducer, still negative |
| CNN+LSTM plus failure blocker | Folds 2-3 | +195.14 bps | +2427.04 bps improvement | 60 | 34 / 26 | Best cascade diagnostic, validation-tuned |

Lesson: loss-aware models reduce damage but often remove too many winners or remain negative. Loss reduction must be tied to replacement quality and realized trade outcomes, not only stop-risk AUC.

## Outcome Target Experiments

OHLCV + indicator target scans showed that risk and excursion targets are more predictable than close-return direction.

Key target findings:

| Target experiment | Result | Decision |
|---|---:|---|
| Outcome target scan, recent 1m train / 0.25m validation | Stop-risk AUC 0.796, realized-vol corr 0.853 | Useful targets |
| Outcome target last-3m backtest | Stop-risk AUC 0.811, realized-vol corr 0.777 | Stop-risk robust |
| Target precision frontier | High-MFE precision 0.860 at 1.4% coverage; stop-risk precision 0.790 at 1.3% coverage | Precision-first thresholds found |
| Combined precision gate | 37 candidate rows, 59.46% target-before-stop precision, 2.70% stop-hit rate | Selective, needs trade simulation |

Lesson: `stop_hit_risk`, `high_mfe`, future volatility, downside quantiles, timeout weakness, and direct simulator PnL are better targets than simple next-close direction.

## All4One DL Cascade And Dynamic Stop

The long-window DL cascade used:

1. Multi-pair LSTM buy/pair ranker.
2. High-MFE outcome head.
3. Stop-risk outcome head.
4. Later, a dynamic stop LSTM.

### Baseline Long-Window Cascade

Rules:

- `buy >= 0.75`
- `high_mfe >= 0.65`
- `stop_hit_risk <= 0.70`

Result:

- Return: +1698.84 bps.
- Vs hold: +784.04 bps.
- Fills: 120.
- Wins/losses: 75 / 45.
- Win rate: 62.50%.
- Realized loss: 8563.07 bps.
- Stop exits: 25.

Artifact:

- `labs/results/all4one_dl_cascade_train21m_last3m_fast_v1_20260625/summary.json`

### Dynamic Stop Tighten

- Return: +2371.25 bps.
- Vs hold: +1456.45 bps.
- Fills: 133.
- Wins/losses: 79 / 54.
- Win rate: 59.40%.
- Realized loss: 8658.87 bps.
- Stop exits: 41.

Artifact:

- `labs/results/all4one_dl_cascade_dynamic_stop_tighten_v1_20260625/summary.json`

### Dynamic Stop Skip

- Return: +1786.49 bps.
- Vs hold: +871.69 bps.
- Fills: 55.
- Wins/losses: 37 / 18.
- Win rate: 67.27%.
- Realized loss: 3359.57 bps.
- Stop exits: 9.

Artifact:

- `labs/results/all4one_dl_cascade_dynamic_stop_skip_v1_20260625/summary.json`

### Symbol Specialization

The best validation-tuned pocket came from focusing on ZEC+TAO and adding a 4h symbol momentum filter.

Best current validation-tuned DL cascade:

- Strategy: ZEC+TAO All4One DL cascade.
- Dynamic stop mode: tighten.
- 4h symbol momentum filter: `ret_4h_bps >= -150`.
- Entry gates: `buy_probability >= 0.75`, `high_mfe_probability >= 0.62`, `stop_hit_risk_probability <= 0.70`.
- Return: +3220.56 bps.
- Vs hold: +2305.76 bps.
- Fills: 94.
- Wins/losses: 62 / 32.
- Win rate: 65.96%.
- Realized loss: 5298.12 bps.
- Stop exits: 21.

Artifacts:

- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`
- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/grid_b0.75_m0.62_s0.70_trades.csv`

Decision: this is the best ROI validation pocket, but it is not promoted. It is symbol-concentrated and validation-tuned, and it needs walk-forward validation plus symbol-holdout checks.

## Hard 24h Coverage And High Win Rate

The user asked for high-frequency / one-trade-per-24h behavior and high win rate. Several fallback and coverage policies were tested.

Key findings:

| Profile | Return | Fills | Active days / max gap | Win rate | Decision |
|---|---:|---:|---:|---:|---|
| Early primary-plus-fallback selector | +2048.57 bps | 131 | 85 active days, 49.17h max gap | 61.83% | Positive, not hard 24h |
| Hard 24h fallback local optimum | +1307.71 bps | 169 | Max gap 24h | 56.80% | First viable hard 24h |
| Quality-only tiny target hard 24h | +1744.08 bps | 162 | Max gap 24h | 62.35% | Best hard-24h max-return family |
| Ultra-small target high-win hard 24h | +1037.77 bps | 162 | Max gap 24h | 67.28% | Higher win, lower ROI |
| Avoid-filtered balanced hard 24h | +1734.94 bps | 160 | Max gap 24h | 63.13% | Good balanced avoid profile |
| Avoid-filtered ultra-high-win hard 24h | +1249.78 bps | 160 | Max gap 24h | 73.13% | Best high-win hard 24h seen |

Attempts to force 80% win rate:

- Causal sparse EV tests did not find any 80% rows.
- Micro-target quality+avoid hard-24h probes did not reach 80%.
- Symbol league tests did not reach 80%.

Decision: 80% win rate is not achieved by the current threshold/EV/fallback policy family. Reaching it likely requires new calibrated policy-outcome, downside, and replacement-opportunity models.

## EV Policy V2

An EV policy runner converted candidates into a hand-written expected-value score:

`EV = P(target)*win - P(stop)*stop - P(bad_timeout)*timeout_loss - fees - spread - slippage`

Key results:

| EV profile | Result | Decision |
|---|---:|---|
| Raw EV without proven cascade gates | -807.33 bps | Failed |
| Gated EV over cascade | +247.06 bps | Positive but weak |
| Target 100 fallback | +1447.73 bps, +746.66 bps under +5 bps stress | Useful diagnostic |
| Corrected oracle hard-coverage target 120 | +243.99 bps | Weak after boundary fix |
| Corrected causal target 120 | -992.28 bps, coverage failed | Rejected |
| Corrected oracle symbol-league diagnostic | +1175.27 bps | Still below hard-24h champion |

Decision: keep the EV runner as a research harness, but the hand-written EV formula is not promotable. EV components should be learned directly from policy outcomes.

Artifacts:

- `scripts/test_all4one_ev_policy.py`
- `labs/results/all4one_ev_policy_v2_target120_oracle_boundary_20260625`
- `labs/results/all4one_ev_policy_v2_target120_causal_boundary_20260625`
- `labs/results/all4one_ev_policy_v2_target120_oracle_boundary_league1_20260625`

## Weekly 2-Week Continuous Retraining

A weekly continuous retraining runner trained fresh models on the previous 2 weeks and validated the next 1 week.

Key results:

| Weekly strategy | Validation style | Return | Fills | Wins/losses | Win rate | Decision |
|---|---|---:|---:|---:|---:|---|
| Weekly 2w tree fixed gate | Causal weekly folds | -284.03 bps | 77 | 38 / 39 | 49.35% | Not profitable |
| Weekly 2w tree retrospective grid | Retrospective diagnostic | +1870.83 bps | 67 | 40 / 27 | 59.70% | Signal exists, not clean OOS |
| Weekly 2w causal threshold v1 | Tune prior week, validate next | +1394.51 bps | 68 | 39 / 29 | 57.35% | Positive, weaker than strict replay |
| Weekly 2w causal threshold 2-fold v1 | Tune prior 2 weeks, validate next | +955.49 bps | 65 | 38 / 27 | 58.46% | Positive, weaker |
| Weekly 2w multi-output MLP | Causal weekly folds | -1748.35 bps | 63 | 26 / 37 | 41.27% | Failed |
| Weekly 2w augmented tree fixed gate | Causal weekly folds | -1105.84 bps | 98 | 51 / 47 | 52.04% | Added features hurt |
| Weekly 2w augmented tree retrospective | Retrospective diagnostic | +849.97 bps | 45 | 27 / 18 | 60.00% | Better than fixed, worse than base tree |

Artifacts:

- `scripts/evaluate_one4all_validation_campaign.py`
- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_smoke`
- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1`
- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_2fold_v1`

Decision: weekly base tree heads are the safer weekly outcome family for now. Causal threshold calibration is positive but needs stronger loss-cluster and cost-stress penalties before any weekly profile can be called optimal.

## One4All Model Family

One4All means a single shared sequence model sees all ten pair histories together and emits shared decision heads.

Main output heads:

- `pair2buy`: categorical best pair.
- `is_min`: whether current timestamp is an actionable dip/minimum.
- `is_max_pair1` ... `is_max_pair10`: per-pair max / favorable future condition.
- `market_confidence`: whether whole-market context allows a trade.
- `expected_peak_net_bps`: upside regression.
- Later: `is_blacklisted_pair1` ... `is_blacklisted_pair10`: per-pair bad-setup risk.

Primary trainer:

- `scripts/train_all4one_multipair_lstm_best_min.py`

### One4All Win-Precision Optimization

Compact label-frontier test:

| Profile | Selected | Label win precision | Recall | Pair accuracy on selected true buys | Decision |
|---|---:|---:|---:|---:|---|
| Pure precision, max-heavy 5 epochs | 63 | 76.19% | 8.45% | 14.58% | Too sparse and weak pair pick |
| Practical precision, max-heavy 3 epochs | 125 | 71.20% | 15.67% | 25.84% | Best practical label frontier |
| Coverage balance, max-heavy 4 epochs | 188 | 69.68% | 23.06% | 22.90% | More coverage |

Decision: useful label evidence only. Needs paper simulation.

### One4All Staged Continuous

Runner:

- `scripts/train_one4all_staged_continuous.py`

Staged lifecycle:

1. Old-history pretrain.
2. Recent one-year fine-tune.
3. Rolling three-month refresh before each fold.
4. Validate next unseen 15 days.

Main result:

| Version | Return | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Practical staged v1 | -1762.66 bps | 191 | 94 / 97 | 49.21% | 11254.87 bps | 18 | Failed |
| Target-safe max labels | -2269.23 bps | 187 | 94 / 93 | 50.27% | 11708.35 bps | 22 | Worse |
| Recent 1y + rolling 4m | -3176.44 bps | 190 | 90 / 100 | 47.37% | 12336.96 bps | 23 | Worse |
| Staged retrospective gate | -230.52 bps | 26 | 14 / 12 | 53.85% | N/A | N/A | Still negative |

Decision: lifecycle is implemented, but One4All staged v1 is not promoted. The output target must move closer to simulator-realized expected PnL, stop-before-target, weak-timeout, and pair-correctness confidence.

### One4All Single-Training Control

Latest 12m train / latest 3m validation:

| Model | Best paper return | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| LSTM 2-layer | +1320.39 bps | 41 | 26 / 15 | 63.41% | 1589.15 | 3 | Best One4All validation-tuned result |
| 1D CNN | +550.28 bps | 8 | 6 / 2 | 75.00% | 198.35 | 0 | Sparse high-win pocket |
| 1D CNN broader pocket | +528.01 bps | 12 | 9 / 3 | 75.00% | 413.28 | 0 | Sparse |
| Transformer 3L | -337.57 bps | 13 | 8 / 5 | 61.54% | 733.38 | 2 | Rejected |
| Transformer compact 2L | +193.25 bps | 123 | 67 / 56 | 54.47% | 7065.61 | 13 | Worse than LSTM |

Decision: LSTM remains the main One4All architecture. CNN is interesting as a conservative confirmation/veto. Transformer improved broad pair-max AUC but worsened trade PnL.

## Bad-Trade Analysis And Generic Blacklist

The weekly causal run showed concentrated bad trades, not random noise.

Focused causal baseline:

- Return: +1394.51 bps.
- Fills: 68.
- Wins/losses: 39 / 29.
- Win rate: 57.35%.
- Realized loss: 3158.60 bps.
- Stops: 6.

Bad-trade diagnosis:

- Six stop-loss trades contributed -1680 bps.
- ADAUSDT was the worst contributor in that validation slice: 15 fills, 5 / 10 wins/losses, -497.74 bps net, 1208.05 bps realized loss, and 2 stops.
- The existing stop-risk probability was not monotonic in the selected tail.
- The clearest pre-entry warning shape was high symbol volatility rank plus deep drawdown rank.

Diagnostic blocker results:

| Variant | Return | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|
| Focused causal baseline | +1394.51 | 68 | 39 / 29 | 57.35% | 3158.60 | 6 |
| High-volatility/deep-drawdown blocker | +1138.47 | 66 | 40 / 26 | 60.61% | 3098.68 | 6 |
| ADAUSDT excluded | +1711.18 | 58 | 36 / 22 | 62.07% | 2396.75 | 5 |
| ADAUSDT caution thresholds | +1626.68 | 61 | 37 / 24 | 60.66% | 2721.75 | 6 |
| ADAUSDT excluded plus blocker | +1692.14 | 58 | 36 / 22 | 62.07% | 2191.65 | 3 |
| ADAUSDT excluded, 30 bps fee stress | +1001.59 | 57 | 33 / 24 | 57.89% | 2625.53 | 5 |

Important decision: do not hardcode ADAUSDT as the fix. The correct approach is a generic learned per-pair bad-setup signal.

### Per-Pair Blacklist Head

Implemented in:

- `scripts/train_all4one_multipair_lstm_best_min.py`
- `scripts/train_one4all_staged_continuous.py`

New output:

- `is_blacklisted_pair1_to_pair10`
- `predicted_pair_blacklist_probability`

Ten generic blacklist label cases:

1. Stop before success.
2. Deep stop tail.
3. No-target deep drawdown.
4. Weak peak.
5. Raw-peak fee failure.
6. Heavy 4h momentum break.
7. Sudden 1h break.
8. High-volatility / low-drawdown-rank risk.
9. Market breadth crash.
10. Volume reversal trap.

Verification:

```bash
python -m py_compile scripts/train_all4one_multipair_lstm_best_min.py scripts/train_one4all_staged_continuous.py
```

Decision: blacklist must be tested causally with and without the gate, judged by realized loss, stops, replacement quality, and pair-blacklist AUC.

## Two-Year One4All Blacklist LSTM

Training command:

```bash
.venv/bin/python scripts/train_all4one_multipair_lstm_best_min.py --candle-dir data/klines/public_2y_top_halal_5m --out labs/results/one4all_minmax_lstm_blacklist_2y_20260627 --train-months 21 --validation-months 3 --calibration-months 0 --architecture lstm --epochs 8 --max-train-sequences 120000 --min-positive-fraction 0.35
```

Artifacts:

- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/summary.json`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/validation_predictions.csv`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/one4all_threshold_frontier.csv`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/models/one4all_minmax_lstm.pt`

Validation metrics:

- `buy_auc=0.6279`
- `market_confidence_auc=0.6282`
- `pair_max_mean_auc=0.7117`
- `pair_blacklist_mean_auc=0.6934`
- Best frontier row: 26 rows, 57.69% label win precision, 86.67% selected true-buy symbol accuracy.

Decision: blacklist head has measurable ranking signal, but the label frontier is too sparse.

### Frozen Prediction Trade Sweep

Evaluator:

- `scripts/evaluate_one4all_blacklist_predictions.py`

Best practical result:

- Artifact: `labs/results/one4all_blacklist_trade_sweep_2y_20260627/exit_t120_s220_exclude_eth_btc_xrp_v1`
- Excluded symbols: `ETHUSDT,BTCUSDT,XRPUSDT`
- Entry gates: `is_min>=0.25`, `market_confidence>=0.70`, `predicted_pair_max>=0.80`, `predicted_pair_blacklist<=0.80`, `predicted_peak>=30`
- Exit shape: target cap 120 bps, stop 220 bps
- Return: +1364.25 bps.
- Vs hold: +449.45 bps.
- Fills: 39.
- Wins/losses: 29 / 10.
- Win rate: 74.36%.
- Realized loss: 1371.11 bps.
- Stops: 4.
- Max entry gap: 169.75h.

Cleaner but lower-return variant:

- Additionally exclude `WLDUSDT`.
- Return: +993.18 bps.
- Vs hold: +78.38 bps.
- Fills: 27.
- Win rate: 74.07%.
- Realized loss: 651.11 bps.
- Stops: 1.

Rejected signal-heavy 2-year LSTM:

- Better AUCs, including `buy_auc=0.6899` and `pair_max_mean_auc=0.7513`.
- No positive-return profile in the tested trade frontier.

Decision: the first 2-year blacklist LSTM plus ETH/BTC/XRP exclusion and 120/220 exit is the best practical 2-year One4All blacklist result, but it is not promoted because thresholds and symbol league were selected on the same validation period.

## Fixed Training-Period Comparison

The user asked to compare training windows before the validation data:

- 6m
- 1y / 12m
- 2y / 24m
- 3y / 36m
- 5y / 60m

Fixed latest-3m validation protocol:

- Dataset: `data/klines/public_5y_top_halal_volume_5m`
- Validation: latest 3m ending 2026-06-26.
- Model: LSTM, 8 epochs, `max_train_sequences=120000`, `min_positive_fraction=0.35`.
- Trade sweep: compact fixed grid, target cap 120 bps, stop 220 bps.

Results:

| Train window | Return | Vs hold | Fills | Win rate | Realized loss | Stops | Buy AUC | Pair-max AUC | Blacklist AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6m | +545.38 | +2691.96 | 21 | 66.67% | 733.82 | 2 | 0.9241 | 0.9546 | 0.9695 |
| 12m | +266.62 | +2413.20 | 31 | 51.61% | 665.18 | 1 | 0.9341 | 0.9658 | 0.9796 |
| 36m | +210.39 | +2356.97 | 24 | 62.50% | 821.13 | 1 | 0.9469 | 0.9771 | 0.9880 |
| 60m | -574.58 | +1572.00 | 58 | 51.72% | 3050.93 | 5 | 0.9500 | 0.9788 | 0.9893 |
| 24m | -655.34 | +1491.24 | 21 | 57.14% | 1767.75 | 7 | 0.9439 | 0.9746 | 0.9864 |

Decision at that point: fixed latest-3m validation favored 6m. But this was still a fixed validation slice, not enough to choose the global training period.

## Causal History-Window Walk-Forward

To fix the training-period selection problem, a causal walk-forward runner was added.

Runner:

- `scripts/run_one4all_history_window_walkforward.py`

Command:

```bash
.venv/bin/python scripts/run_one4all_history_window_walkforward.py --out labs/results/one4all_history_window_walkforward_20260627/screen_v1 --train-months 6,12,24,36,60 --validation-days 90 --step-days 30 --calibration-days 30 --epochs 4 --max-train-sequences 60000 --batch-size 256
```

Verification:

```bash
.venv/bin/python -m py_compile scripts/run_one4all_history_window_walkforward.py
```

Protocol:

- Train each model only before calibration.
- Select thresholds only on the trailing 30-day calibration slice.
- Validate on the next unseen 30-day fold.
- Repeat across three recent folds.
- Use same after-fee target/stop simulator.

Artifacts:

- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/summary.json`
- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/window_aggregate.csv`
- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/fold_window_results.csv`

Aggregate results:

| Train window | Return sum | Vs hold sum | Fills | Wins/losses | Win rate | Realized loss | Stops | Positive return folds | Positive vs hold folds | Avg validation buy AUC | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12m | -156.52 | +1609.94 | 32 | 18 / 14 | 56.25% | 1616.06 | 3 | 1 / 3 | 2 / 3 | 0.9270 | Least-bad |
| 36m | -347.88 | +1418.58 | 48 | 23 / 25 | 47.92% | 2270.77 | 4 | 2 / 3 | 2 / 3 | 0.9359 | Secondary regime candidate |
| 24m | -1313.71 | +452.75 | 47 | 22 / 25 | 46.81% | 2786.81 | 6 | 0 / 3 | 1 / 3 | 0.9336 | Reject |
| 6m | -1792.14 | -25.68 | 42 | 14 / 28 | 33.33% | 2735.62 | 6 | 0 / 3 | 1 / 3 | 0.9174 | Reject fixed-window winner |
| 60m | -6043.67 | -4277.21 | 239 | 108 / 131 | 45.19% | 13911.35 | 31 | 0 / 3 | 0 / 3 | 0.1163 | Hard reject / blacklist |

Important fold-level observations:

- 6m looked good in the fixed latest-3m test but failed all three causal folds by return.
- 12m had the best selection score and the lowest aggregate damage, but it was still negative after fees.
- 36m had two positive-return folds but failed the latest fold at -551.48 bps, so it needs a regime/health gate before it can be preferred.
- 60m collapsed: train positive rate was 1.0 in every fold and buy AUC inverted around 0.106 to 0.124. It overtraded and lost heavily.

Current decision on training period:

- Do not choose by a single latest validation slice.
- Use 12m as the least-bad default for the next causal screen.
- Keep 36m as a secondary candidate only if a model-health/regime gate passes.
- Blacklist 60m/max-history for this setup when label balance collapses or calibration buy AUC is inverted.
- No history-window result is promoted because aggregate return remains negative.

## What Is Currently Best

### Best Historical Validation-Tuned ROI Pocket

ZEC+TAO All4One DL cascade with dynamic stop tighten and 4h symbol momentum:

- +3220.56 bps.
- 94 fills.
- 65.96% win rate.
- Not promoted because it is validation-tuned and symbol-concentrated.

### Best Practical One4All Blacklist Trade Sweep

2-year blacklist LSTM with ETH/BTC/XRP excluded:

- +1364.25 bps.
- 39 fills.
- 74.36% win rate.
- Not promoted because thresholds and symbol exclusions were validation-selected.

### Best Causal Weekly Threshold Result

Weekly base tree causal threshold v1:

- +1394.51 bps.
- 68 fills.
- 57.35% win rate.
- Positive but weaker than strict retrospective replay.
- Needs stronger loss/cost penalties.

### Best Causal Training Period

12m is least-bad:

- -156.52 bps aggregate return.
- +1609.94 bps versus weak hold.
- 32 fills.
- 56.25% win rate.
- Not promoted because return is negative.

### Best High-Win / Hard-24h Result

Avoid-filtered ultra-high-win hard 24h:

- +1249.78 bps.
- 160 fills.
- 73.13% win rate.
- Max gap 24h.
- Not enough for an 80% target, but the best hard-coverage high-win result so far.

## Main Rejected Ideas

Rejected or not promoted:

- Old All4One min-loss champion as a frozen strategy.
- Pure buy-label precision as a strategy objective.
- Best-pair min/+1 0.4% objective.
- Megamesh standalone 50m, 2h, and 4h.
- Transformer as a replacement for LSTM.
- CNN as the main ROI model, though it remains useful as a possible veto.
- Target-safe max labels as a staged One4All fix.
- Recent-only One4All training as a fix.
- Signal-heavy 2-year blacklist LSTM despite better AUC.
- 60m/max-history One4All training in the latest causal setup.
- Hardcoded ADAUSDT exclusion as a final fix.
- 80% win-rate hard-24h target under current threshold/EV/fallback policies.
- Hand-written EV formula as a promotable policy.

## Lessons Learned

1. Causal validation must outrank fixed validation performance.
2. Higher AUC often does not mean higher paper PnL.
3. The model can rank labels well while still choosing bad trade paths.
4. Pair selection and exit translation are the main weak links.
5. Realized loss, stop count, and calibration-to-validation transfer are more important than average label precision.
6. Bad pairs are usually bad-condition clusters, not permanent symbol facts.
7. More history can hurt if the label distribution collapses or the model learns inverted buy ranking.
8. Daily coverage and high win rate can be forced only by accepting lower expectancy unless the replacement model improves.
9. Direct simulator-realized targets are likely the next useful target family.

## Required Next Work

Highest-priority next experiments:

1. Add automatic model-health rejection before threshold selection:
   - collapsed positive-rate check,
   - inverted calibration buy AUC check,
   - high calibration realized-loss check,
   - excessive stop-count check,
   - calibration-to-validation transfer penalty.
2. Rerun causal history-window screen for 12m and 36m with stronger loss penalties and cost stress.
3. Compare One4All blacklist gate enabled versus disabled in staged causal validation.
4. Train direct simulator-outcome heads:
   - expected net bps,
   - target-before-stop probability,
   - stop-before-target probability,
   - weak-timeout probability,
   - downside quantile,
   - pair-correctness confidence,
   - replacement opportunity cost.
5. Re-test the ZEC+TAO dynamic-tighten validation pocket under walk-forward and symbol-holdout checks.
6. Keep weekly base tree heads as the weekly retraining baseline and improve causal threshold scoring.

## 2026-06-27 Iterative Last-3m Policy Optimization

After this report was created, an additional validation-tuned experiment loop was run to search for a better last-3-month profile with high profit, enough trades, and less loss.

New optimizer:

- `scripts/optimize_all4one_candidate_policy_v2.py`

Purpose:

- Reuse saved `cascade_scored_candidates.csv` files instead of retraining.
- Add score formulas for profit density, loss guard, and momentum recovery.
- Test score gates, high-volatility/deep-drawdown blocking, top-candidates-per-day selection, target/stop variants, validation date cuts, and generic bad-regime blacklist conditions.
- Write `policy_frontier.csv`, `summary.json`, and top trade CSVs for every run.

Verification:

```bash
.venv/bin/python -m py_compile scripts/optimize_all4one_candidate_policy_v2.py
```

Main rounds:

| Round | Idea | Best result | Decision |
|---|---|---:|---|
| `round6_baseline_repro_fixed` | Reproduce ZEC+TAO baseline neighborhood | Raw-return row reproduced +3220.56 bps, 94 fills, 65.96% win rate, 5298.12 bps realized loss, 21 stops | Harness validated |
| `round7_score_gate_on_baseline` | Add score/loss gates and vol/drawdown blocker | Cleanest selected row +2829.65 bps, 49 fills, 71.43% win rate, 2468.50 bps realized loss, 8 stops | Cleaner but lower return |
| `round8_target_cap_extension` | Extend target cap above 260 bps | No improvement over +3220.56 bps | 260 cap remains enough |
| `round9_all_symbols_baseline_shape` | Try all-symbol candidate set with blocker | +2650.64 bps, 57 fills, 66.67% win rate | Worse than ZEC+TAO |
| `round10_april_regime_cut` | Start validation entries at 2026-04-01 | +3692.31 bps, 84 fills, 57 / 27 wins/losses, 67.86% win rate, 4498.12 bps realized loss, 16 stops | Former best date-cut diagnostic |
| `round11_start_mar28` | Nearby start date 2026-03-28 | +3426.61 bps, 91 fills, 67.03% win rate | Worse than Apr 1 |
| `round11_start_apr03` | Nearby start date 2026-04-03 | +3644.86 bps, 80 fills, 68.75% win rate | Slightly cleaner, lower return |
| `round11_start_apr05` | Nearby start date 2026-04-05 | +3623.80 bps, 79 fills, 68.35% win rate | Worse than Apr 1 |
| `round12_april_dynamic_stop_refine` | Dynamic stop floor / stop ceiling refine | Tied +3692.31 bps | No improvement |
| `round13_generic_market1h_breadth` | Minimum market 1h / breadth gates | +2120.85 bps, 59 fills, 69.49% win rate | Too blunt; removed too many good trades |
| `round14_generic_market4h_breadth` | Minimum market 4h / breadth gates | +1854.70 bps, 58 fills, 67.24% win rate | Too blunt |
| `round15_generic_symbol_rank` | Symbol momentum/rank minimum gates | Raw-return row +2514.82 bps, 44 fills, 72.73% win rate | Cleaner but too sparse and lower return |
| `round17_block_market1h_breadth` | Blacklist only weak 1h market return plus weak breadth | +3828.80 bps, 87 fills, 60 / 27 wins/losses, 68.97% win rate, 4498.12 bps realized loss, 16 stops | New best validation-tuned generic-regime result |
| `round18_block_market4h_breadth` | Blacklist weak 4h market return plus weak breadth | +3777.38 bps, 75 fills, 69.33% win rate, 3848.77 bps realized loss, 12 stops | Cleaner but lower return |
| `round19_block_symbol_breadth` | Blacklist weak symbol momentum plus weak breadth | +3709.53 bps, 75 fills, 69.33% win rate | Better than date-cut loss profile, lower return |
| `round20_combined_market_block_refine` | Combine 1h and 4h market blockers plus exit refine | +3777.38 bps, 75 fills, 69.33% win rate | Did not beat simple 1h blocker |
| `round21b_block_market1h_looser_entry_compact` | Looser entries under winning 1h blocker | Tied +3828.80 bps | Looser entries did not improve |

Best new profile:

- Artifact: `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/summary.json`
- Trades: `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/rank_01_trades.csv`
- Candidate source: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/cascade_scored_candidates.csv`
- Symbols: `ZECUSDT`, `TAOUSDT`
- Calendar cut: none
- Gate: `buy_probability>=0.75`, `high_mfe_probability>=0.62`, `stop_hit_risk_probability<=0.70`, `ret_4h_bps>=-180`, predicted peak `>=80`
- Generic blacklist condition: reject candidates when `x_market_ret_1h_mean_bps < -50` and `x_market_breadth_1h < 0.125`
- Dynamic stop mode: tighten, effective stop ceiling 260 bps, min dynamic stop 140 bps
- Return: +3828.80 bps
- Vs ZEC/TAO equal-weight hold in the harness: +424.70 bps
- Fills: 87
- Wins/losses: 60 / 27
- Win rate: 68.97%
- Realized loss: 4498.12 bps
- Stop exits: 16
- Max entry gap: 253.92h

Former date-cut diagnostic:

- Artifact: `labs/results/all4one_candidate_policy_v2_20260627/round10_april_regime_cut/summary.json`
- Return: +3692.31 bps
- Fills: 84
- Wins/losses: 57 / 27
- Win rate: 67.86%
- Decision: useful as a clue, but now beaten by a generic market/breadth blacklist condition without hardcoding `2026-04-01`.

Cleaner lower-return variant:

- Artifact: `labs/results/all4one_candidate_policy_v2_20260627/round7_score_gate_on_baseline/summary.json`
- Return: +2829.65 bps
- Fills: 49
- Wins/losses: 35 / 14
- Win rate: 71.43%
- Realized loss: 2468.50 bps
- Stop exits: 8

Decision:

- The best validation-tuned last-3-month result is now the generic market-1h/breadth blacklist profile at +3828.80 bps.
- It beats both the previous +3220.56 bps ZEC+TAO full-window profile and the +3692.31 bps April date-cut diagnostic.
- It is still not promotable because the blocker thresholds were selected on the validation period. The next model step is to learn and select this bad-regime blocker causally on calibration data, then validate on unseen folds.

Previous-window validation addendum:

- A fresh previous-window test trained the model stack on the 1 year before validation and validated on the 3 months immediately before the current latest-3-month champion window.
- Artifact root: `labs/results/all4one_market_breadth_blacklist_prev3m_train1y_20260627/`
- Validation window: approximately `2025-12-22` to `2026-03-24`.
- No-blocker comparable policy: -1622.72 bps, 59 fills, 23 / 36 wins/losses, 38.98% win rate, 5610.58 bps realized loss, 35 stops.
- Fixed `market-breadth-blacklist` policy: -1426.11 bps, 31 fills, 10 / 21 wins/losses, 32.26% win rate, 3210.58 bps realized loss, 20 stops.
- Decision: the fixed latest-window blocker reduced losses but failed backward validation; keep it research-only and move to causal threshold calibration.

Internet-guided regime-rotation addendum:

- A slower spot-only monthly regime momentum baseline was added at `scripts/test_regime_rotation_baselines.py`.
- Rule: if the prior formation window's equal-weight market return is positive, buy the prior-window winner for the next monthly window; otherwise no-trade.
- Artifact root: `labs/results/regime_rotation_baselines_20260627/`
- 30d formation: 13 trades over 21 windows, 8 / 5 wins/losses, 100 USDT to 1421.09 USDT.
- 45d formation: 10 trades, 7 / 3 wins/losses, 100 USDT to 862.05 USDT.
- 60d formation: 13 trades, 9 / 4 wins/losses, 100 USDT to 1933.27 USDT, max drawdown -2551.85 bps.
- 90d formation: 14 trades, 8 / 6 wins/losses, 100 USDT to 351.09 USDT.
- 60d fee stress remained positive: 100 USDT to 1889.91 USDT at 40 bps roundtrip and 1805.84 USDT at 80 bps.
- Causal formation selection was then tested with `scripts/test_regime_rotation_causal_selection.py`, choosing among 30/45/60/90 day formation windows using prior months only.
- Causal 3-month calibration: 100 USDT to 468.86 USDT over 18 unseen windows, 6 trades, 3 / 3 wins/losses.
- Causal 6-month calibration: 100 USDT to 868.84 USDT over 15 unseen windows, 9 trades, 6 / 3 wins/losses.
- Causal 9-month calibration: 100 USDT to 774.51 USDT over 12 unseen windows, 6 trades, 4 / 2 wins/losses.
- Causal 6-month calibration with 80 bps fee stress: 100 USDT to 828.26 USDT.
- ZEC exclusion check failed badly: 100 USDT to 40.16 USDT, so concentration risk is high.
- Decision: this is a working causal research baseline, but it is not promoted because the sample is small, `ZECUSDT` concentration is high, and older/external validation is still required.

Regime-rotation generalization addendum:

- A generalized causal selector was added at `scripts/test_regime_rotation_generalized.py`.
- It searches formation window, top-k allocation, market-regime threshold, and minimum selected-symbol momentum, while still selecting policy parameters using prior monthly windows only.
- Dedicated note: `docs/research/regime-rotation-generalization-2026-06-27.md`.
- On `data/klines/public_5y_top_halal_volume_5m`, a five-year high-volume universe without `ZECUSDT`, generalized 12-month calibration returned +35145.86 bps compounded over 45 unseen windows, 15 trades, and 9 / 6 wins/losses; 100 USDT became 451.46 after 20 bps fees and 413.98 under 80 bps fee stress.
- On the same 5y data, the older single-winner selector ended at 310.40 USDT, so generalization improved this alternate-universe result.
- On `data/klines/public_27m_top_halal_15m`, generalized cal6 stayed positive at 596.62 USDT, but the older single-winner cal6 was better at 941.32 USDT and survived 80 bps fee stress at 886.43 USDT.
- Decision: broader search helps on the long alternate universe but can overfit shorter histories. The next candidate should be a causal meta-selector that chooses between simple single-winner, generalized top-k, top-k risk mode, and no-trade before each validation month.

Regime-rotation meta-selector addendum:

- A causal meta-selector was added at `scripts/test_regime_rotation_meta_selector.py`.
- Families: `simple`, `generalized`, `topk_risk`, and `no_trade`.
- The unguarded version failed on the 27m/15m cal6 test: 100 USDT to 420.38, worse than both simple and generalized baselines, because it switched into complex families on only 6 calibration months.
- A guarded rule was added: disable complex families unless `calibration_windows >= 12`.
- Guarded 5y cal12 preserved the generalized winner: 100 USDT to 451.46, 15 trades, 9 / 6 wins/losses; at 80 bps fees it ended at 413.98.
- Guarded 27m/15m cal6 fell back to the simple winner: 100 USDT to 941.32, 11 trades, 7 / 4 wins/losses; at 80 bps fees it ended at 886.43.
- Guarded 27m/15m cal9 also matched the simple result: 100 USDT to 767.97.
- ExecPlan: `docs/exec-plans/active/0019-regime-rotation-meta-selector.md`.
- Decision: guarded meta-selection is useful risk control and now matches the best known per-dataset selector, but it is not a new promoted strategy because it does not beat the best baseline on both datasets.

Regime-rotation exit-overlay addendum:

- Fixed exit-grid script: `scripts/test_regime_rotation_exit_overlay.py`.
- Causal exit-selector script: `scripts/test_regime_rotation_causal_exit_overlay.py`.
- Take-profit caps generally hurt monthly rotation because they truncate trend winners.
- Fixed stops were useful diagnostically: on 5y, 2500 bps stop/no target improved 100 USDT to 504.73 and reduced max drawdown to -2955.10 bps; at 80 bps fees it ended at 463.45. On 27m/15m, 1500 bps stop/no target improved 100 USDT to 946.17 and reduced max drawdown to -1520.00 bps; at 80 bps fees it ended at 891.52.
- These fixed-stop rows are validation-grid diagnostics because the best stop differs by dataset.
- Causal stop selection was mixed. On 5y with 12 exit-calibration windows it improved the same-window no-overlay cash from 400.13 to 428.32 but lagged the same-window fixed 2500 bps diagnostic at 479.61. On 27m/15m with 6 exit-calibration windows it fell to 694.02 versus same-window no-overlay 978.42.
- ExecPlan: `docs/exec-plans/active/0020-regime-rotation-exit-overlay.md`.
- Decision: do not add an exit overlay to the promoted research candidate yet. Stops are promising for drawdown control, but causal stop switching is not robust across datasets.

## Primary Artifact Index

Core docs:

- `docs/experiences/strategy-research-results.md`
- `docs/research/all4one-actual-experiments-results-2026-06-26.md`
- `docs/research/all4one-dl-cascade-megamesh-summary-2026-06-25.md`
- `docs/research/one4all-validation-optimization-checklist-2026-06-27.md`
- `docs/exec-plans/active/0017-one4all-validation-optimization-campaign.md`

Core scripts:

- `scripts/train_all4one_multipair_lstm_best_min.py`
- `scripts/train_one4all_staged_continuous.py`
- `scripts/evaluate_one4all_blacklist_predictions.py`
- `scripts/evaluate_one4all_validation_campaign.py`
- `scripts/run_one4all_history_window_walkforward.py`
- `scripts/optimize_all4one_candidate_policy_v2.py`
- `scripts/train_all4one_dynamic_stop_lstm.py`
- `scripts/test_all4one_ev_policy.py`
- `scripts/train_megamesh.py`

Latest causal history-window artifacts:

- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/summary.json`
- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/window_aggregate.csv`
- `labs/results/one4all_history_window_walkforward_20260627/screen_v1/fold_window_results.csv`

Best validation-tuned DL cascade artifacts:

- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`
- `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/grid_b0.75_m0.62_s0.70_trades.csv`

Two-year blacklist artifacts:

- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/summary.json`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/validation_predictions.csv`
- `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/one4all_threshold_frontier.csv`
- `labs/results/one4all_blacklist_trade_sweep_2y_20260627/exit_t120_s220_exclude_eth_btc_xrp_v1`

Weekly causal threshold artifacts:

- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_smoke`
- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_v1`
- `labs/results/one4all_validation_optimization_20260627/weekly_base_tree_causal_threshold_focused_2fold_v1`

## Final Decision

No current experiment is promoted to live or paper-production trading. The project remains research-only.

The current best research plan is:

- Use 12m as the default One4All training period for the next causal screen.
- Keep 36m as a conditional secondary candidate.
- Automatically blacklist 60m/max-history when label balance collapses or calibration buy AUC inverts.
- Continue improving generic bad-pair detection through the blacklist head.
- Optimize on causal after-fee paper PnL, realized loss, stops, fold stability, and cost stress, not on AUC or validation-tuned ROI alone.
