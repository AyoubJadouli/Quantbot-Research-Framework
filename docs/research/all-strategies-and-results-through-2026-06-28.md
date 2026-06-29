# Quantbot Complete Strategy Ledger Through 2026-06-28

Status: research and paper backtesting only. No strategy in this file is approved for live trading, income claims, or Binance mainnet orders.

## Executive Summary

This document consolidates every major strategy family tested so far, including the newest 13-month One4All validation snapshot, guarded monthly-rotation live-test wiring, and local research web UI.

Current conservative conclusion:

- No strategy is promoted to live trading or paper-production trading.
- The best latest-window validation-tuned intraday result is `market-breadth-blacklist`, but it failed backward validation and remains research-only.
- The best slow causal family is guarded monthly regime momentum rotation; it generalizes better than the intraday blocker but still has concentration, drawdown, and small-sample risks.
- One4All/All4One models show useful ranking signal, but AUC and label precision have repeatedly failed to translate reliably into causal after-fee trade PnL.
- The live-test agent is now paper-only guarded monthly rotation, not raw DL signal trading.

All simulator trade win rates and returns below are after the configured paper-simulator fee assumptions when a simulator was used, usually 20 bps roundtrip unless stated otherwise.

## Safety Baseline

Project constraints:

- No Binance mainnet order path.
- No credential example or command capable of submitting mainnet orders.
- Unknown execution, stale data, stale screening, unreconciled balances, or model mismatch fail closed.
- LLM is shadow-only and receives sanitized summaries.
- Screening is mechanical research screening, not a fatwa.

Broadly rejected by feasibility review:

| Approach | Decision | Why |
|---|---|---|
| Micro-scalping | Rejected | Fees, spread, latency, queue uncertainty dominate plausible retail edge |
| Passive market making | Rejected | Requires queue priority, cancellation reliability, inventory and latency models |
| Triangular arbitrage | Rejected | Retail account unlikely to beat latency, fees, minimum notionals, missed fills |
| Deep order-book first | Rejected for P0 | Data/evaluation burden too high; accuracy does not imply tradable edge |
| RL market making | Rejected | Simulator error and safety risk too high |
| LLM-directed trading | Rejected | Unsafe authority boundary; LLM remains shadow-only |
| Grid/martingale/averaging down | Rejected | Violates capital preservation and can resemble gambling-like risk |

## Main Data Universes

| Universe | Path | Notes |
|---|---|---|
| Two-year top halal 5m | `data/klines/public_2y_top_halal_5m` | Main recent top-10 universe for One4All blacklist and guarded live-test work |
| Five-year high-volume 5m | `data/klines/public_5y_top_halal_volume_5m` | Alternate long-history universe: `ADA`, `AVAX`, `BNB`, `BTC`, `DOGE`, `ETH`, `SHIB`, `SOL`, `TRX`, `XRP` |
| Twenty-seven-month 15m | `data/klines/public_27m_top_halal_15m` | Cross-interval rotation validation |
| Previous-window snapshot | `labs/data/all4one_prev3m_train1y_snapshot_20260324_0015` | Used to test the latest-window champion backward |

## Strategy Result Matrix

| Strategy family | Best result seen | Worst / key failure | Current decision |
|---|---:|---:|---|
| Early single-pair / public baselines | Mostly sparse or weak | Weaker than hold/no-trade after fees | Rejected |
| Cross-pair volume perturbation | +679.19 bps, 75 fills, 63 / 12 | Not best vs strong hold period | Historical robust baseline only |
| 15m dip/peak cross-pair ML | +950.87 bps, 19 fills, 15 / 4 | Not leading after later tests | Superseded |
| Old All4One min-loss | +6294.39 bps validation-tuned | Frozen 3-fold walk-forward -4258.84 bps | Historical validation artifact only |
| DL loss reducers | CNN+failure blocker +195.14 bps | Most reducers remained negative | Useful diagnostics, not promoted |
| All4One DL cascade + dynamic stop | ZEC+TAO +3220.56 bps | Symbol concentrated and validation-tuned | Not promoted |
| Market-breadth-blacklist | +3828.80 bps latest 3m | Previous 3m fixed policy -1426.11 bps | Current validation-tuned intraday champion, not promoted |
| Hard 24h / high-win policies | +1249.78 bps, 160 fills, 73.13% win rate | 80% win-rate target not reached | Research-only |
| EV policy v2 | +1447.73 bps target-100 fallback | Corrected causal target-120 -992.28 bps | Hand-written EV rejected |
| Megamesh | Best strict 50m -871.76 bps | 2h/4h also negative | Rejected as standalone |
| Weekly 2w retraining | +1394.51 bps causal threshold v1 | Fixed weekly -284.03 bps; MLP -1748.35 bps | Keep as calibration harness |
| One4All label frontier | 76.19% label precision; practical 71.20% | Label precision did not convert to PnL | Label evidence only |
| One4All staged continuous | None positive | Practical staged -1762.66 bps | Not promoted |
| One4All single train | +1320.39 bps validation-tuned | Transformer 3L -337.57 bps | LSTM best architecture, still validation-tuned |
| One4All blacklist 2y | +1364.25 bps, 39 fills, 74.36% | Signal-heavy better AUC but no positive trade profile | Needs causal validation |
| Training-period selection | 12m least-bad causal window, -156.52 bps | 60m -6043.67 bps and inverted AUC | Use causal selection, not fixed slice |
| Monthly regime momentum | 60d fixed 100 -> 1933.27 USDT | ZEC exclusion 100 -> 40.16 USDT | Best slow baseline, concentration risk |
| Regime generalized selector | 5y cal12 100 -> 451.46 USDT | Wider search underperformed simple on 27m/15m | Useful with guard |
| Guarded regime meta-selector | 27m/15m cal6 100 -> 941.32; 5y 100 -> 451.46 | Unguarded 27m/15m fell to 420.38 | Current safer rotation selector |
| Rotation exit overlay | Fixed stops improved diagnostics | Causal stop switching mixed | Do not add overlay yet |
| 13m One4All snapshot | 71.15% label precision over 312 rows | Research-only, no trade-level proof | Current DL evidence snapshot |
| Local web UI backtest | 2026-01 to 2026-06 smoke +2111.94 bps | UI smoke only, not strategy evidence | Tooling, not promotion |

## Early Baselines And Historical All4One

| Strategy | Period | Result | Fills | Wins/losses | Decision |
|---|---:|---:|---:|---:|---|
| Buy-precision-only All4One | Validation | Around -5334.84 bps | n/a | n/a | Rejected |
| Best-pair min/+1 0.4% | Validation | Medium -2718.83 bps; strict -1159.64 bps | n/a | n/a | Rejected |
| High-frequency timestamp 20x | Validation | -5995.10 bps | 563 | n/a | Rejected despite frequency |
| All4One enriched min-loss | Validation | +5948.23 bps, +5033.43 vs hold | 82 | 61 / 21 | Validation-tuned only |
| All4One enriched local refine | Validation | +5993.09 bps, +5078.29 vs hold | 82 | 59 / 23 | Validation-tuned only |
| All4One tiny local refine | Validation | +6294.39 bps, +5379.59 vs hold | 82 | 60 / 22 | In-sample refine |
| Frozen All4One champion | 3 recent 1m folds | -4258.84 bps | 252 | 119 / 133 | Failed promotion test |

Lesson: old All4One proved that rich validation pockets can be found, but frozen walk-forward exposed overfit.

## DL Acceptance, Outcome Targets, And Cascade

| Model/filter | Period | Result | Fills | Wins/losses | Decision |
|---|---:|---:|---:|---:|---|
| SL acceptance logistic | Folds 2-3 | -1937.98 bps | 65 | 31 / 34 | Damage reduced, still rejected |
| SL acceptance HGB | Folds 2-3 | -4049.50 bps | 108 | 47 / 61 | Rejected |
| TCN acceptance lookback 12 | Folds 2-3 | -1612.25 bps | 83 | 37 / 46 | Best first DL reducer, still rejected |
| CNN+LSTM turn focus | Folds 2-3 | +93.86 bps | 64 | 36 / 28 | Positive but fragile |
| Robust FFN+LSTM | Folds 2-3 | -934.42 bps | 78 | 43 / 35 | Rejected |
| Stop-heavy FFN+LSTM | Folds 2-3 | -766.40 bps | 53 | 26 / 27 | Rejected |
| CNN+failure blocker | Folds 2-3 | +195.14 bps | 60 | 34 / 26 | Best reducer diagnostic |

Outcome target lesson:

- `stop_hit_risk`, `high_mfe`, realized volatility, downside quantiles, weak timeouts, and simulator-realized PnL are more useful targets than next-close direction.
- Best scans showed stop-risk AUC around 0.796 to 0.811 and high-MFE precision pockets, but trade conversion still required strict simulation.

All4One DL cascade results:

| Cascade | Return | Vs hold | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Long-window cascade | +1698.84 bps | +784.04 | 120 | 75 / 45 | 62.50% | 8563.07 | 25 | Validation-tuned |
| Dynamic stop tighten | +2371.25 bps | +1456.45 | 133 | 79 / 54 | 59.40% | 8658.87 | 41 | Higher ROI, more stops |
| Dynamic stop skip | +1786.49 bps | +871.69 | 55 | 37 / 18 | 67.27% | 3359.57 | 9 | Cleaner but less return |
| ZEC+TAO sym4h dynamic tighten | +3220.56 bps | +2305.76 | 94 | 62 / 32 | 65.96% | 5298.12 | 21 | Best old cascade pocket |

Primary artifact: `labs/results/all4one_cascade_zec_tao_regime_sym4h_m150_v1_20260625/summary.json`.

## Hard 24h, High Win Rate, And EV

| Profile | Return | Fills | Coverage | Win rate | Decision |
|---|---:|---:|---|---:|---|
| Early primary+fallback | +2048.57 bps | 131 | 85 active days, 49.17h max gap | 61.83% | Positive, not hard 24h |
| Hard 24h local optimum | +1307.71 bps | 169 | Max gap 24h | 56.80% | Viable coverage, lower win |
| Quality-only tiny target hard 24h | +1744.08 bps | 162 | Max gap 24h | 62.35% | Best hard-24h return family |
| Avoid-filtered balanced hard 24h | +1734.94 bps | 160 | Max gap 24h | 63.13% | Good balanced profile |
| Avoid-filtered ultra-high-win hard 24h | +1249.78 bps | 160 | Max gap 24h | 73.13% | Best high-win hard-24h |

80% win rate was not achieved under the tested threshold, EV, fallback, and micro-target policies.

EV policy:

| EV variant | Result | Decision |
|---|---:|---|
| Raw EV without cascade gates | -807.33 bps | Failed |
| Gated EV over cascade | +247.06 bps | Weak |
| Target-100 fallback | +1447.73 bps; +746.66 under +5 bps stress | Useful diagnostic |
| Corrected oracle hard-coverage target-120 | +243.99 bps | Weak after boundary fix |
| Corrected causal target-120 | -992.28 bps | Rejected |

Decision: hand-written EV is not promotable; EV components should be learned from simulator outcomes.

## Megamesh

Megamesh was a 50-minute cross-pair-min / pair-max research strategy with all-pair and per-pair LSTM components.

| Variant | Result | Fills | Wins/losses | Main failure |
|---|---:|---:|---:|---|
| Permissive 50m | -9079.82 bps | 1353 | 551 / 802 | Overtraded |
| Strict 50m threshold 0.95 | -871.76 bps | 51 | 26 / 25 | Timeout churn |
| 2h version | -2341.89 bps | 192 | 65 / 127 | No-move exits |
| 4h version | -1700.65 bps | 90 | 33 / 57 | Weak hit rate |

Decision: reject Megamesh as standalone. Pair signals exist, but the entry/exit design did not convert them to PnL.

## Weekly Two-Week Retraining

| Weekly strategy | Validation style | Return | Fills | Wins/losses | Win rate | Decision |
|---|---|---:|---:|---:|---:|---|
| 2w tree fixed gate | Causal weekly folds | -284.03 bps | 77 | 38 / 39 | 49.35% | Not profitable |
| 2w tree retrospective grid | Retrospective diagnostic | +1870.83 bps | 67 | 40 / 27 | 59.70% | Signal exists, not clean OOS |
| 2w causal threshold v1 | Prior-week calibration | +1394.51 bps | 68 | 39 / 29 | 57.35% | Positive, weaker than strict replay |
| 2w causal threshold 2-fold | Prior 2-week calibration | +955.49 bps | 65 | 38 / 27 | 58.46% | Positive, weaker |
| 2w multi-output MLP | Causal weekly folds | -1748.35 bps | 63 | 26 / 37 | 41.27% | Failed |
| 2w augmented tree fixed | Causal weekly folds | -1105.84 bps | 98 | 51 / 47 | 52.04% | Added features hurt |

Decision: weekly base tree heads remain the safer weekly outcome family, but threshold calibration must be causal and penalize loss clusters, stops, and cost stress.

## One4All Model Family

One4All is the single shared sequence model that consumes all ten pair histories and emits `is_min`, `pair2buy`, per-pair max heads, `market_confidence`, expected peak, and later per-pair blacklist heads.

### Label Frontier

| Profile | Selected | Label win precision | Recall | Pair accuracy on selected true buys | Decision |
|---|---:|---:|---:|---:|---|
| Pure precision max-heavy | 63 | 76.19% | 8.45% | 14.58% | Too sparse |
| Practical precision max-heavy | 125 | 71.20% | 15.67% | 25.84% | Best label frontier |
| Coverage balance max-heavy | 188 | 69.68% | 23.06% | 22.90% | More coverage |

Decision: label precision is useful evidence only; it must survive trade-level simulation.

### Staged Continuous

| Version | Return | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Practical staged v1 | -1762.66 bps | 191 | 94 / 97 | 49.21% | 11254.87 | 18 | Failed |
| Target-safe max labels | -2269.23 bps | 187 | 94 / 93 | 50.27% | 11708.35 | 22 | Worse |
| Recent 1y + rolling 4m | -3176.44 bps | 190 | 90 / 100 | 47.37% | 12336.96 | 23 | Worse |
| Retrospective staged gate | -230.52 bps | 26 | 14 / 12 | 53.85% | n/a | n/a | Still negative |

Decision: lifecycle works; targets are wrong. Next targets should be simulator-realized expected PnL, target-before-stop, stop-before-target, weak-timeout, downside quantile, and pair-correctness confidence.

### Single-Training Architecture Control

| Model | Best paper return | Fills | Wins/losses | Win rate | Realized loss | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| LSTM | +1320.39 bps | 41 | 26 / 15 | 63.41% | 1589.15 | 3 | Best validation-tuned One4All |
| 1D CNN | +550.28 bps | 8 | 6 / 2 | 75.00% | 198.35 | 0 | Sparse confirmation candidate |
| 1D CNN broader | +528.01 bps | 12 | 9 / 3 | 75.00% | 413.28 | 0 | Sparse |
| Transformer 3L | -337.57 bps | 13 | 8 / 5 | 61.54% | 733.38 | 2 | Rejected |
| Transformer compact 2L | +193.25 bps | 123 | 67 / 56 | 54.47% | 7065.61 | 13 | Worse than LSTM |

Decision: keep LSTM as the main One4All architecture; CNN may be useful as a veto/confirmation model.

## Bad-Trade Analysis And Generic Blacklist

Focused causal weekly run:

- +1394.51 bps, 68 fills, 39 / 29 wins/losses, 57.35% win rate.
- Six stop-loss trades contributed -1680 bps.
- ADAUSDT was the worst diagnostic contributor in that slice: 15 fills, 5 / 10 wins/losses, -497.74 bps net.

Diagnostic blockers:

| Variant | Return | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|
| Focused causal baseline | +1394.51 | 68 | 39 / 29 | 57.35% | 3158.60 | 6 |
| ADA excluded | +1711.18 | 58 | 36 / 22 | 62.07% | 2396.75 | 5 |
| ADA excluded + volatility/drawdown blocker | +1692.14 | 58 | 36 / 22 | 62.07% | 2191.65 | 3 |
| ADA excluded, 30 bps fee stress | +1001.59 | 57 | 33 / 24 | 57.89% | 2625.53 | 5 |

Decision: do not hardcode ADAUSDT. Learn generic per-pair bad-setup heads.

Generic blacklist label cases added:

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

## Two-Year One4All Blacklist LSTM

| Run | Result |
|---|---|
| Training artifact | `labs/results/one4all_minmax_lstm_blacklist_2y_20260627/summary.json` |
| Validation metrics | `buy_auc=0.6279`, `market_confidence_auc=0.6282`, `pair_max_mean_auc=0.7117`, `pair_blacklist_mean_auc=0.6934` |
| Best label frontier | 26 rows, 57.69% label win precision, 86.67% selected true-buy symbol accuracy |
| Best trade sweep | +1364.25 bps, 39 fills, 29 / 10 wins/losses, 74.36% win rate, 1371.11 bps realized loss, 4 stops |
| Best trade sweep gates | Exclude `ETHUSDT,BTCUSDT,XRPUSDT`, target 120 bps, stop 220 bps, `is_min>=0.25`, `market_confidence>=0.70`, `predicted_pair_max>=0.80`, blacklist `<=0.80`, predicted peak `>=30` |
| Cleaner WLD-excluded variant | +993.18 bps, 27 fills, 74.07% win rate, 651.11 bps realized loss, 1 stop |

Decision: promising but validation-selected. Needs causal threshold and symbol-league selection.

## Training-Period Selection

Fixed latest-3m validation first suggested 6m training was best:

| Train window | Fixed latest-3m return | Fills | Win rate | Buy AUC | Decision after fixed slice |
|---|---:|---:|---:|---:|---|
| 6m | +545.38 bps | 21 | 66.67% | 0.9241 | Fixed-slice winner |
| 12m | +266.62 bps | 31 | 51.61% | 0.9341 | Positive |
| 36m | +210.39 bps | 24 | 62.50% | 0.9469 | Positive |
| 60m | -574.58 bps | 58 | 51.72% | 0.9500 | Bad trade conversion |
| 24m | -655.34 bps | 21 | 57.14% | 0.9439 | Rejected |

Causal history-window walk-forward corrected that conclusion:

| Train window | Causal aggregate return | Vs hold | Fills | Wins/losses | Win rate | Stops | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 12m | -156.52 bps | +1609.94 | 32 | 18 / 14 | 56.25% | 3 | Least-bad |
| 36m | -347.88 bps | +1418.58 | 48 | 23 / 25 | 47.92% | 4 | Secondary candidate |
| 24m | -1313.71 bps | +452.75 | 47 | 22 / 25 | 46.81% | 6 | Reject |
| 6m | -1792.14 bps | -25.68 | 42 | 14 / 28 | 33.33% | 6 | Reject fixed-slice winner |
| 60m | -6043.67 bps | -4277.21 | 239 | 108 / 131 | 45.19% | 31 | Hard reject |

Decision: choose training period by causal walk-forward, not fixed validation. Current default for next One4All screen is 12m; 36m only with health gates; 60m/max-history is blacklisted when labels collapse or buy AUC inverts.

## Market-Breadth-Blacklist

Latest validation-tuned champion:

| Metric | Value |
|---|---:|
| Artifact | `labs/results/all4one_candidate_policy_v2_20260627/round17_block_market1h_breadth/summary.json` |
| Symbols | `ZECUSDT`, `TAOUSDT` |
| Entry gates | `buy>=0.75`, `high_mfe>=0.62`, `stop_risk<=0.70`, `ret_4h>=-180`, predicted peak `>=80` |
| Generic blacklist | Reject when `x_market_ret_1h_mean_bps < -50` and `x_market_breadth_1h < 0.125` |
| Exit | Dynamic stop tighten, target cap 260 bps, stop ceiling 260 bps, min dynamic stop 140 bps |
| Return | +3828.80 bps |
| Vs ZEC/TAO equal-weight hold | +424.70 bps |
| Fills | 87 |
| Wins/losses | 60 / 27 |
| Win rate | 68.97% |
| Realized loss | 4498.12 bps |
| Stops | 16 |
| Max entry gap | 253.92h |

Backward validation on previous 3m with fresh 1y training:

| Policy | Return | Hold comparison | Fills | Wins/losses | Win rate | Realized loss | Stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| No blocker | -1622.72 bps | -495.90 vs ZEC/TAO hold | 59 | 23 / 36 | 38.98% | 5610.58 | 35 |
| Fixed `market-breadth-blacklist` | -1426.11 bps | -299.28 vs ZEC/TAO hold | 31 | 10 / 21 | 32.26% | 3210.58 | 20 |

Decision: latest-window champion is useful but not robust. It reduces loss backward but remains negative, so it must be causally calibrated before any promotion.

## Monthly Regime Momentum Rotation

Rule family:

- Use prior formation-window returns.
- If prior equal-weight market return is positive, buy the prior-window winner for the next monthly window.
- Otherwise no-trade.
- Spot-only, after fees.

Fixed formation tests on two-year universe:

| Formation | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown |
|---|---:|---:|---:|---:|---:|
| 30d | 13 | 8 / 5 | 1421.09 | +132109.23 bps | -5214.28 |
| 45d | 10 | 7 / 3 | 862.05 | +76204.81 bps | -2551.85 |
| 60d | 13 | 9 / 4 | 1933.27 | +183327.05 bps | -2551.85 |
| 90d | 14 | 8 / 6 | 351.09 | +25108.63 bps | -5609.10 |

Causal formation selector:

| Calibration | Windows | Trades | Wins/losses | Final cash from 100 USDT | Compounded return | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| 3m | 18 | 6 | 3 / 3 | 468.86 | +36885.60 bps | -2551.85 |
| 6m | 15 | 9 | 6 / 3 | 868.84 | +76884.02 bps | -2551.85 |
| 9m | 12 | 6 | 4 / 2 | 774.51 | +67450.75 bps | -2551.85 |
| 6m, 80 bps fees | 15 | 9 | 6 / 3 | 828.26 | +72826.00 bps | n/a |

Concentration risk:

- Excluding `ZECUSDT` broke the 6m selector: 100 USDT to 40.16.

Decision: strongest causal slow baseline, but not promoted due to small monthly sample and concentration risk.

## Regime Rotation Generalization And Meta-Selection

Generalized selector searches formation, top-k allocation, market threshold, and minimum selected momentum.

| Dataset/test | Windows | Trades | Wins/losses | Final cash from 100 USDT | Return | Decision |
|---|---:|---:|---:|---:|---:|---|
| 5y volume generalized cal12 | 45 | 15 | 9 / 6 | 451.46 | +35145.86 bps | Best 5y generalized |
| 5y volume generalized cal12, 80 bps | 45 | 15 | 9 / 6 | 413.98 | +31398.04 bps | Fee-stress positive |
| 5y older single-winner cal12 | 45 | 15 | 7 / 8 | 310.40 | +21039.82 bps | Beaten by generalized |
| 27m/15m generalized cal6 | 18 | 10 | 7 / 3 | 596.62 | +49662.14 bps | Positive |
| 27m/15m simple cal6 | 18 | 11 | 7 / 4 | 941.32 | +84132.32 bps | Simpler better |
| 27m/15m simple cal6, 80 bps | 18 | 11 | 7 / 4 | 886.43 | +78643.37 bps | Fee-stress positive |

Meta-selector:

| Selector | Dataset | Result | Decision |
|---|---|---:|---|
| Unguarded meta-selector | 27m/15m cal6 | 100 -> 420.38 USDT | Overfit complex families |
| Guarded meta-selector | 5y cal12 | 100 -> 451.46 USDT | Preserved generalized winner |
| Guarded meta-selector, 80 bps | 5y cal12 | 100 -> 413.98 USDT | Fee-stress positive |
| Guarded meta-selector | 27m/15m cal6 | 100 -> 941.32 USDT | Fell back to simple winner |
| Guarded meta-selector, 80 bps | 27m/15m cal6 | 100 -> 886.43 USDT | Fee-stress positive |
| Edge-gate alternative | Mixed | Protected short dataset only at high edge, hurt 5y | Inferior to hard 12m guard |

Current safer selector policy:

- Disable complex families (`generalized`, `topk_risk`) unless calibration history is at least 12 monthly windows.
- Prefer simple single-winner on shorter histories.

## Regime Rotation Exit Overlay

| Test | Best fixed overlay | Final cash | Return | Max drawdown | Decision |
|---|---|---:|---:|---:|---|
| 5y guarded selector | 2500 bps stop, no target | 504.73 | +40473.14 bps | -2955.10 | Diagnostic only |
| 5y guarded, 80 bps | 2500 bps stop, no target | 463.45 | +36345.12 bps | -3056.13 | Diagnostic only |
| 27m/15m guarded | 1500 bps stop, no target | 946.17 | +84616.56 bps | -1520.00 | Diagnostic only |
| 27m/15m guarded, 80 bps | 1500 bps stop, no target | 891.52 | +79152.45 bps | -1580.00 | Diagnostic only |

Causal exit selection:

| Dataset/test | Causal exit cash | Same-window no-overlay | Decision |
|---|---:|---:|---|
| 5y exit calibration 6 | 353.00 | 408.43 | Rejected |
| 5y exit calibration 12 | 428.32 | 400.13 | Helps but lags fixed diagnostic |
| 27m/15m exit calibration 6 | 694.02 | 978.42 | Rejected |

Decision: do not add an exit overlay yet. Stops can reduce drawdown, but causal stop switching is not robust across datasets.

## Latest 13-Month One4All Snapshot

User request: train past 13 months, leave latest 1 month for DL validation, then convert current test live agent to this strategy.

Training artifact:

- `labs/results/one4all_live_agent_13m12train_1val_20260628/summary.json`

Split:

- Train start: `2025-05-23T15:15:00+00:00`
- Validation: `2026-05-23T21:15:00+00:00` to `2026-06-23T07:45:00+00:00`
- Training rows: 30,000 capped from 105,192 available
- Validation rows: 8,767

Metrics:

| Metric | Value |
|---|---:|
| `buy_auc` | 0.8513 |
| `market_confidence_auc` | 0.8552 |
| `pair_max_mean_auc` | 0.8855 |
| `pair_blacklist_mean_auc` | 0.8654 |
| Best one4all selected rows | 312 |
| Best one4all label win precision | 71.15% |
| Best one4all label recall | 16.96% |

Important decision:

- The DL artifact is research evidence only.
- It was not wired directly as a live trade signal.
- The current paper live agent uses guarded monthly rotation mode with daily public candles, 60-day formation, one paper entry per month, 30-day hold, and 20 bps fees.

Live-test config:

- `config/live-test-15m.yaml`
- `strategy_mode: guarded_monthly_rotation`

Smoke result:

- A one-iteration public-data smoke exited cleanly.
- A later state JSON smoke returned `NO_TRADE` because market guard was negative: `rotation guard no-trade market=-1091.21 bps`.

## Web UI Tooling

This is not a strategy, but it is part of the current research workflow.

| Tooling | Result | Decision |
|---|---|---|
| Local FastAPI dashboard | Added charts for candle/training data, One4All metrics, validation predictions, selectable rotation backtest, live paper-test status | Keep as research UI |
| UI backtest smoke | 2026-01-01 to 2026-06-23, 60d guarded rotation, +2111.94 bps, 2 monthly paper trades, 1 / 1 | Smoke only, not promotion evidence |
| Live state JSON | `labs/results/ui_live_test/live_state.json` | Enables browser polling |
| Duplicate live guard | UI detects external `scripts/live_test_15m.py` process and refuses duplicate start | Safety improvement |

Current URL when server is running:

- `http://127.0.0.1:8000`

## Current Rankings

### Best Validation-Tuned Intraday Profit

`market-breadth-blacklist`

- +3828.80 bps.
- 87 fills.
- 60 / 27 wins/losses.
- 68.97% win rate.
- Failed previous-window validation, so not promoted.

### Best Slow Causal Baseline

Guarded monthly regime rotation:

- 5y cal12 guarded: 100 -> 451.46 USDT.
- 27m/15m cal6 guarded: 100 -> 941.32 USDT.
- Survived 80 bps fee stress on both tested datasets.
- Still not promoted due to monthly sample size, concentration, and drawdown.

### Best One4All Training Window

12m is least-bad under causal window selection:

- -156.52 bps aggregate.
- 32 fills.
- 18 / 14 wins/losses.
- 56.25% win rate.
- Not positive, so not promoted.

### Best High-Win Hard-24h

Avoid-filtered ultra-high-win hard 24h:

- +1249.78 bps.
- 160 fills.
- 73.13% win rate.
- Did not reach 80%.

## Main Rejections

- Old All4One min-loss as a frozen strategy.
- Pure label precision or AUC as the optimization target.
- Best-pair min/+1 0.4% strategy.
- Megamesh standalone.
- Transformer as replacement for LSTM.
- Recent-only One4All training as a fix.
- Target-safe max labels as a fix.
- Hardcoded ADAUSDT or any permanent pair blacklist as a final solution.
- Signal-heavy 2y blacklist model despite better AUC.
- 60m/max-history One4All for current setup.
- Hand-written EV formula as a promotable policy.
- Fixed `market-breadth-blacklist` as a universal rule.
- Causal exit-overlay switching for monthly rotation.

## Required Next Work

1. Build a frozen causal monthly-rotation policy artifact for the live-test UI and paper tester.
2. Add model-health gates before One4All threshold selection:
   - collapsed positive-rate rejection,
   - inverted calibration AUC rejection,
   - high realized-loss rejection,
   - stop-count rejection,
   - calibration-to-validation transfer penalty.
3. Convert One4All outputs toward simulator-realized targets:
   - expected net bps,
   - target-before-stop probability,
   - stop-before-target probability,
   - weak-timeout probability,
   - downside quantile,
   - pair-correctness confidence,
   - replacement opportunity cost.
4. Causally calibrate the `market-breadth-blacklist` condition instead of freezing latest-window thresholds.
5. Retest monthly rotation on more external/older data and with concentration controls.
6. Keep every result paper/research-only until a future explicit safety review changes policy.

## Primary Source Documents

- `docs/research/all-experiments-and-results-2026-06-27.md`
- `docs/experiences/strategy-research-results.md`
- `docs/research/all4one-actual-experiments-results-2026-06-26.md`
- `docs/research/all4one-market-breadth-blacklist-winning-strategy-2026-06-27.md`
- `docs/research/regime-momentum-rotation-baseline-2026-06-27.md`
- `docs/research/regime-rotation-generalization-2026-06-27.md`
- `docs/exec-plans/active/0019-regime-rotation-meta-selector.md`
- `docs/exec-plans/active/0020-regime-rotation-exit-overlay.md`
- `docs/exec-plans/active/0021-live-test-13m-one4all-rotation.md`
- `docs/exec-plans/active/0022-research-live-ui-dashboard.md`
- `docs/experiences/live-agent-13m-one4all-rotation-2026-06-28.md`
- `docs/experiences/research-live-ui-dashboard-2026-06-28.md`

## Final Decision

The project remains a research and paper-testing system. The most credible active direction is guarded monthly regime rotation plus continued One4All research on generic bad-condition detection and simulator-realized outcomes. Nothing here should be interpreted as live trading advice or approval.
