# LSTM Predictable Targets Literature Check

Status: active research guidance

Last updated: 2026-07-06

## Compact Summary

Academic evidence and the current One4All experiments agree: exact local minima and future maxima are weak LSTM targets because they are unstable path extrema, not persistent market states. LSTM-style models are more defensible for short-horizon movement classes, barrier/meta-label outcomes, realized volatility/risk, uncertainty-aware abstention, cross-sectional ranking, and expected-net/downside targets. For this repo, the next One4All model should demote min/max heads to contextual features and prioritize calibrated target-before-stop, expected net bps, loss quantiles, and pair utility ranking.

## Key Results

| Target family | Academic support | Repo evidence | Decision |
|---|---|---|---|
| Exact current min / future max | Turning-point work exists but extrema are fragile and sparse | Best-pair accuracy stayed around 25-29%; future peak MAE stayed around 92-97 bps | Do not make this the primary target |
| Short-horizon movement class | DeepLOB and related LOB models predict movement classes with CNN/LSTM-style temporal modules | Pair sell30 AUC around 0.57-0.62; better than best-pair exact max | Keep as event label, not exact price |
| Triple-barrier / target-before-stop | Triple-barrier labeling aligns labels to tradeable events | First-touch labels fixed the earlier unordered-extrema mismatch | Use as primary classification target |
| Realized volatility / range / downside risk | Volatility forecasting has strong stylized facts; crypto LSTM volatility pooling can work | Tail-loss AUC around 0.56-0.59, modest but useful | Add richer risk/quantile targets |
| Expected net bps | Forecast-to-trade literature says conversion after costs is the hard part | Expected-net heads found first positive sparse pocket, +1478.30 bps over 63 fills | Keep, but calibrate and improve quantiles |
| Uncertainty / abstention | Bayesian dropout and calibration papers support using confidence/uncertainty to avoid bad trades | Edge broke when widened from sparse to high coverage | Add calibration split and abstention gates |
| Cross-sectional ranking | DeepFolio/portfolio literature predicts relative allocation/risk, not exact tops | Single best-pair class remained weak | Rank pairs by expected utility, not highest future peak |

## Evidence

- One4All after-min outcome-head experience: `docs/experiences/one4all-after-min-outcome-heads-lstm-2026-06-28.md`
- Outcome-head risk-strong summary: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/summary.json`
- Outcome-head risk-strong sweep: `labs/results/one4all_after_min_outcome_heads_12m3m_riskstrong_20260628/outcome_head_top_confidence_exit_simulations.csv`
- DeepLOB: https://arxiv.org/abs/1808.03668
- BDLOB uncertainty / position sizing: https://arxiv.org/abs/1811.10041
- Triple-barrier OHLCV LSTM: https://arxiv.org/abs/2504.02249
- Crypto volatility LSTM / rough volatility: https://arxiv.org/abs/2311.04727
- Forecast-to-trade with transaction costs: https://arxiv.org/abs/2606.00060
- Neural network calibration: https://arxiv.org/abs/1706.04599
- Deep learning financial time-series survey: https://arxiv.org/abs/1911.13288
- Risk-adjusted deep learning benchmark: https://arxiv.org/abs/2603.01820
- Turning-point prediction background: https://arxiv.org/abs/1209.0127

## Academic Notes

- DeepLOB-style work frames the task as short-horizon price-movement classification from sequence/order-book structure, not exact high/low prediction.
- BDLOB shows uncertainty can be useful for position sizing and avoiding unnecessary trades, which matches the need for abstention-heavy One4All selection.
- Triple-barrier work supports labels based on profit barrier, stop barrier, and time barrier. This is closer to trade execution than unordered future max/min labels.
- Volatility/risk targets are more natural for sequence models because volatility clusters and has persistence; exact local extrema are high-variance order statistics.
- Forecast-to-trade evidence says even usable forecasts can fail after costs unless filtered by expected magnitude and turnover.
- Calibration work warns that neural probabilities are often miscalibrated; raw LSTM confidence should not be used as a trade gate without a calibration slice.

## What This Means For Quantbot

- Treat `after_min_candidate` as a state/feature or coarse gate, not as the main prediction objective.
- Replace "which pair will be max" with "which pair has highest calibrated expected utility after fees and tail risk."
- Primary heads should be:
  - `target_before_stop_30bps_4h`
  - `expected_net_bps_4h`
  - `net_bps_quantile_10/50/90`
  - `tail_loss_probability_80/120/180bps`
  - `realized_range_or_volatility_4h`
  - `pair_expected_utility_rank`
  - `uncertainty_or_abstain_score`
- Keep future peak as a weak auxiliary target only if it helps target sizing; do not select trades by highest raw predicted peak.

## Decision

Stop trying to make exact min/max the central supervised signal. The next One4All iteration should be a calibrated after-min expected-utility model with distributional net-bps and tail-risk heads. This is the academically defensible path and also matches the repo's actual validation evidence.

## 2026-07-06 Follow-Up: Best Post-Minimum Predictable Point

Question: what is the best predictable point after a minimum or near-minimum, and which ML algorithm should model it?

Answer: the defensible point is not the exact trough and not the first candle after a hindsight low. Use the earliest causally observable post-trough confirmation that is still close to the rolling low and whose future path can be labeled by execution-aware utility:

- candidate state: price within a fixed bps distance of a trailing/rolling low, with the low already observable from past data only;
- confirmation: positive reversal evidence such as reclaim of short moving average/VWAP, higher-low micro-pattern, positive order-flow imbalance, or volatility/range expansion after compression;
- label: `target_before_stop_with_timeout` after fees and slippage, plus expected net bps and downside quantiles;
- action: abstain unless calibrated expected utility clears fee, spread, slippage, and tail-risk buffers.

Academic/professional source check:

- Turning-point prediction exists, including SVR over Fourier-enriched price histories, but it targets local extrema/timing and is fragile for execution.
- Triple-barrier labels are a better fit than exact extrema because the label is a tradeable path event: profit barrier, stop barrier, or timeout.
- Recent BTC walk-forward evidence found that naive sign forecasts fail after 10 bps costs, while cost-aware filters and XGBoost-style tabular models were descriptively strongest among XGBoost/LSTM/iTransformer.
- DeepLOB-style CNN/LSTM is appropriate only when prospective limit-order-book/order-flow data and realistic fill modeling exist; candle-only experiments here have already reached a rejection boundary.
- Neural probabilities require calibration before thresholding because modern neural nets are often miscalibrated.

Recommended algorithm stack for Quantbot:

1. Primary candidate generator: deterministic causal rule for "near rolling low plus confirmation", not ML.
2. Main ML model for candle/OHLCV features: calibrated LightGBM/CatBoost/XGBoost classifier/regressor over tabular features.
3. Output heads: probability of target-before-stop, expected net bps, q10/q50/q90 net bps, stop/timeout probability, and abstain score.
4. If using sequence data: small TCN/GRU/LSTM only as a challenger or feature encoder; require it to beat the tree model in purged walk-forward validation.
5. If using prospective L2 data: DeepLOB-style CNN/LSTM or compact temporal convolution over order-flow imbalance, but only with paper-only execution and reconciliation.

Decision: the next post-minimum experiment should be a meta-label/utility model over causally confirmed near-low candidates. Prefer calibrated gradient-boosted trees first. Do not train another model to imitate hindsight centered minima or exact future peaks.

## Next Action

- Add distributional net-bps heads or quantile losses to the current after-min outcome-head trainer.
- Split the latest 3m validation into calibration and unseen validation, then calibrate expected utility and abstention thresholds before evaluating.
- Report both sparse-champion and 2+/day profiles, but only consider promotion if the 2+/day profile is positive after fees and beats hold/no-trade.
