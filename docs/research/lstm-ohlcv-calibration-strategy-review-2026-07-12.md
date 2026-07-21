# LSTM OHLCV Strategy And Calibration Review

Date: 2026-07-12

Status: research conclusion; no profitable frequent-trading strategy established

## Executive Answer

The strongest defensible LSTM-dependent design is not next-candle direction prediction. It is a
**selective policy-outcome model**:

1. A fixed causal Spot policy creates candidate entries and fully specifies exit/timeout/stop rules.
2. A unidirectional LSTM reads only completed past OHLCV sequences and predicts the distribution of
   that policy's **net** return after the 21-bps completed-cycle cost.
3. A strictly later, purged calibration window corrects probability overconfidence and forecast
   residuals. Temperature/Platt scaling can calibrate binary win probabilities; rolling conformal
   residuals can correct q10/downside forecasts under drift.
4. The decision layer includes cash and trades only when the calibrated downside bound exceeds
   zero plus a predeclared execution margin. Wrong predictions are added to the next rolling
   calibration window; they are never used to rewrite the already-scored backtest.

This architecture can abstain and can evaluate multiple opportunities per day, but neither the
literature nor this repository establishes that it can deliver multiple winning trades every day.
That requirement is not scientifically supportable as a guarantee.

## Academic And Industry Evidence

- Bysik and Slepaczuk (2026) test BTC/USDT hourly XGBoost, LSTM, and iTransformer models over 27
  walk-forward folds. Naive forecast-to-trade conversion fails at 10 bps; a cost-aware magnitude
  filter reduces turnover and restores profitability in selected configurations. XGBoost is the
  strongest reported long-only model, while bootstrap evidence does not establish dominance. This
  supports cost-aware abstention, not a claim that LSTM is required or frequent wins are available:
  https://arxiv.org/abs/2606.00060
- Fischer and Krauss (2018) report LSTM equity-direction value historically, but profitability
  fluctuates around zero after costs in the later sample. The learned pattern resembles
  high-volatility short-term reversal: https://doi.org/10.1016/j.ejor.2017.11.054
- Hamayel and Owda (2022) report modest average directional accuracy and higher accuracy for the
  highest-confidence subset; the profitable portfolio is daily and long-short across many assets.
  That mechanism cannot be copied into this long-only Spot project, but supports ranking plus
  abstention: https://doi.org/10.1016/j.jfds.2022.12.001
- Guo et al. show that neural networks are often miscalibrated and temperature scaling is a strong
  simple post-hoc baseline. This is general classification evidence, not trading-profit evidence:
  https://proceedings.mlr.press/v70/guo17a.html
- Xu and Xie develop conformal prediction intervals for dependent time series, while online
  conformal work adapts coverage under systematic errors and shift. This supports rolling residual
  calibration rather than IID error assumptions: https://arxiv.org/abs/2010.09107 and
  https://arxiv.org/abs/2307.16895
- Official Binance documentation exposes commissions and their calculation. Enterprise-quality
  execution uses actual commissions, spread, slippage, latency, and fills; fixed 21 bps is only the
  requested backtest assumption:
  https://github.com/binance/binance-spot-api-docs/blob/master/faqs/commission_faq.md

Public enterprise evidence does not reveal a reproducible proprietary LSTM strategy with guaranteed
daily wins. Transferable practices are chronological governance, separate calibration, execution-
cost gates, drift monitoring, shadow/paper rollout, and fail-closed cash.

## Precision Definition

| Quantity | Correct interpretation |
|---|---|
| Directional accuracy | Fraction of labels classified correctly; can be dominated by class balance |
| Calibration | Predictions near probability `p` should realize near `p`; assess Brier, log loss, ECE, and reliability by time/regime |
| Selected-trade precision | Fraction of executed paper trades with net return above zero after 21 bps |
| Economic success | Positive compounded net return with acceptable drawdown, concentration, turnover, and stability |

A useful target is `P(policy_net_return > 0)` plus calibrated net-return quantiles. High hit@1 is
insufficient because it can condition on an opportunity existing and ignore cash and loss magnitude.

## Backtest Audited

The closest implementation is the canonical four-hour-extrema shared ten-pair LSTM. It uses causal
one-minute OHLCV, chronological rolling fits, a later April policy-selection month, next-open paper
execution, and exactly 10.5 bps on entry plus 10.5 bps on exit. It reports Brier/ECE and q10/q50/q90
coverage. Artifact: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/summary.json`.

| Profile, May-June 2026 | Cost | Trades | Wins / losses | Trades/day | Compounded return | Ending 100 USDT |
|---|---:|---:|---:|---:|---:|---:|
| Frozen LSTM active diagnostic | 21 bps | 4 | 2 / 2 | 0.066 | -20.61 bps | 99.79 |
| Causal higher-cadence baseline | 21 bps | 423 | 197 / 226 | 6.93 | -6,596.26 bps | 34.04 |
| Operational cash | 21 bps | 0 | 0 / 0 | 0 | 0 bps | 100.00 |

April rejected all 27 policies at the stricter 31-bps selection cost. The best row made 25 trades
and lost 256.71 compounded bps, so May-June activity is diagnostic only. Aggregate entry hit@1 was
about 94%, yet selected trading lost. q10 coverage was 17.57% in April, 9.62% in May, and 17.81% in
June versus nominal 10%, while selection-level evidence was only four trades. Apparently precise
predictions therefore failed economically.

## Recommended Next Experiment

Do not retune exact extrema, epochs, LSTM width, or thresholds on April-June. On reserved prospective
data, pre-register one comparison:

- Predict realized net return of a fixed causal policy for every candidate, including timeout
  severity: `P(net > 0)`, expected net, and q10/q50/q90.
- Compare a small LSTM with logistic and XGBoost baselines; LSTM must show incremental value.
- Fit Platt/temperature and one-sided rolling conformal residual correction only on a later
  calibration partition, purged/embargoed by the maximum holding horizon.
- Trade one fully funded long Spot slot only when calibrated q10 clears 21 bps plus a declared
  slippage margin; otherwise cash. Never force a daily quota.
- Use untouched chronological folds, next-open execution, identical trades at 21/31/51 bps,
  selected-trade precision intervals, compounded return, drawdown, concentration, and turnover.

Until that prospective test is positive, the evidence-backed action is `NO_TRADE`.
