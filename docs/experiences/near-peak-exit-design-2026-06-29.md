# Near-Peak Exit Design

Status: active research guidance

Last updated: 2026-06-29

## Compact Summary

To make more winning trades and sell nearer the peak, do not ask one LSTM to predict exact min and exact max. Split the problem into entry utility and exit continuation. The entry model should rank after-min candidates by calibrated expected utility after fees and downside risk. The exit model should run after entry at each 5m bar and answer: "is the expected value of waiting higher than selling now?" This turns near-peak selling into an optimal-stopping / continuation-value problem instead of an exact peak prediction problem.

## Key Ideas

| Problem | Better formulation | Why |
|---|---|---|
| More winning trades | Entry utility: `P(win)*upside - P(loss)*downside - tail_penalty - fees` | Filters low-quality +30 bps candidates that hide large timeout risk |
| Sell near peak | Exit continuation: sell when remaining expected upside is smaller than giveback risk | Peak itself is unknowable; continuation value is learnable |
| Avoid selling too early | Predict remaining MFE / probability of additional upside | Keeps winners open while momentum and range remain favorable |
| Avoid round-tripping winners | Predict giveback probability and downside quantile from current open-trade state | Locks profit before local reversal risk dominates |
| Choose best pair | Rank by expected risk-adjusted utility, not highest future high | Highest peak is noisy and weakly predicted |

## Proposed Labels

Entry labels at candidate time:

- `target_before_stop_30bps_4h`
- `expected_net_bps_4h`
- `net_bps_q10/q50/q90_4h`
- `tail_loss_probability_80/120/180bps`
- `pair_expected_utility_rank`

Exit labels for every 5m bar after entry until 4h:

- `current_net_bps`
- `future_best_net_from_now_bps`
- `remaining_upside_bps = future_best_net_from_now_bps - current_net_bps`
- `near_peak_now = current_net_bps >= future_best_net_from_now_bps - peak_tolerance_bps`
- `continue_good = remaining_upside_bps > giveback_risk_bps + min_increment_bps`
- `giveback_30/60/100bps_if_continue`
- `exit_regret_bps = future_best_net_from_now_bps - realized_exit_net_bps`

## Proposed Policy

1. Entry model selects at most one pair using calibrated utility:
   `utility = expected_net_bps - lambda_tail * tail_probability * tail_loss_bps - lambda_uncertainty * uncertainty`.
2. After entry, an exit model scores each 5m bar:
   `hold_value = predicted_remaining_upside - predicted_giveback_risk - time_decay_penalty`.
3. Sell when any condition is true:
   - `near_peak_probability >= threshold`
   - `hold_value <= 0`
   - trailing stop from MFE is hit
   - hard 4h timeout is reached
4. Track peak quality with:
   - `mfe_capture_ratio = realized_exit_net_bps / max_trade_mfe_net_bps`
   - `exit_regret_bps = max_trade_mfe_net_bps - realized_exit_net_bps`
   - `win_rate`
   - `avg_trade_bps`
   - `return_bps`
   - `fills/day`

## Academic Context

- Optimal stopping literature frames selling as a sequential "continue or stop" decision, not a one-shot max prediction.
- Trailing-stop work supports combining a profit target / liquidation rule with a trailing protection rule.
- Triple-barrier labeling supports target/stop/time labels for entries.
- Forecast-to-trade evidence supports optimizing after costs, not just forecast accuracy.
- Calibration evidence warns not to trust raw neural confidence for entry/exit thresholds.

## Evidence Links

- Optimal trading with trailing stop: https://arxiv.org/abs/1701.03960
- Optimal mean-reversion trading with stop-loss exit: https://arxiv.org/abs/1411.5062
- Optimal stopping and technical analysis: https://arxiv.org/abs/1707.05253
- Triple-barrier OHLCV labeling: https://arxiv.org/abs/2504.02249
- Forecast-to-trade with transaction costs: https://arxiv.org/abs/2606.00060
- Neural calibration: https://arxiv.org/abs/1706.04599
- Current outcome-head evidence: `docs/experiences/one4all-after-min-outcome-heads-lstm-2026-06-28.md`

## Decision

The next implementation should add an exit-continuation dataset and model. Entry remains after-min expected utility. Exit becomes a sequential optimal-stopping policy that maximizes MFE capture while limiting giveback. Do not try to solve near-peak selling by predicting the exact future maximum candle.

## Next Action

- Build `open_trade_exit_rows.csv` from accepted candidate paths: one row per entry/pair/5m step until 4h.
- Train an exit-continuation model with labels for near-peak-now, remaining upside, and giveback risk.
- Backtest entry plus continuation exit against fixed target, predicted peak target, and trailing stop baselines.
