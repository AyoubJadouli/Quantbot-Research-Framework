# ChronosEdge 40

ChronosEdge 40 is a paper-only dynamic-interval strategy experiment. It asks a narrower question
than exact price forecasting: given information available at a five-minute candle close, which
first-touch policy has the best chance of realizing at least 40 bps gross within 15 minutes to
4 hours?

## Outputs

The shared model produces six outputs for each screened pair:

- probability that a fee-aware winning interval exists;
- dynamic holding limit from 15, 30, 45, 60, 120, 180, or 240 minutes;
- dynamic take profit from 40, 50, 60, 80, or 100 bps;
- dynamic stop loss from 20, 30, 40, 60, or 80 bps;
- expected maximum price excursion in the selected interval, in bps;
- expected net result of the oracle-selected interval, in bps.

The future maximum is an auxiliary training target. It is not available to the live decision and
is never used as an observed input.

## Label And Execution Semantics

Features use only current and historical candles. Entry is the next five-minute candle open.
Every horizon/TP/SL combination is evaluated by event order. If stop and target touch within the
same candle, the stop is recorded first. A timeout exits at the selected horizon close. The label
subtracts 20 bps round-trip fees, requires at least 40 bps gross TP, and marks a row viable only
when the target is actually first and net profit is at least 19 bps.

The research oracle chooses the highest realized net result and uses the shorter holding period
to break ties. The fitted model sees only causal features and must predict that oracle policy.

## Chronological Protocol

| Stage | Period |
|---|---|
| Train | 2025-03-01 through 2026-02-28 |
| Validation | 2026-03-01 through 2026-03-31 |
| Test/backtest | 2026-04-01 through 2026-06-30 |

Four hours are purged before each boundary. The validation month selects only the probability
threshold. The three-month test remains untouched until that threshold and all model parameters
are frozen.

## Important Limitations

This is candle-resolution research, not an order-book fill simulation. A candle cannot reveal
intrabar event ordering, queue position, adverse selection, or slippage, so the simulator uses
conservative same-bar collision handling but can still overstate execution quality. No model can
guarantee 40 bps. ChronosEdge must default to `NO_TRADE` when its artifact, feature schema, data,
or prediction contract is unavailable.

## Experiment Result: 2026-07-01

The requested 16-month experiment completed with 420,768 five-minute bars and no missing days.
The model trained on 315,216 purged rows, validated on 26,640 rows, and preserved 78,480 rows for
the final three-month test.

The viability head reached only 0.5887 ROC AUC and 0.6200 average precision in validation. Dynamic
policy prediction was also weak: 21.80% horizon accuracy, 36.43% TP accuracy, 25.50% SL accuracy,
and 42.17 bps future-max MAE on viable rows.

Every active validation threshold lost money. The capital-preserving selector therefore froze a
1.0 threshold, producing `NO_TRADE`, 0 bps return, and 0 bps drawdown in the untouched test. For
diagnostic purposes only, the least-bad active validation threshold (0.675) lost 1,250.80 bps over
69 test trades, averaged -19.19 bps per trade, and achieved the 19-net-bps goal on 19 trades
(27.54%).

Decision: reject active deployment. The labels demonstrate hindsight opportunity, not causal
predictability. The saved checkpoint is intentionally inactive and exists to reproduce the
negative result.

## Fine-Tuning Result: 2026-07-01

A second experiment treated April-June as calibration data and compared four causal input sets
against 243 output profiles each. The original 33-feature input won; removing calendar features,
using only short-term inputs, or using only risk/regime inputs did not improve it.

The best calibration profile accepts probabilities at or above 0.653 and excludes predictions
above 80 bps TP, 60 bps SL, or 120 minutes. It returned +243.85 bps over 14 trades, with 9 trades
reaching at least 19 net bps, a 64.29% goal win rate, +17.28 average net bps, and 50 bps maximum
drawdown. April returned +56.13 bps, May -0.19 bps, and June +186.86 bps. The same profile lost
66.15 bps in March.

This does not reverse the deployment rejection. V1 had already exposed April-June, and the profile
was selected for performance on those same months. The separate candidate artifact therefore has
`deployment_ready=false`; the frozen operational checkpoint remains `NO_TRADE` until later
prospective data provides a clean holdout.

## Flattened Multi-Timeframe Result: 2026-07-01

The requested non-LSTM representation was implemented with five completed lags from 1m, 5m,
15m, 1h, 1d, and 7d. Each timeframe contributes lagged OHLC distance from decision close, volume
distance from its rolling median, return, RSI, ATR, EMA gap, MACD histogram, Bollinger position
and width, realized volatility, and volume z-score. The final matrix contains 420 market columns
plus three symbol columns.

Training used 315,216 rows after six months of one-minute warmup and the same 12-month chronology.
The best April-June calibration profile lost 39.15 bps over 10 trades, averaged -3.82 net bps,
and reached the 19-net-bps goal on four trades. Viability ROC AUC was 0.6012 and average precision
was 0.5744.

Decision: keep the flattened builder and checkpoint as a baseline, but reject the candidate. More
lagged indicators did not fix the ex-post oracle-policy target or independent output-head problem.

## GRU, LSTM, And Transformer Comparison: 2026-07-01

Three matched sequence encoders consumed the same tensor of six timeframes, five completed lags,
and fourteen features. They shared scaling, symbol context, multi-task heads, loss weights, five
CPU epochs, 52,536 strided training windows, 26,640 March validation rows, and 78,480 comparative
April-June rows.

GRU achieved the best March viability discrimination at 0.5886 ROC AUC and 0.6220 average
precision, ahead of LSTM at 0.5859/0.6176 and Transformer at 0.5851/0.6172. Every active March
profile was negative: GRU -360.23 bps, LSTM -355.22 bps, and Transformer -292.93 bps. All frozen
models therefore selected `NO_TRADE` for April-June.

Active diagnostics remained negative in the comparative period. Transformer was worst at
-370.70 bps; GRU and LSTM traded only two and four times and lost 58.41 and 56.66 bps. Changing
the temporal encoder did not solve weak viability discrimination or the oracle-policy target.

## GRU Architecture Refinement: 2026-07-01

Nine GRU variants kept the same `[6, 5, 14]` input and outputs while changing width, depth,
directionality, encoder sharing, temporal pooling, timeframe fusion, and residual paths. Learned
pooling materially improved March trading results. The best variant used two 64-wide GRU layers,
learned temporal attention, timeframe attention, and a projected-input residual connection.

Its March-selected profile returned +71.79 bps over 14 trades at threshold 0.693, with six goal
wins. Frozen April-June evaluation then lost 84.59 bps over 13 trades. All test entries occurred
in June, on BTCUSDT, with a 15-minute predicted horizon; eight stopped, four timed out, and only
one hit its target.

Decision: reject promotion. This is the best March GRU architecture found, not a robust strategy.
Further architecture changes based on April-June would contaminate the comparative test.
