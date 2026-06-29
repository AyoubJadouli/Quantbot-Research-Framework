# ExecPlan 0011 Dynamic Trend Research

Objective: evaluate academically motivated, non-ML dynamic trend-following rules on the same recent validation data used by the permissive ML controller.

Scope:
- rule-only time-series momentum / trend-following strategy;
- dynamic trailing stop based on observed peak and ATR-style volatility;
- YAML-controlled search profiles;
- compact validation backtests with buy-and-hold comparison;
- paper-only approval path through existing risk/compliance/execution gates.

Non-goals:
- no live trading;
- no shorting, margin, futures, lending, or mainnet order path;
- no claim that validation optimization proves future profitability;
- no ML model training or inference.

Safety constraints:
- strategies emit `SignalProposal` only;
- `ApprovedPaperOrder` remains the only route to `BrokerPort`;
- unknown/rejected paper orders are reported;
- validation-selected parameters are treated as overfit-prone research evidence.

Evidence:
- Literature basis: time-series momentum, cryptocurrency trend following, liquidity/momentum, and adaptive trend-following research.
- Added `DynamicTrendFollowingStrategy` and `DynamicTrendConfig`.
- Added `config/dynamic-trend.research.yaml`.
- Added CLI command: `quantbot research dynamic-trend`.
- SOL/USDT latest 3-month validation, best profile `six_hour_trend_atr_stop`: `119` fills, `-41.88033399999958 bps`, max drawdown `87.50594879240236 bps`, buy-and-hold `-1834.0175302341067 bps`, improvement vs hold `1792.1371962341073 bps`.
- Result: dynamic trend following beats buy-and-hold in the downtrend validation window but does not beat no-trade.
