# Gurgul-Inspired Daily Minimum-Buy / Maximum-Sell Evaluation

Date: 2026-07-14

Decision: rejected for promotion; operational `NO_TRADE`

## Outcome

The requested paired strategy was implemented and tested: forecast the next day's local minimum
and local maximum separately, buy BTC or ETH after an unopposed minimum forecast, and sell only
held Spot inventory after an unopposed maximum forecast. Across 15 model/window profiles, the
seven-fold selection procedure froze 14-day histogram gradient boosting and a common 0.80
minimum/maximum probability threshold. It then lost 44.30% on the untouched one-year holdout at
31 bps per completed cycle, versus a 41.20% loss for buy-and-hold. The research gate failed.

## What The Paper Actually Does

Gurgul, Lessmann, and Härdle define separate daily binary local-minimum and local-maximum targets
over symmetric plus/minus 7-, 14-, and 21-day windows. Their next-day policy buys when the minimum
probability crosses a common threshold without a simultaneous maximum signal, sells under the
symmetric rule, and otherwise preserves state. They compare Logit, XGBoost, MLP, LSTM, and TFT
with seven expanding rolling folds and multimodal financial, blockchain, and text/social inputs.
The published trading comparison does not charge transaction costs.

Primary sources:

- [International Journal of Forecasting article](https://www.sciencedirect.com/science/article/pii/S0169207025000147), DOI `10.1016/j.ijforecast.2025.02.007`
- [Author manuscript/full text on arXiv](https://arxiv.org/html/2311.14759)

## Local Experimental Contract

The local reproduction deliberately copies the causal/economic structure, not unsupported data:

- BTCUSDT and ETHUSDT daily public Binance Spot candles, 2021-06-01 through 2026-07-01.
- Forty-five causal OHLCV/activity/technical inputs and 14-day sequences.
- Centered next-day extrema labels for 7, 14, and 21 days with full label-horizon purging.
- Logistic, installed histogram gradient boosting, MLP, LSTM, and a TFT-inspired recurrent
  attention proxy. HGB and the TFT proxy are explicitly not exact XGBoost/TFT implementations.
- Seven expanding quarterly tests from October 2023 through June 2025, a final April-June 2025
  calibration, and a sealed July 2025-June 2026 holdout.
- Completed-day decisions execute only at the next daily open. The simulation starts in cash,
  uses two independent 50/50 sleeves, never shorts or borrows, and liquidates at the terminal open.
- Primary completed-cycle cost 31 bps, stressed at 21 and 51 bps.

## Validation Selection

The frozen winner was the 14-day HGB proxy:

| Measure | Result |
|---|---:|
| Positive absolute-return folds | 6 / 7 |
| Positive excess-vs-hold folds | 3 / 7 |
| Completed cycles | 23 |
| Median fold return | +1,408.07 bps |
| Compounded fold return | +7,393.03 bps |
| Median excess versus buy-and-hold | -1,859.61 bps |
| Mean minimum average precision | 0.4724 |
| Mean maximum average precision | 0.2027 |

This met the frozen absolute-return/support gate. It did not demonstrate robust relative value:
four folds underperformed buy-and-hold, and two inner threshold calibrations did not meet their
calibration pass condition. The later rejection therefore agrees with warning signs already
visible in validation.

## Untouched Holdout

The final April-June 2025 calibration selected threshold 0.80 with four winning cycles and
+5,060.09 bps. The frozen profile was then evaluated once from 2025-07-01 through 2026-06-30:

| Round-trip cost | Strategy return | Buy-and-hold return | Difference | Cycles | Wins/Losses | Max drawdown |
|---:|---:|---:|---:|---:|---:|---:|
| 21 bps | -44.10% | -41.14% | -2.96% | 7 | 1/6 | 51.54% |
| 31 bps | -44.30% | -41.20% | -3.10% | 7 | 1/6 | 51.69% |
| 51 bps | -44.70% | -41.32% | -3.38% | 7 | 1/6 | 51.98% |

Minimum/maximum holdout ROC AUC was 0.8742/0.8962, but average precision was only
0.1341/0.1158 at 2.98%/2.13% prevalence. The disconnect is decisive: ranking rare extrema does
not ensure that the delayed buy/hold/sell sequence captures profitable moves.

## Interpretation

The model was often directionally able to rank rare extrema, yet its stateful transactions were
late or wrong during the holdout decline. Because the 21-bps stress still lost 44.10%, transaction
costs cannot explain away the failure. The positive validation headline was also flattered by
absolute-return selection in bullish quarters; relative performance was negative at the median.

This is not an exact paper replication. The local history is shorter, folds are quarterly, and
the paper's multimodal data and exact XGBoost/TFT libraries are absent. Those limitations prevent
a claim about the paper's full specification, but they do not rescue this tested OHLCV-only
strategy.

## Artifacts And Reproduction

- Config: `config/gurgul-paired-extrema.research.yaml`
- Runner: `scripts/run_gurgul_paired_extrema.py`
- Research module: `src/quantbot/research/gurgul_extrema.py`
- Tests: `tests/unit/test_gurgul_extrema.py`
- Corrected artifact root: `labs/results/gurgul-paired-daily-extrema-20260714-portable/`
- Summary: `labs/results/gurgul-paired-daily-extrema-20260714-portable/summary.json`
- CV profiles/folds: `cv-profile-comparison.csv`, `cv-folds.csv`
- Holdout: `holdout-predictions.csv`, `holdout-daily-{21,31,51}bps.csv`, and
  `holdout-events-{21,31,51}bps.csv`
- Reloadable final models: `models/`

The model reload audit reproduced all stored holdout probabilities to within
`1.12e-16`. The config and 124-file source manifest hashes match the summary. Every output remains
research-only with `trade_authorized=false`, `deployment_ready=false`, and operational
`NO_TRADE`. Eight focused tests, Ruff, strict mypy, architecture/import-boundary checks, focused
Bandit, and the repository secret scan pass. The full repository run has 680 passing tests and one
unrelated existing UI failure because its optional 5-minute candle fixture is absent locally.

## Conclusion

The requested minimum-buy/maximum-sell strategy has been tested under causal next-open execution
and realistic Spot costs. It does not maximize gain: it loses materially, underperforms
buy-and-hold, and fails the holdout gate. Do not retune it on this consumed period. Any future
version needs a pre-registered excess-return gate and genuinely new data, preferably with targets
that learn executable policy value rather than geometric extrema alone.
