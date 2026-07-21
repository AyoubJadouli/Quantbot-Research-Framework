# Order-Book Stability DL Strategy

Status: active prototype, not trained, not promoted

Last updated: 2026-07-01

## Compact Summary

Implemented a research-only order-book stability strategy interface and real-time public-depth paper simulator for the requested 10-pair deep-learning idea. The code consumes validated model outputs for stable-market probability, 4h +40 bps exit viability, pair score, and expected stable-phase range, then emits only `SignalProposal` objects. The simulator refreshes a Rich terminal screen, uses public Binance order-book snapshots, and defaults to a transparent shadow model until a real L2 DL model exists. No real DL model was trained and no L2 replay backtest was run, so the decision is prototype-only.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Unit behavior test | N/A | N/A | N/A | N/A | N/A | 3 focused tests passed for fail-closed model readiness, entry/exit phase state, and 10-pair selection. |
| One-tick live simulator smoke | 2026-06-30 public depth snapshot | N/A | N/A | 0 | 0/0 | Fetched 10 public depth books, wrote state JSON, and stayed `NO_TRADE` during warmup because no candidate met the 50 bps range gate yet. |
| 1m OHLC optimistic upper bound | 2026-04-01 through 2026-06-30 | -69.28% net; -9.17% without fees | N/A | 542 | 291/251 | 100.00 to 30.72 USDT; 53.69% target rate; 69.40% max drawdown. Negative despite perfect spread/depth, touch fills, no queue, no slippage, and no partial fills. |

## Evidence

- Strategy: `src/quantbot/strategy/orderbook_stability.py`
- Real-time simulator: `scripts/simulate_orderbook_stability_live.py`
- Simulator config: `config/orderbook-stability-sim.example.yaml`
- Tests: `tests/unit/test_orderbook_stability_strategy.py`
- ExecPlan: `docs/exec-plans/active/0032-orderbook-stability-dl-strategy.md`
- Command: `python -m pytest -o addopts='' tests/unit/test_orderbook_stability_strategy.py`
- Smoke command: `PYTHONPATH=src python scripts/simulate_orderbook_stability_live.py --iterations 1 --no-screen --state-json /private/tmp/orderbook-stability-state.json`
- Three-month proxy runner: `scripts/backtest_orderbook_stability_proxy.py`
- Three-month proxy core: `src/quantbot/research/orderbook_stability_proxy.py`
- Three-month summary: `labs/results/orderbook-stability-proxy-2026-04-01_2026-06-30/summary.json`
- Three-month trades: `labs/results/orderbook-stability-proxy-2026-04-01_2026-06-30/trades.csv`
- Three-month command: `PYTHONPATH=src python scripts/backtest_orderbook_stability_proxy.py --start 2026-04-01 --end 2026-06-30`

## Parameters And Assumptions

- Entry proposal offset: 20 bps below stable reference price.
- Exit target: 40 bps above executed or proposed entry price.
- Future horizon: 4h.
- Pair universe considered per decision: first 10 candidate rows.
- Stable phase minimum expected range: 50 bps.
- Model readiness is mandatory; missing or unready model output fails closed.
- Strategy remains paper/research-only and does not model queue priority or create broker-native orders.
- Real-time simulator fill rule: buy fills only when best ask reaches the passive buy limit; sell fills only when best bid reaches the +40 bps target, or closes at best bid after the 4h timeout.

## What Worked

- The existing `SignalProposal` interface was enough to represent the staged idea without crossing execution boundaries.
- The strategy can use precomputed DL columns or an injected predictor, making it compatible with a future trained order-book model.
- Pair selection rejects candidates with wide spread, bad book, weak stability probability, weak exit probability, weak pair score, or expected range below 50 bps.
- The simulator can run in screen mode or no-screen mode and write JSON state for UI/debugging.

## What Failed

- No actual deep order-book model exists yet for these targets.
- No validation exists for passive fill probability at 20 bps below a stable reference price.
- No queue-position, missed-fill, or adverse-selection evidence exists, so this cannot override the prior rejection of deep LOB-first/passive market-making as a P0 production direction.
- The current simulator model is not deep learning; it is a transparent order-book shadow proxy used only to exercise the paper workflow until a trained L2 model is available.
- Binance's official Spot archive had klines, trades, and aggregate trades but no historical depth stream. The three-month test therefore used one-minute OHLC and optimistically assumed perfect spread/depth, limit fills on low/high touch, no queue, no slippage, no partial fills, and no same-minute decision/fill or entry/target lookahead.
- `REUSDT` existed for only 17,880 minutes and was absent for the first 78 days; `MEGAUSDT` had 88,620 minutes. The other eight pairs had all 131,040 requested minutes.

## Three-Month Falsification Result

- Submitted buys: 1,090; filled: 542; expired: 548; fill rate: 49.72%.
- Target exits: 291; four-hour timeout exits: 251; target rate: 53.69%.
- Target trade net result: +19.94 bps after fees.
- Average timeout result: -69.68 bps after fees.
- Average across all trades: -21.56 bps; median: +19.94 bps.
- Break-even target rate at the observed win/loss sizes: 77.75%, far above the observed 53.69%.
- Every calendar month was negative; the no-fee compounded result was still -9.17%.

## Decision

The requested fixed +40 bps/four-hour policy is rejected in its current form by the optimistic upper-bound test. Do not interpret this as a valid L2 backtest, but because optimistic assumptions still lost heavily, do not spend on deep-model training before redesigning the payoff, timeout, or entry filter and rerunning the falsification stage.

## Next Action

- Redesign the trade payoff and timeout-loss control, then rerun the cheap OHLC falsification stage. Collect prospective L2 data only for variants that remain positive after fees in the upper-bound test.
