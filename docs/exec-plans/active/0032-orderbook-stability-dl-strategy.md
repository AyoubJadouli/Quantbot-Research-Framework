# ExecPlan 0032: Order-Book Stability DL Strategy

Status: active, prototype implemented, not trained or promoted

Date: 2026-06-30; updated 2026-07-01

## Goal

Create a research-only strategy prototype that uses order-book-derived model outputs to select one of 10 pairs, detect a stable 4h future market phase, propose a buy 20 bps below the stable reference price, and propose a sell 40 bps above the executed entry price only when the same model says the target is viable within the next 4h.

## Safety Constraints

- Research and paper-only.
- No Binance mainnet order endpoint, credential path, broker-native request, or live order placement.
- Strategy emits `SignalProposal` only.
- Unknown, stale, gap, invalid book, unready model, weak stability probability, weak exit probability, or weak pair score fail closed to HOLD/abstain.
- This is not promoted evidence because no trained deep order-book model or historical L2 validation campaign has been run.

## Design

- New strategy module: `src/quantbot/strategy/orderbook_stability.py`
- Inputs are order-book-only features plus DL output columns or an injected predictor:
  - `_lob_stability_probability`
  - `_lob_exit_probability`
  - `_lob_pair_score`
  - `_lob_expected_range_bps`
  - optional `_lob_stable_price`
- Pair selection ranks the first 10 candidate rows and requires a stable-phase expected range of at least 50 bps.
- Entry proposal records the paper limit target in the signal reason.
- Exit proposal uses the recorded or supplied entry price and waits within the configured 4h horizon for the 40 bps target.

## Checklist

- [x] Read strategy, exchange/data, risk/execution, ML, and experience-memory docs.
- [x] Add order-book stability strategy.
- [x] Add focused unit tests for fail-closed behavior, entry/exit phasing, and 10-pair selection.
- [x] Record experience memory and update the experience index.
- [x] Add real-time public order-book paper simulator with refreshing Rich screen.
- [x] Run a three-month one-minute OHLC optimistic upper-bound falsification test.
- [ ] Train a real order-book DL model on prospective L2 data.
- [ ] Backtest with realistic passive-fill, queue, missed-fill, fees, and adverse-selection assumptions.

## Acceptance Criteria

- Focused unit tests pass.
- Strategy does not construct broker-native orders.
- Missing/unready model output abstains.
- Strategy can rank 10 pairs and select only eligible candidates.
- Strategy documents that it is research-only until validated on L2 replay data.

## Evidence

- Focused test: `python -m pytest -o addopts='' tests/unit/test_orderbook_stability_strategy.py`
- Result: 3 passed on 2026-06-30.
- Simulator: `scripts/simulate_orderbook_stability_live.py`
- Simulator config: `config/orderbook-stability-sim.example.yaml`
- Simulator smoke: `PYTHONPATH=src python scripts/simulate_orderbook_stability_live.py --iterations 1 --no-screen --state-json /private/tmp/orderbook-stability-state.json`
- Smoke result: fetched 10 public depth books and stayed `NO_TRADE` during warmup because no eligible stable candidate met the 50 bps range gate yet.
- Experience memory: `docs/experiences/orderbook-stability-dl-strategy-2026-06-30.md`
- Proxy runner: `scripts/backtest_orderbook_stability_proxy.py`
- Proxy core: `src/quantbot/research/orderbook_stability_proxy.py`
- Proxy result: `labs/results/orderbook-stability-proxy-2026-04-01_2026-06-30/summary.json`
- Proxy command: `PYTHONPATH=src python scripts/backtest_orderbook_stability_proxy.py --start 2026-04-01 --end 2026-06-30`
- Proxy outcome: 100.00 USDT to 30.72 USDT, -69.28%, 542 closed trades, 53.69% target rate, and 69.40% maximum drawdown under optimistic touch-fill/no-queue/no-slippage assumptions with 10 bps fees per side.

## Current Decision

The optimistic three-month proxy is strongly negative, including -9.17% before fees. Keep as a research-only strategy prototype and do not train or promote the deep model without first changing the trade economics or demonstrating that prospective L2 labels materially overturn this falsification result.
