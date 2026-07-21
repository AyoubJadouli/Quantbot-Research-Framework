# Dynamic Order-Book Fee Chaser Simulator

Status: implemented and smoke-tested; paper-only, not economically validated

Last updated: 2026-07-02

## Compact Summary

Added a second refreshing public-depth simulator that places only local paper orders. With default
10 bps fees per side, it proposes a passive buy 30 bps below current microprice (`20 total fees +
10 extra bps`), dynamically cancels/replaces the buy when the best eligible pair or reference
changes, and computes the exact sell level required for +10 net bps after both fees. After that level
is reached, it trails observed bid peaks by 5 bps instead of claiming knowledge of the future maximum.

## Behavior

- Ranks the same ten public order books with the existing stability shadow model.
- Fails closed until model/history gates make a pair eligible.
- Checks whether a standing buy filled before considering cancel/replace.
- Cancels an expired or no-longer-eligible paper buy.
- Replaces the paper buy after a pair change or a 2 bps reference-price change, subject to a
  ten-second minimum replacement interval.
- Applies the buy fee to cash, applies the sell fee to proceeds, and marks open equity at executable
  bid after the sell fee.
- Arms a trailing exit only after +10 net bps is executable, raises the trailing floor as bids make
  new peaks, and exits at current bid after a 5 bps giveback or after four hours.

## Artifacts

- Simulator: `scripts/simulate_orderbook_fee_chaser_live.py`
- Example config: `config/orderbook-fee-chaser-sim.example.yaml`
- Tests: `tests/unit/test_orderbook_fee_chaser.py`
- ExecPlan: `docs/exec-plans/active/0041-orderbook-fee-chaser-simulator.md`
- Smoke state: `/tmp/orderbook-fee-chaser-state.json`

## Evidence

- Eight focused and adjacent tests passed.
- One-tick public-depth smoke fetched all ten configured books.
- Smoke state: `paper_only=true`, `exchange_orders=disabled`, `cash=100.0`, no pending order, no
  position, and `NO_TRADE` during the eight-sample warmup.
- Ruff, Python compilation, architecture check, secret scan, and diff check passed.
- Optional import-linter, Bandit, and pip-audit were not installed.

## Limitations And Decision

The shadow stability model remains untrained. REST snapshots cannot establish queue priority,
partial fills, latency, price-filter validity, or whether a trailing floor would fill while the book
moves between polls. “Best moment” means best current causal score, not future knowledge; “maximum
sell” means trailing an observed local peak. Use this only for paper observation and collect results
before changing any strategy decision.

## Run

```bash
.venv/bin/python scripts/simulate_orderbook_fee_chaser_live.py
```

One-tick no-screen smoke:

```bash
.venv/bin/python scripts/simulate_orderbook_fee_chaser_live.py \
  --iterations 1 --no-screen --state-json /tmp/orderbook-fee-chaser-state.json
```
