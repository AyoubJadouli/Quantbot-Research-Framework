# Regime Rotation Realtime Paper Runner

Status: paper runner created; first public-data tick stayed `NO_TRADE`

Last updated: 2026-07-06

## Compact Summary

Created a realtime paper observer for the post-hoc fine-tuned monthly regime-rotation candidate. It
uses only Binance public daily klines, persists paper state after every tick, supports a pause-file,
and resumes after laptop sleep without duplicating a monthly rebalance. Its CLI follows the simple
dataset-builder style: `argparse` help, JSON run metadata on stdout, then final `state:` and
`events:` artifact path lines. It never creates a broker, credential, order, testnet, or mainnet
path.

## Evidence

- Script: `scripts/paper_regime_rotation_realtime.py`
- Config: `config/regime-rotation-paper-realtime.yaml`
- State file: `data/runtime/regime-rotation-paper-state.json`
- Event log: `labs/results/regime-rotation-paper-realtime/events.jsonl`
- Unit tests: `tests/unit/test_paper_regime_rotation_realtime.py`

## Commands

```bash
.venv/bin/python scripts/paper_regime_rotation_realtime.py --once --reset-state --refresh-seconds 0
.venv/bin/python scripts/paper_regime_rotation_realtime.py
.venv/bin/python -m pytest -q -o addopts='' tests/unit/test_paper_regime_rotation_realtime.py
.venv/bin/python scripts/paper_regime_rotation_realtime.py --help
```

Pause without stopping the process:

```bash
touch data/runtime/regime-rotation-paper.pause
```

Resume:

```bash
rm data/runtime/regime-rotation-paper.pause
```

## Parameters And Assumptions

- Strategy spec: fine-tuned post-hoc candidate from `regime-rotation-fine-tune-2026-07-06`.
- Data: public `1d` klines from `https://data-api.binance.vision`; no authenticated exchange access.
- Decision data: selector uses only closed daily candles through the previous month-end signal day.
- Fill behavior: on the month-open day, paper fill uses the current public daily kline open. After
  laptop sleep or a missed loop, late fills use the latest observed public close and record
  `late_days`; no stale month-open fill is backfilled.
- Late entry guard: configured to allow at most 7 late days by default.
- Cost: 31 bps round trip, charged as 15.5 bps one-way turnover at paper rebalance.
- Safety: `paper_only=true`, `trade_authorized=false`, no credential path, no broker path, and no
  order-submission code.

## Verification

- Compile passed:
  `.venv/bin/python -m py_compile scripts/paper_regime_rotation_realtime.py tests/unit/test_paper_regime_rotation_realtime.py`
- Unit tests passed: 3 tests.
- CLI help passed and exposes `--config`, `--iterations`, `--refresh-seconds`, `--reset-state`,
  and `--once`.
- Public-data smoke passed on 2026-07-06:
  `rebalanced 2026-07: NO_TRADE`, equity remained `100.0000 USDT`, holdings stayed cash.
- No-reset one-tick resume check passed on 2026-07-06: emitted `paper_tick_noop`, printed JSON run
  metadata, and printed the `state:` and `events:` paths.

## What Worked

- The runner persisted state and emitted an event after one public-data tick.
- The pause mode suppresses new rebalances while preserving mark-to-market state.
- A repeated tick for the same month does not duplicate the monthly rebalance.
- A future-mutation test confirms rows after the signal day do not alter the current monthly
  decision.

## Decision

The runner is acceptable for local paper observation only. It is not promotion evidence, does not
authorize paper orders through a broker, and does not change the strategy's `NO_TRADE` operational
status.

## Next Action

Let the runner observe prospective months. Do not tune the spec or late-entry rules from these
future observations without first freezing a new plan.
