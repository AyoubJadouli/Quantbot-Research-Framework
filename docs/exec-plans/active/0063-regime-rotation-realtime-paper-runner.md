# ExecPlan 0063: Regime Rotation Realtime Paper Runner

Status: completed implementation; paper observer only

Date: 2026-07-06

## Objective

Create a local realtime paper-observation script for the fine-tuned monthly regime-rotation
candidate. The runner must tolerate pauses and laptop sleep, persist state, and avoid any Binance
mainnet, testnet, credential, broker, or order-submission path.

## Constraints

- Public market data only.
- No broker-native requests, credentials, account endpoints, or order endpoints.
- Default safety posture remains `NO_TRADE`.
- Selector inputs must use only closed daily candles through the previous month-end signal day.
- Missed wake-ups must not backfill a stale month-open fill as if the process had been awake.
- Every tick must persist state so restart/sleep does not duplicate a monthly rebalance.

## Method

1. Add a dedicated paper runner instead of extending the older 15-minute live tester.
2. Freeze the fine-tuned post-hoc rotation spec in a YAML config.
3. Fetch public Binance `1d` klines through the existing public kline adapter.
4. Build the current monthly decision from closed historical candles only.
5. Maintain a paper portfolio in JSON state and append JSONL events.
6. Support a pause file and idempotent same-month resume behavior.
7. Add focused unit tests for no-future-row decision stability, duplicate-rebalance prevention, and
   pause behavior.

## Result

Completed on 2026-07-06.

- Script: `scripts/paper_regime_rotation_realtime.py`
- Config: `config/regime-rotation-paper-realtime.yaml`
- Tests: `tests/unit/test_paper_regime_rotation_realtime.py`
- Experience: `docs/experiences/regime-rotation-realtime-paper-2026-07-06.md`
- CLI interface: `argparse` help, JSON run summary on stdout, then `state:` and `events:` artifact
  path lines, matching the simple style of `scripts/build_aegis_flow_dataset.py`.

Verification:

```bash
.venv/bin/python -m py_compile scripts/paper_regime_rotation_realtime.py tests/unit/test_paper_regime_rotation_realtime.py
.venv/bin/python -m pytest -q -o addopts='' tests/unit/test_paper_regime_rotation_realtime.py
.venv/bin/python scripts/paper_regime_rotation_realtime.py --once --reset-state --refresh-seconds 0
.venv/bin/python scripts/paper_regime_rotation_realtime.py --help
```

The public-data smoke tick completed with `rebalanced 2026-07: NO_TRADE`; equity stayed at
`100.0000 USDT` and holdings stayed cash.

## Decision

Keep the runner as paper observation only. It does not promote the strategy, authorize trades, or
change the operational status from `NO_TRADE`.
