# OverWiner Action-Utility Refinements

Status: all three action-utility branches rejected; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

The five-quantile action surface beat its constant proper-score baseline but produced no corrected
cash-positive policy. A directly supervised winsorized expected-net head also failed: December MSE
was worse than its constant and it supplied zero correction trades. The final declared refinement
adds a 0.25 absolute / 0.75 cross-pair-centered expected-net loss. Its full run also failed: the
December centered MSE and best-pair regret were worse than the constant baseline, it supplied zero
preliminary trades, and the selection-aware expected-policy January branch remained unscored.

## Exact Artifacts And Results

| Run | Evidence | Result |
|---|---|---|
| Quantile full v1 | April-November train, December calibration, January replay | Dec pinball 8.972 vs 9.757 baseline; Jan 9.318 vs 10.185; zero supported trades |
| Direct expected full v2 | Same bounded prefix | Dec MSE 1,764.75 vs 1,744.74 bps2; zero preliminary trades and zero active days; January expected branch unopened |
| Selection-aware v3 smoke | 512 rows/stage, one encoder/head epoch | Loss 0.054410 vs 0.054422 baseline; absolute ratio 0.9789 passed, centered MSE 561.84 vs 559.61 and 0/0 correction supply failed; January expected branch unopened |
| Selection-aware full v3 | Same April-November fit and December gate | Absolute MSE ratio 1.007375 passed; centered MSE 448.56 vs 444.43 and 0/0 correction supply failed; all 44,572 winners collapsed to BTC/action 1; expected-policy January unscored |

- Quantile summary: `labs/results/overwiner-action-utility/full-20260703-v1/summary.json`
- Direct expected summary: `labs/results/overwiner-action-utility/full-20260703-v2-expected/summary.json`
- Selection-aware smoke: `/tmp/overwiner-action-utility-selection-aware-smoke-20260703-v1/summary.json`
- Selection-aware full summary: `labs/results/overwiner-action-utility/full-20260703-v3-selection-aware/summary.json`
- Final research report: `docs/research/overwiner-action-utility-report-2026-07-03.md`
- Runner: `scripts/train_overwiner_action_utility.py`
- Configuration: `config/overwiner-action-utility.research.yaml`
- Plan: `docs/exec-plans/completed/0049-overwiner-action-utility-cadence.md`

## Frozen Selection-Aware Contract

- Train on the identical seven deterministic action shards with seed `20260751`.
- Winsorize raw net-21-bps targets to +/-500 bps and score only time/action cells where all ten
  pairs are valid.
- Loss is `0.25 * absolute MSE + 0.75 * cross-pair-centered MSE`.
- January expected scoring opens only if December supplies at least 30 preliminary trades on 15
  active days, absolute MSE is at most 1.02 times the selection-aware constant, and centered MSE
  strictly improves it.
- Paired-day deltas, absolute mean bias, weighted loss, and predicted-best-pair regret are reported
  diagnostics, not undeclared vetoes.
- After that gate opens January, legacy December global MSE/paired-day evidence, January global
  MSE, and the stressed-mean bootstrap also remain diagnostics. The final policy gate does not
  silently apply a second model-selection or bootstrap veto.
- The direct branch remains December evidence only. All failures default to `NO_TRADE`; no order
  path or trading authority is introduced.

## Validation

```bash
.venv/bin/ruff check scripts/train_overwiner_action_utility.py
.venv/bin/mypy --strict scripts/train_overwiner_action_utility.py
.venv/bin/python -m pytest tests/unit/test_overwiner_action_utility.py -q
.venv/bin/python scripts/train_overwiner_action_utility.py --validate-only
.venv/bin/python scripts/train_overwiner_action_utility.py \
  --out /tmp/overwiner-action-utility-selection-aware-smoke-20260703-v1 \
  --max-encoder-epochs 1 --max-head-epochs 1 --max-rows-per-stage 512
```

The final focused suite passed 29 utility, policy, and runner-gate tests; strict lint/type checks and
the hard-prefix validation passed. The patched smoke completed with
`NO_SUPPORTED_ACTION_UTILITY_POLICY` and `NO_TRADE`. The full run completed in 525.05 seconds.

Before the full run, an independent gate audit found that a legacy final-policy function could
silently reintroduce global-MSE, paired-day-MSE, and stressed-bootstrap vetoes after the declared
selection-aware gate. The run was stopped before December scoring, the undeclared vetoes were made
explicitly diagnostic-only, regression tests were added, and the full campaign was restarted.

The final-gate audit added two focused regression tests (19 focused tests total). They prove that
unfavorable legacy December/January MSE diagnostics and a negative stressed-bootstrap lower bound
cannot reject an otherwise passing declared policy, while any configuration that re-enables those
vetoes fails validation. The post-audit 512-row smoke completed in 7.15 seconds at
`/tmp/overwiner-action-utility-selection-aware-audit-smoke-20260703-v1`.

## Next Decision

Reject the candle-only action-utility family at this fee/safety hurdle. The subsequent pre-December
Patch Mixer / TCN-graph / axial-attention screen also failed; see
`docs/experiences/overwiner-predecember-architecture-screen-2026-07-03.md`. Prefer new
spread/order-book/trade-flow evidence over another capacity sweep. Operational status remains
`NO_TRADE`.
