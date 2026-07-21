# ExecPlan 0062: Regime Rotation Fine-Tune Diagnostic

Status: completed diagnostic; post-hoc candidate found; operational `NO_TRADE`

Date: 2026-07-06

## Objective

Run a bounded, research-only fine-tuning diagnostic over the existing monthly regime-momentum
rotation family using official public Binance Spot daily data and the audited daily portfolio replay.

This is not promotion evidence. All observations through June 2026 are consumed. Operational action
remains `NO_TRADE`.

## Constraints

- No Binance mainnet, testnet, credential, broker, or order-submission path.
- Long-only, fully funded Spot research only.
- Use official public archive data and point-in-time monthly decisions.
- Preserve the frozen canonical `robust-regime-rotation` campaign unchanged.
- Treat every fine-tuned result as post-hoc historical diagnostics.
- Compare against the current frozen baseline, cap2, equal-weight hold, fixed60 top1, and no-trade.

## Method

1. Reuse `scripts/run_robust_regime_rotation.py` archive loading and validation helpers.
2. Reuse `quantbot.research.robust_regime_rotation` for causal monthly strategy construction.
3. Sweep a bounded set of selector specs:
   - calibration windows;
   - formation-window grids;
   - top-k grids;
   - market and selected-symbol momentum gates;
   - drawdown/loss/trade/concentration penalties.
4. Replay each spec under 21, 31, and 51 bps round-trip costs.
5. Rank primarily by 31-bps `guard12_baseline` terminal equity, then record risk and concentration.
6. Write detailed artifacts only for the top-ranked spec.

## Acceptance Criteria

- Fine-tune script runs without introducing any order path.
- Leaderboard and summary artifacts are written under `labs/results/regime-rotation-fine-tune/`.
- Best result is compared to the frozen canonical profile at 31 bps.
- Experience memory is updated before final response.

## Commands

```bash
.venv/bin/python scripts/fine_tune_regime_rotation.py
```

## Result

Completed on 2026-07-06.

- Command: `.venv/bin/python scripts/fine_tune_regime_rotation.py`
- Output: `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/`
- Requested specs: 1,296
- Valid specs: 864
- Skipped specs: 432, all due to insufficient closed monthly calibration history
- Strategy rows: 12,960

Best 31-bps `guard12_baseline`:

- Spec id: `cal6_mid_wide_top1_loose_mkt_canonical_sel_balanced`
- Ending equity: 1,309.7939789512484 USDT from 100
- Canonical baseline ending equity: 413.0138772906575 USDT
- Improvement over canonical: +896.7801016605908 USDT
- Calmar: 2.037420445607403
- Annualized Sharpe: 1.4373915356593188
- Maximum drawdown: -48.38141024005884%
- Target-active months: 17
- Traded months: 22
- Winning/losing months: 10 / 12
- Maximum pair target weight: 100%
- Operational action: `NO_TRADE`

Decision: freeze as post-hoc historical candidate only. This result is selected on consumed data and
does not authorize paper, live trading, credentials, or any broker path. Future confirmation must be
prospective and pre-registered.

## No-Future-Leak Audit

Checked on 2026-07-06.

- Replay timestamp audit passed across 408 best-spec decision rows: zero cases where
  `max_input_time`, `signal_time`, or `calibration_last_known_time` was at or after
  `execution_time`.
- Validation bounds audit passed: zero decisions executed before `2022-10-01` or on/after
  `2026-07-01`; zero non-terminal equity rows existed on/after `2026-07-01`; zero weight rows
  existed after `2026-07-01`.
- Data coverage audit passed: all 10 symbols had complete daily grids, valid OHLC, identical
  `2021-06-01` first timestamps, identical `2026-07-01` last timestamps, and 1,857 rows each.
- Caveat: the monthly replay is causal, but the fine-tuned parameter set was selected by ranking
  864 valid specs over the same validation interval. Treat it as consumed post-hoc evidence, not as
  clean out-of-sample validation.
