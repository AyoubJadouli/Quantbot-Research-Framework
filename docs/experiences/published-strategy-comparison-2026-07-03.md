# Published Strategy Comparison

Status: all active three-month adaptations unsupported; operational `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

CTREND-inspired elastic net, capped Donchian, two monthly time-series-momentum variants, and the
local 30-day regime baseline were frozen and replayed on the same ten Binance Spot pairs over
April-June 2026. No active strategy had positive gross or net return. Donchian was least negative
at -1.8845% net with 10.14% average exposure. The CTREND top-one fee gate made no trades and
preserved cash; the forced top-two model collapsed to a zero-feature intercept and lost 20.0533%.

## Key Results

| Run | Period | Net return | Gross return | Max drawdown | Activity | Decision |
|---|---:|---:|---:|---:|---:|---|
| CTREND top-one net gate | 2026-04-01 to 2026-07-01 | 0.0000% | 0.0000% | 0.0000% | 0 turnover events | Abstained; no alpha claim |
| Donchian ensemble | Same | -1.8845% | -1.6776% | -2.7943% | 75 turnover events | Least-loss active, reject promotion |
| Regime rotation 30d top-one | Same | -2.1184% | -1.7061% | -13.7635% | 3 events | Reject |
| TSMOM 12m long/cash | Same | -2.7290% | -2.5887% | -9.2989% | 4 events | Reject |
| TSMOM 1/3/12 blend | Same | -6.5260% | -6.3821% | -11.7573% | 4 events | Reject |
| CTREND forced top-two | Same | -20.0533% | -19.8752% | -31.2832% | 15 events | Degenerate zero-feature fit; reject |
| Equal-weight hold | Same | -20.4079% | -20.2405% | -30.2787% | 2 events | Benchmark |

## Evidence

- Report: `docs/research/published-strategy-three-month-comparison-report-2026-07-03.md`
- Summary: `labs/results/published-strategy-comparison/three-month-20260703-v1/summary.json`
- Artifact hashes: `labs/results/published-strategy-comparison/three-month-20260703-v1/artifact-hashes.json`
  (canonical manifest SHA-256
  `c22a2d971cfb409ea3a26ae31383237503270f3fa235c416b20ee084a8cbe43a`)
- Leaderboard and scenarios: `labs/results/published-strategy-comparison/three-month-20260703-v1/leaderboard.csv`
  and `labs/results/published-strategy-comparison/three-month-20260703-v1/scenario-summary.csv`
- Daily equity/weights/decisions: `labs/results/published-strategy-comparison/three-month-20260703-v1/`
- Plots: `labs/results/published-strategy-comparison/three-month-20260703-v1/equity-curves.png`
  and `labs/results/published-strategy-comparison/three-month-20260703-v1/cost-stress.png`
- Core/runner: `src/quantbot/research/published_strategy_comparison.py` and
  `scripts/backtest_published_strategies.py`
- Frozen plan/config: `docs/exec-plans/completed/0055-published-strategy-three-month-comparison.md`
  and `config/published-strategy-comparison.research.yaml`

Commands:

```bash
.venv/bin/python scripts/backtest_published_strategies.py --validate-only
.venv/bin/python scripts/backtest_published_strategies.py --smoke 14
.venv/bin/python scripts/backtest_published_strategies.py
.venv/bin/python -m pytest -q -o addopts='' tests/unit/test_published_strategy_comparison.py tests/unit/test_published_strategy_runner.py
```

## Parameters And Assumptions

- Official daily archive warm-up begins 2024-09-01; scored interval is 91 open-to-open days.
- Fully funded Spot long/cash only; 100% exposure cap; no cash yield.
- 21 bps base round trip, with unchanged 31/51-bps signal replays.
- Completed-candle signals and next-open execution; terminal liquidation at the 2026-07-01 open.
- June 30 monthly signals with a July 1 nominal execution time are retained for provenance but
  marked `terminal_suppressed=true`; they did not become holdings.
- Daily candles omit spread, slippage, impact, latency, and fill uncertainty.
- The period was previously consumed and every asset still needs scholar review.

## What Was Learned

- Published long-history results did not transfer into a positive three-month ten-pair result.
- All active strategies were negative before fees; reducing fees cannot rescue this interval.
- CTREND selected an intercept-only model (`alpha=0.01`, zero nonzero coefficients) on all 14
  decisions. The top-two tie was universe-order driven, while the net gate safely chose cash.
- Donchian's capital preservation came mainly from low exposure; it averaged 10.14% and concentrated
  50.1% of risky exposure in TRX.
- Three economically effective monthly allocations cannot support a trustworthy success rate.
- None of these daily/weekly/monthly strategies approaches one completed trade per 30 minutes;
  cadence and positive net expectancy remain jointly unmet.
- Volatility, Sharpe, positive-day rate, and monthly diagnostics exclude the separate terminal
  fee-only row; compounded return, drawdown, turnover, and fees include liquidation.

## Decision

Keep `NO_TRADE`. Do not tune these strategies on April-June 2026. Retain Donchian only as a
low-exposure benchmark and retain net-edge abstention as a safety behavior, not a return claim.

## Next Action

Use a pre-registered prospective paper period or substantially longer multi-cycle history. Do not
add more architecture or threshold searches to this consumed slice.
