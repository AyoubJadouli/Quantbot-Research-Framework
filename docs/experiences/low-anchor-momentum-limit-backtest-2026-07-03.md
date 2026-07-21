# Low-Anchor Momentum Limit Backtest

Status: all five frozen profiles rejected; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

The requested trailing-two-hour momentum and one-hour-low limit rule was tested once on 15 months
of ten-pair Binance Spot one-minute OHLC with one global capital slot and 21 bps per round trip.
All five predeclared interpretations had negative gross and net mean return. The least-loss
profile, a limit 20 bps below the one-hour low with a three-hour target/timeout, lost 94.31% after
fees. The most active three-minute profile averaged 23.56 trades/day and effectively lost all
capital. No profile had a positive stressed month.

## Exact Results

| Profile | Attempts / fills | Gross mean | Net21 mean | Compounded | Stressed | Result |
|---|---:|---:|---:|---:|---:|---|
| Above-low fixed 3h | 11,586 / 3,355 | -1.648 bps | -22.648 bps | -99.9562% | -99.9985% | Reject |
| Above-low dynamic 3h | 11,039 / 3,151 | -0.821 bps | -21.821 bps | -99.9109% | -99.9962% | Reject |
| Above-low fixed 3m | 21,408 / 10,742 | -0.332 bps | -21.332 bps | ~-100% | ~-100% | Reject |
| Below-low fixed 3h | 13,860 / 1,307 | -0.414 bps | -21.414 bps | -94.3054% | -98.4644% | Reject |
| Trade-through fixed 3h | 11,524 / 3,282 | -2.653 bps | -23.653 bps | -99.9628% | -99.9986% | Reject |

Every profile produced at least 100 trades and stayed below 40% pair concentration. Every profile
failed base return, stressed return, the family-wise 99% daily-log bootstrap, positive months,
positive five-month blocks, and the 10% maximum-drawdown ceiling. Each had 0/15 positive stressed
months and 0/3 positive stressed blocks.

## Artifacts

- Summary: `labs/results/low-anchor-momentum/full-20260703-v1/summary.json`
- Attempts/trades/daily/monthly/profile CSVs:
  `labs/results/low-anchor-momentum/full-20260703-v1/`
- Plot:
  `labs/results/low-anchor-momentum/full-20260703-v1/plots/low-anchor-momentum-backtest.png`
- Report: `docs/research/low-anchor-momentum-limit-backtest-report-2026-07-03.md`
- Frozen plan: `docs/exec-plans/completed/0053-low-anchor-momentum-limit-backtest.md`
- Core/runner: `src/quantbot/research/low_anchor_momentum.py` and
  `scripts/backtest_low_anchor_momentum.py`

Commands:

```bash
.venv/bin/python scripts/backtest_low_anchor_momentum.py --validate-only
.venv/bin/python scripts/backtest_low_anchor_momentum.py --smoke-days 1 \
  --out labs/results/low-anchor-momentum/smoke-20260703-v1
.venv/bin/python scripts/backtest_low_anchor_momentum.py \
  --out labs/results/low-anchor-momentum/full-20260703-v1
.venv/bin/python scripts/generate_low_anchor_momentum_plot.py
```

Independent raw replay matched all 69,417 attempts and 21,837 trades with zero mismatches.
Independent statistical reconciliation matched hashes, fees, compounding, drawdown, 456 daily
clusters, 75 monthly rows, bootstrap values, blocks, and gates with zero actual mismatches.

## What Was Learned

Target-hit rate is misleading here. The three-hour rules won 66-76% of trades after the base fee,
but their timeout losses averaged roughly -88 to -129 gross bps. The three-minute variant avoided
large timeout losses but rarely reached +40 bps and paid the 21-bps charge 10,742 times. All five
gross means were already below zero before fees. The close-confirmed dynamic trail improved the
primary mean by only 0.83 bps/trade and did not change the conclusion.

One-minute OHLC touch fills remain optimistic because queue and intrabar order are unknown. The
one-basis-point trade-through sensitivity was worse, so a stricter fill proxy does not rescue the
rule.

## Decision

Retain operational `NO_TRADE`. Do not tune offsets, horizons, targets, or stops on the now-consumed
15-month interval. A genuinely new attempt must predeclare downside control and executable
microstructure assumptions, then use a fresh prospective paper period. This research does not
authorize any exchange order path.
