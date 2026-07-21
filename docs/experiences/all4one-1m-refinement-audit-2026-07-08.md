# All4One 1m Refinement and Causality Audit — 2026-07-08

Status: rejected; research-only `NO_TRADE`

## Objective

Refine the forced-daily All4One 1m OHLCV strategy while preserving one paper buy/sell cycle per UTC day. The audit also checked whether the prior daily selector was causal.

## Important integrity finding

The prior `+399.87` bps April-June result at 20 bps was not a valid causal backtest. The old forced selector scanned every candidate in the full UTC day and chose the highest score, then entered at that earlier candidate timestamp. That uses later candles to choose the decision time. It is retained as a historical artifact only and must not be used as evidence of profitability.

The runner now uses `first_eligible_after_02_or_23utc_fallback` by default for forced daily mode and selects the threshold at 31 bps. An explicit legacy flag is required to reproduce the invalid full-day maximum replay.

## Refinements tested

### Expected-net regression

The binary target-hit classifier was replaced with a causal `HistGradientBoostingRegressor` trained on realized net bps. Four fixed target/stop/horizon variants were selected on March validation at 31 bps, then refit and scored on April-June.

| Validation-selected variant | March validation at 31 bps | April-June at 20 bps | April-June at 31 bps |
|---|---:|---:|---:|
| `net_50_100_60` | +12.06 bps | -1841.90 bps | -2621.06 bps |
| `net_60_100_60` | -247.36 bps | -1808.01 bps | -2590.38 bps |
| `net_60_120_90` | -657.21 bps | -318.81 bps | -1241.78 bps |
| `net_70_120_90` | -302.43 bps | -1420.33 bps | -2239.33 bps |

The best validation variant was still decisively negative on the holdout. Expected-net regression is rejected for this strategy/data setup.

### Causal daily selectors

- First qualifying candidate after 02:00 UTC, otherwise current 23:00 UTC fallback: April-June **-1646.64 bps at 20 bps** and **-2444.25 bps at 31 bps**, with 91/91 trade days.
- Fixed UTC decision-time sweep: the validation-selected 20:00 UTC rule returned **-1948.07 bps at 20 bps** and **-2717.19 bps at 31 bps**, with 91/91 trade days.

The classifier’s validation AUC remained 0.6906, but ranking skill did not become positive causal after-fee expectancy.

### Mandatory fixed-time retraining and economic labels

A second campaign retrained specifically on each fixed UTC decision hour rather than training on
all minutes. It tested 32 policies: eight decision hours, target-first versus positive-at-31-bps
labels, and normal versus inverse ranking. The validation-selected policy was 20:00 UTC with the
target-first label and normal ranking. Its untouched holdout result was:

| Cost | Return | Fills / days | Win rate | Max drawdown |
|---|---:|---:|---:|---:|
| 20 bps | -1657.50 bps | 91 / 91 | 35.16% | -1699.77 bps |
| 31 bps | -2454.08 bps | 91 / 91 | 25.27% | -2447.59 bps |
| 51 bps | -3714.42 bps | 91 / 91 | 0.00% | -3684.40 bps |

The positive-at-31-bps label and inverse-ranking variants did not beat the target-first normal
policy on March validation or the holdout. This refinement is rejected.

## Exact artifacts

- [Corrected canonical runner](../../scripts/train_all4one_1m_retrained_walkforward.py)
- [Corrected causal 3-month summary](../../labs/results/all4one-1m-forced-daily-causal-latest-3m-20260708/summary.json)
- [Causal selector grid and summary](../../labs/results/all4one-1m-causal-daily-20260708/summary.json)
- [Fixed-time selector grid and summary](../../labs/results/all4one-1m-fixed-time-selector-20260708/summary.json)
- [Expected-net refinement runner](../../scripts/refine_all4one_1m_expected_net.py)
- [Expected-net campaign summary](../../labs/results/all4one-1m-expected-net-refinement-20260708/summary.json)
- [Mandatory fixed-time campaign summary](../../labs/results/all4one-1m-mandatory-daily-fixed-time-20260708/summary.json)
- [Mandatory economic-label campaign summary](../../labs/results/all4one-1m-mandatory-economic-label-20260708/summary.json)
- [Invalid historical full-day artifact](../../labs/results/all4one-1m-forced-daily-latest-3m-20260708/summary.json)

## Decision

Do not promote the forced-daily 1m OHLCV strategy. The only positive three-month result came from an invalid within-day look-ahead selector; all causal refinements failed after fees. Keep the operational action `NO_TRADE`. Further optimization should move to a larger complete universe and prospective executable spread/order-book data rather than more threshold or indicator tuning on this same three-month slice.
