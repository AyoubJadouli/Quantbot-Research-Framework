# ExecPlan 0053: Low-Anchor Momentum Limit Backtest

Status: completed

Date: 2026-07-03

## Objective

Backtest the user's fixed rule over the existing 15-month, ten-pair, one-minute Binance Spot
archive: trade only a coin whose completed trailing two-hour candle gained more than 0.5%, place a
buy limit 0.2% above the completed trailing one-hour low, wait up to 30 minutes for a fill, then
seek a 0.4% gross exit with a causal dynamic-exit comparison.

This is research/paper evidence only. It does not add any exchange order path, and every result
remains operational `NO_TRADE` unless a separate prospective review changes project policy.

## Frozen Interpretation

The user's wording leaves “wait 3” and “0.2% of the low” ambiguous. Before reading outcomes, the
primary interpretation and sensitivities are frozen as follows.

### Signal And Capital

- Data: official local Binance Spot one-minute OHLCV for the ten OverWiner pairs, from
  `2025-04-01T00:00:00Z` through `2026-07-01T00:00:00Z` exclusive. March 2025 may supply trailing
  history but cannot produce trades.
- One fully funded global capital slot. A pending order or open position blocks every new signal.
- At the close of minute `t`, calculate the completed 120-minute candle return as
  `close[t] / open[t-119] - 1` for each pair.
- Eligible pairs require a strict return above `+0.5%`. Choose the largest return; ties use the
  lowest pair index.
- The completed one-hour low is `min(low[t-59:t+1])`. No current or future candle contributes.

### Entry

- Primary limit: `one_hour_low * 1.002` (20 bps above the low).
- The order becomes active at minute `t+1` and expires after 30 complete one-minute bars.
- If a bar opens at or below the buy limit, fill at that open. Otherwise a low touch fills at the
  limit. This touch-fill rule is an optimistic OHLC proxy and is labeled as such.
- A conservative sensitivity requires a one-basis-point trade-through when the open does not cross
  the limit. No partial fills or queue priority are claimed.
- If unfilled, cancel at the close of `t+30`. That completed close may immediately create the next
  signal for an order active at `t+31`; there is no artificial extra idle bar.
- All profiles use a common end cutoff: a new attempt is allowed only when the worst-case latest
  fill at `t+30` and 180-minute timeout at `t+209` both remain inside the half-open interval.
  End-of-data truncation cannot create an easier trade.

### Exit

- The fixed target is `fill_price * 1.004`, or +40 gross bps.
- Exit evaluation begins on the minute after the entry fill, so entry and profit cannot be ordered
  optimistically inside one OHLC candle.
- Primary “wait 3” means 180 elapsed minutes from the fill-bar open. For fill bar `f`, fixed-target
  checks begin at `f+1` and the timeout is the close of `f+179`. A bar opening at or above the
  target fills conservatively at the target, not the better open; otherwise a high touch fills at
  the target.
- The three-minute interpretation uses the identical convention: checks begin at `f+1` and the
  timeout is the close of `f+2`.
- The dynamic comparison does not inspect future bars. The entry-fill bar's completed close is the
  first close eligible to arm the exit: a completed close at or above +40 bps arms a 20-bps
  trailing stop for the next bar, never for the bar that produced that close. The stop is
  `max(+40-bps target, highest completed close * 0.998)`, never moves down, honors adverse opening
  gaps, and otherwise exits on a low touch. Each later close can only update the following bar's
  stop. If never triggered, the 180-minute timeout close exits.
- After any exit during bar `e`, signal evaluation resumes using the completed close of `e`; a new
  order can first become active at `e+1`.

### Economics

- Realized gross return uses the simulated sell and buy prices.
- Subtract 21 bps round-trip cost exactly once from every filled round trip.
- Report a separate +10 bps stress. Unfilled attempts have zero return and no fee.
- Sequential compounding uses the one global capital slot; summing overlapping trades is forbidden.

## Frozen Profiles

Exactly five profiles are evaluated; no sixth profile or parameter change may be added after any
return is visible.

1. `primary_above_low_fixed_3h`: `low * 1.002`, touch fill, +40-bps fixed target, 180-minute timeout.
2. `above_low_dynamic_trail_3h`: same entry and timeout, close-confirmed +40-bps activation, 20-bps
   non-widening trail.
3. `above_low_fixed_3m`: same entry and target, three-minute timeout sensitivity.
4. `below_low_fixed_3h`: `low * 0.998`, touch fill, fixed target, 180-minute timeout.
5. `above_low_trade_through_3h`: primary rule with one-basis-point entry and exit trade-through
   when the relevant bar open has not already crossed the limit.

The profiles are interpretation/simulation sensitivities, not a grid search. Results will not be
used to invent an intermediate offset, horizon, target, trail, or filter.

## Validation And Gate

The complete 15 months are consumed descriptive evidence; earlier project work has already touched
the period, so this is not a pristine holdout. Binance kline timestamps label bar opens. Assign a
trade to the UTC day/month of its exit bar's open-time label for all gate and aggregation metrics;
this keeps the reporting calendar exactly April 2025 through June 2026. Persist the exit bar index
and open timestamp plus an effective event timestamp: bar open for an opening-gap fill and bar
open plus one minute for an intrabar touch or timeout-close. The effective timestamp is diagnostic
and does not change the frozen attribution key. Report monthly results plus the fixed blocks
April-August, September-January, and February-June.

A profile is only an exploratory candidate when all are true:

- at least 100 completed trades and finite mechanics;
- positive net compounded return after 21 bps and after the separate +10 bps stress;
- a family-wise one-sided 99% UTC-day bootstrap lower bound for stressed mean daily log growth
  above zero. Bonferroni across five frozen profiles makes the per-profile confidence 99.8%
  (`0.998`). Use all calendar days (zero on no-exit days), 10,000 resamples, and seed `20260782`;
- positive stressed compounded return in at least 12 of 15 calendar months and every five-month
  block;
- base-cost maximum drawdown at most 1,000 bps;
- no pair contributes more than 40% of completed trades;
- all input files, timestamps, OHLC invariants, selections, fills, exits, fees, and metrics validate.

A passing result remains post-hoc and requires prospective paper confirmation. A failing result is
recorded honestly; the parameters are not repaired on the same 15 months.

## Outcome And Evidence

The one frozen full run completed at
`labs/results/low-anchor-momentum/full-20260703-v1` with status
`NO_SUPPORTED_LOW_ANCHOR_MOMENTUM_PROFILE`. All five profiles failed. The least-negative
full-slot compounded result was `below_low_fixed_3h` at -94.3054% after the 21-bps charge; the
least-negative mean was `above_low_fixed_3m` at -21.3322 bps/trade. Every profile had negative
gross mean return before fees, 0/15 positive stressed months, and 0/3 positive stressed blocks.

Two independent read-only reconstructions completed with zero actual mismatches. The mechanics
replay rebuilt all 69,417 attempts and 21,837 trades from the 701,280-row OHLC archive. The
statistics replay verified archive/source/config/artifact hashes, fee identities, compounding,
drawdown, all 2,280 daily rows, 75 monthly rows, the 456-day bootstrap, blocks, and gates.

Verification passed 34 focused tests, Ruff, strict mypy, formatting, the architecture check, and
the secret scan. The repository-wide suite passed 422 tests and had one unrelated existing UI
failure because `data/klines/public_2y_top_halal_5m` is absent. The Makefile's system-Python test
command also lacks its configured pytest-cov plugin; the full suite was therefore run with the
project virtual environment.

## Expected Files

- `src/quantbot/research/low_anchor_momentum.py`
- `scripts/backtest_low_anchor_momentum.py`
- `config/low-anchor-momentum.research.yaml`
- focused tests
- `labs/results/low-anchor-momentum/**`
- a research report, plot, and experience-memory update

## Milestones

- [x] Implement deterministic signal, limit-fill, fixed/dynamic-exit, and portfolio invariants.
- [x] Implement the local archive loader, provenance, configuration, and tests.
- [x] Pass static checks, validate-only, and a bounded mechanics smoke.
- [x] Run the five frozen profiles once over the full 15 months.
- [x] Independently audit attempts, fills, exits, fees, equity, and hashes.
- [x] Record the result and close the plan.

## Decision Log

- 2026-07-03: Both plausible meanings of “3” and both directions around the one-hour low are
  predeclared rather than selecting whichever interpretation looks profitable afterward.
- 2026-07-03: One-minute OHLC can only provide a touch-fill proxy, not queue or intrabar sequence.
  The simulation forbids same-bar entry/exit and includes a trade-through sensitivity so optimistic
  fill assumptions are visible.
- 2026-07-03: The single frozen full run completed at
  `labs/results/low-anchor-momentum/full-20260703-v1`. None of the five profiles passed; reporting
  and independent reconciliation remain before plan closure.
- 2026-07-03: Both independent replays found zero actual mismatches. The final report is
  `docs/research/low-anchor-momentum-limit-backtest-report-2026-07-03.md`; the result is rejected
  and remains operational `NO_TRADE`.
