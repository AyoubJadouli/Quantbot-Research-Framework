# ExecPlan 0054: Spot-Safe Inverse Weakness Backtest

Status: completed

Date: 2026-07-03

## Objective

Test the controlled, spot-safe inverse of Plan0053 over the identical 15-month ten-pair one-minute
archive. Reverse only the cross-pair information signal: instead of selecting the strongest pair
above +0.5% over two hours, select the weakest pair below -0.5%. Keep every entry, exit, fee,
capital-slot, attribution, and validation rule unchanged so any difference is attributable to the
signal inversion rather than post-result parameter repair.

This is research-only. It remains long-only and fully funded; it does not implement margin,
borrowing, derivatives, short-selling, testnet orders, or mainnet orders.

## Frozen Interpretation

### Inverse Signal

- Data and decision window are identical to Plan0053: local Binance Spot one-minute OHLCV for ten
  pairs, with trades from `2025-04-01T00:00:00Z` through `2026-07-01T00:00:00Z` exclusive and
  March 2025 used only for history.
- At completed minute `t`, calculate each pair's actual rolling 120-minute return as
  `close[t] / open[t-119] - 1`.
- Eligibility is strict: actual return must be below `-0.5%`.
- Select the minimum actual return, meaning the most negative pair. Exact ties use the lowest pair
  index.
- One pending order or open position blocks every new signal across all pairs.

### Controlled Mechanics

Everything after pair selection is frozen to Plan0053:

- completed one-hour low is `min(low[t-59:t+1])`;
- order is active on `t+1` through `t+30`, with open-cross and OHLC-touch fill conventions;
- unfilled cancellation and completed exit bars may signal again from that same close;
- all profiles share the strict `t+209 < trade_end_index` attempt cutoff;
- no entry and exit in the same bar;
- fixed exits check target before timeout, use target price on favorable opening gaps, and time out
  at `f+179` for three hours or `f+2` for three minutes;
- dynamic exit may arm from the fill-bar close but only acts from the following bar, never widens,
  honors adverse gaps, and uses the same 180-minute timeout;
- all gate attribution uses the exit bar's UTC open-time label, while the effective event timestamp
  remains diagnostic;
- one fully funded global capital slot compounds sequentially.

## Frozen Profiles

Exactly the same five profiles are evaluated, now under the inverse weakness selector:

1. `primary_above_low_fixed_3h`
2. `above_low_dynamic_trail_3h`
3. `above_low_fixed_3m`
4. `below_low_fixed_3h`
5. `above_low_trade_through_3h`

No offset, horizon, target, trail, confirmation rule, stop, or sixth profile may be added after an
inverse result becomes visible.

## Economics And Gate

- Subtract 21 bps exactly once from every completed long round trip.
- Report the separate additional 10-bps stress.
- Use the same descriptive gate as Plan0053: at least 100 trades; positive base and stressed
  compounding; family-wise one-sided 99% daily-log bootstrap using per-profile confidence `0.998`,
  10,000 resamples, seed `20260782`, and all 456 calendar days; at least 12/15 positive stressed
  months and all three positive five-month blocks; maximum base drawdown 1,000 bps; maximum pair
  share 40%; complete finite mechanics and provenance.
- Trades aggregate by exit-bar open UTC day/month.
- The complete interval is already consumed. A pass is at most an exploratory candidate for a new
  prospective paper period and never authorizes trading.

## Non-Executable Short Diagnostic

The literal directional inverse of each original long trade would require short-selling and is
outside the Spot/fully-funded policy. The report may calculate the algebraic diagnostic
`short_gross_bps = -original_long_gross_bps` and subtract the same 21/+10 bps to show its fee
ceiling. This diagnostic must remain separate from the inverse weakness strategy, must not receive
a promotion gate, and must not create broker or order code.

## Implementation Boundary

- Preserve the exact Plan0053 core, runner, configuration, and result artifacts and their hashes.
- Implement inverse selection in a new wrapper/module and runner. The wrapper may negate the
  causal ranking score internally, but persisted attempts must contain the actual negative
  trailing return, not its positive ranking magnitude.
- Validate that profile mechanics and economic calculations remain byte-for-byte or numerically
  identical to the base engine conditional on the selected signals.
- Validate-only must not call the profile backtest.
- A bounded smoke is mechanics-only and `evidence_eligible=false`.
- Execute one frozen full inverse run only after a pre-metric independent audit approves it.

## Expected Files

- `src/quantbot/research/low_anchor_inverse.py`
- `scripts/backtest_low_anchor_inverse.py`
- `config/low-anchor-inverse.research.yaml`
- focused tests
- `labs/results/low-anchor-inverse/**`
- inverse plot, report, and experience-memory update

## Outcome And Evidence

The single frozen full run completed at
`labs/results/low-anchor-inverse/full-20260703-v1` with status
`NO_SUPPORTED_INVERSE_WEAKNESS_PROFILE`. All five profiles failed. The least-negative inverse was
`below_low_fixed_3h` at -20.5072 bps/trade and -99.7364% full-slot compounding after 21 bps. The
three-minute profile reached 118.88 fills/day but compounded to effectively -100%.

Only `below_low_fixed_3h` had positive arithmetic gross mean, +0.4928 bps/trade. Its zero-cost gross
compounding was +2.81%, but its log-compounding break-even round-trip cost was only 0.0976 bps,
versus the frozen 21 bps. All profiles had 0/15 positive stressed months and 0/3 positive blocks.

Independent raw reconstruction matched all 87,355 attempts and 70,164 trades with zero
substantive mismatches. A second audit completed 2,342,417 CSV/JSON/provenance checks with zero
mismatches. Both verified strict negative selection, all mechanics, fees, statistics, hashes, and
the unchanged nine-file Plan0053 contract.

Verification passed 59 combined Plan0053/0054 focused tests, Ruff, grouped strict mypy checks,
formatting, the architecture check, and the secret scan. The shared Plan0053 artifacts and plot
remain hash-identical.

## Milestones

- [x] Implement and test the strict minimum-return inverse selector without changing Plan0053.
- [x] Implement fail-closed inverse configuration, local runner, and provenance.
- [x] Pass static checks, validate-only, and a bounded non-evidentiary smoke.
- [x] Run the five inverse profiles once over the full 15 months.
- [x] Independently reconcile mechanics, fees, statistics, and hashes.
- [x] Record the result and close the plan.

## Decision Log

- 2026-07-03: “Reverse” is implemented as a long-only inverse signal, not a prohibited short or
  sell-before-owning path.
- 2026-07-03: Only the selection sign changes. Reusing all five mechanics profiles creates a
  controlled comparison and prevents “smart inverse” from becoming an outcome-tuned redesign.
- 2026-07-03: A literal short inversion is limited to algebraic, explicitly non-executable fee
  diagnostics.
- 2026-07-03: The frozen inverse increased fills in every profile but none passed. The report is
  `docs/research/low-anchor-inverse-weakness-backtest-report-2026-07-03.md`; retain operational
  `NO_TRADE` and reject both the spot-safe inverse and literal-short diagnostic.
