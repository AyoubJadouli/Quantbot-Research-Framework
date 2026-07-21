# OverWiner Spot-Safe Inverse Weakness Backtest

Date: 2026-07-03

Decision: reversing the signal increases frequency but does not create net edge; operational
`NO_TRADE`

## Outcome

The controlled inverse selected the weakest of ten pairs whenever its completed rolling two-hour
return was strictly below -0.5%. It remained a fully funded long-only Spot strategy: after pair
selection, all five limit, fill, target, trail, timeout, capital-slot, fee, and validation rules
were identical to the original Plan0053 test.

No inverse profile passed. The below-low three-hour variant was least negative at -20.51 net bps
per trade and -99.74% sequential full-slot compounding. The three-minute variant generated 118.88
fills/day, but lost essentially 100% of capital. All five profiles had 0/15 positive stressed
months and 0/3 positive stressed five-month blocks.

![Spot-safe inverse weakness descriptive backtest](../../labs/results/low-anchor-inverse/full-20260703-v1/plots/low-anchor-inverse-backtest.png)

## Frozen Inverse Results

| Profile | Attempts | Fills | Fills/day | Fill rate | Gross mean | Net mean (21 bps) | Net win rate | Net compounded | +10-bps stress | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Above-low fixed, 3h | 6,339 | 4,499 | 9.87 | 70.97% | -1.460 bps | -22.460 bps | 69.99% | -99.9966% | -99.99996% | Fail |
| Above-low dynamic trail, 3h | 5,813 | 4,199 | 9.21 | 72.23% | -0.917 bps | -21.917 bps | 66.09% | -99.9917% | -99.99988% | Fail |
| Above-low fixed, 3m | 59,752 | 54,210 | 118.88 | 90.72% | -0.192 bps | -21.192 bps | 9.01% | ~-100.0000% | ~-100.0000% | Fail |
| Below-low fixed, 3h | 9,190 | 2,838 | 6.22 | 30.88% | +0.493 bps | -20.507 bps | 73.40% | -99.7364% | -99.9847% | Fail |
| Above-low trade-through, 3h | 6,261 | 4,418 | 9.69 | 70.56% | -2.544 bps | -23.544 bps | 69.10% | -99.9975% | -99.99997% | Fail |

The most active profile exceeded 48 fills/day on 455 of 456 days and had a daily median of 117.
It therefore satisfies the earlier cadence request almost every day, but only by paying the
21-bps charge 54,210 times. Frequency is not profitability.

## Controlled Comparison With The Original Signal

| Profile | Original fills | Inverse fills | Original net mean | Inverse net mean | Mean change |
|---|---:|---:|---:|---:|---:|
| Above-low fixed, 3h | 3,355 | 4,499 | -22.648 bps | -22.460 bps | +0.188 bps |
| Dynamic trail, 3h | 3,151 | 4,199 | -21.821 bps | -21.917 bps | -0.096 bps |
| Fixed, 3m | 10,742 | 54,210 | -21.332 bps | -21.192 bps | +0.140 bps |
| Below-low fixed, 3h | 1,307 | 2,838 | -21.414 bps | -20.507 bps | +0.907 bps |
| Trade-through fixed, 3h | 3,282 | 4,418 | -23.653 bps | -23.544 bps | +0.109 bps |

Inverse selection raised fills in all five profiles. Four mean changes were slightly favorable,
one was unfavorable, and none approached fee break-even. Every inverse compounded result was
worse than its corresponding original because the strategy repeated a negative net expectation
more often.

## The Only Positive Gross Pocket

`below_low_fixed_3h` was the only inverse profile with positive arithmetic gross mean:

- +0.493 gross bps/trade before costs;
- +2.81% sequential gross compounding if all costs are artificially set to zero;
- -20.507 bps/trade and -99.736% compounding after the frozen 21-bps charge;
- -30.507 bps/trade and -99.985% under the separate +10-bps stress.

Because of volatility drag and 2,838 repetitions, its constant round-trip cost ceiling for zero
log-compounded return was only **0.0976 bps**. The frozen 21-bps cost is about 215 times that
ceiling, before adding any unmodeled spread, latency, or queue risk. This is not a usable edge.

Its 765 three-hour timeout exits averaged -106.56 gross bps. The 2,073 fixed target/open exits
created a high win rate, but the losing tail remained much larger than a +40-bps winner.

## Literal Short Inversion Diagnostic

A literal directional inverse would sell an asset before owning it and is outside the project's
fully funded Spot policy. No short, margin, borrowing, derivative, broker, or order code was added.
For completeness, the prior long trades were inverted algebraically as a non-executable fee
diagnostic: `short_gross = -original_long_gross`, followed by the same 21-bps charge.

| Original trade stream | Diagnostic short gross mean | Diagnostic net21 mean | Diagnostic compounded |
|---|---:|---:|---:|
| Above-low fixed, 3h | +1.648 bps | -19.352 bps | -99.8669% |
| Dynamic trail, 3h | +0.821 bps | -20.179 bps | -99.8497% |
| Fixed, 3m | +0.332 bps | -20.668 bps | ~-100.0000% |
| Below-low fixed, 3h | +0.414 bps | -20.586 bps | -93.6354% |
| Trade-through fixed, 3h | +2.653 bps | -18.347 bps | -99.7858% |

Even the prohibited literal inverse would remain deeply negative after fees. This table is not a
strategy, a promotion candidate, or permission to short.

## Architecture

```mermaid
flowchart LR
    A[Completed ten-pair 1m OHLC] --> R[Actual rolling 120m returns]
    R --> W{Minimum return<br/>< -0.5%?}
    W -- No --> N[Advance one completed minute]
    W -- Yes --> I[Select weakest pair<br/>tie: lowest pair index]
    I --> B[Unchanged Plan0053 engine<br/>60m low and 30-bar buy window]
    B --> X[Same five fixed / dynamic<br/>exit profiles]
    X --> F[Gross - 21 bps once<br/>separate +10-bps stress]
    F --> G[One-slot compounding<br/>months / blocks / bootstrap]
    G --> Z[All profiles fail<br/>NO_TRADE]
```

The implementation internally negates actual returns only to reuse the frozen selector's
`argmax` path. Every persisted attempt restores and validates the real negative return. The
Plan0053 core, runner, configuration, summary, and five CSV ledgers remained hash-identical.

## Validation And Independent Audit

- Inputs: 450 local Binance Spot archives and 701,280 exact synchronized one-minute rows.
- Decision evidence: April 2025 through June 2026, 456 UTC days and 15 exit-bar months.
- Outputs: 87,355 attempts, 70,164 completed trades, 2,280 daily rows, and 75 monthly rows.
- Every persisted attempt return was finite and strictly below -50 bps.
- Verification passed 59 combined original/inverse focused tests, Ruff, grouped strict mypy,
  formatting, the architecture check, and the secret scan.
- Independent raw replay reconstructed every signal, argmin/tie, anchor, fill, exit, trail,
  timeout, state transition, timestamp, fee, and return with zero mismatches.
- A separate statistics/provenance audit completed 2,342,417 checks with zero mismatches,
  including all archive/artifact hashes, compounding, drawdown, daily rows, the 10,000-sample
  bootstrap at seed `20260782`, months, blocks, and gates.

Every profile passed minimum trade count and pair concentration. Every profile failed the same six
conditions: positive base compounding, positive stressed compounding, positive bootstrap lower
bound, 12 positive stressed months, all positive blocks, and maximum 10% drawdown.

## Evidence

- Summary: `labs/results/low-anchor-inverse/full-20260703-v1/summary.json`
- Attempts/trades/daily/monthly/profile ledgers:
  `labs/results/low-anchor-inverse/full-20260703-v1/`
- Plot: `labs/results/low-anchor-inverse/full-20260703-v1/plots/low-anchor-inverse-backtest.png`
- Core wrapper: `src/quantbot/research/low_anchor_inverse.py`
- Runner: `scripts/backtest_low_anchor_inverse.py`
- Configuration: `config/low-anchor-inverse.research.yaml`
- Plot generator: `scripts/generate_low_anchor_inverse_plot.py`
- Completed plan: `docs/exec-plans/completed/0054-low-anchor-inverse-weakness-backtest.md`

```bash
.venv/bin/python scripts/backtest_low_anchor_inverse.py --validate-only
.venv/bin/python scripts/backtest_low_anchor_inverse.py --smoke-days 1 \
  --out labs/results/low-anchor-inverse/smoke-20260703-v1
.venv/bin/python scripts/backtest_low_anchor_inverse.py \
  --out labs/results/low-anchor-inverse/full-20260703-v1
.venv/bin/python scripts/generate_low_anchor_inverse_plot.py
```

## Decision

Reject both the spot-safe inverse weakness selector and the non-executable literal-short
diagnostic. Reversal increases opportunities but does not bridge the fee hurdle. Do not tune the
-0.5% threshold, low offset, timeout, target, or trail on this consumed period. Any new strategy
needs a predeclared source of gross edge materially larger than costs and a fresh prospective paper
window; operational action remains `NO_TRADE`.
