# Low-Anchor Inverse Weakness Backtest

Status: controlled inverse rejected; `NO_TRADE`

Last updated: 2026-07-03

## Compact Summary

The Plan0053 cross-pair signal was reversed without changing any other mechanic: select the
weakest completed 120-minute return strictly below -0.5%, then run the same five long-only Spot
limit/exit profiles. Inverse selection increased fills in every profile but all remained negative
after 21 bps. The below-low three-hour profile was best at -20.51 bps/trade and -99.74%
compounding. The three-minute inverse reached 118.88 fills/day yet compounded to effectively
-100%. A literal short inversion was also fee-negative and remained non-executable.

## Key Results

| Profile | Attempts / fills | Gross mean | Net21 mean | Compounded | Result |
|---|---:|---:|---:|---:|---|
| Above-low fixed 3h | 6,339 / 4,499 | -1.460 bps | -22.460 bps | -99.9966% | Reject |
| Above-low dynamic 3h | 5,813 / 4,199 | -0.917 bps | -21.917 bps | -99.9917% | Reject |
| Above-low fixed 3m | 59,752 / 54,210 | -0.192 bps | -21.192 bps | ~-100% | Reject |
| Below-low fixed 3h | 9,190 / 2,838 | +0.493 bps | -20.507 bps | -99.7364% | Reject |
| Trade-through fixed 3h | 6,261 / 4,418 | -2.544 bps | -23.544 bps | -99.9975% | Reject |

Every profile had 0/15 positive stressed months and 0/3 positive blocks. All passed count and
concentration gates but failed base/stressed return, bootstrap, month, block, and drawdown gates.

The only positive gross profile, below-low fixed 3h, compounded +2.81% only when costs were set to
zero. Its log-compounding break-even round-trip cost was 0.0976 bps versus the frozen 21 bps. The
apparent gross pocket is therefore not executable evidence.

## Artifacts

- Summary: `labs/results/low-anchor-inverse/full-20260703-v1/summary.json`
- CSV ledgers: `labs/results/low-anchor-inverse/full-20260703-v1/`
- Plot: `labs/results/low-anchor-inverse/full-20260703-v1/plots/low-anchor-inverse-backtest.png`
- Report: `docs/research/low-anchor-inverse-weakness-backtest-report-2026-07-03.md`
- Plan: `docs/exec-plans/completed/0054-low-anchor-inverse-weakness-backtest.md`
- Wrapper/runner: `src/quantbot/research/low_anchor_inverse.py` and
  `scripts/backtest_low_anchor_inverse.py`

Commands:

```bash
.venv/bin/python scripts/backtest_low_anchor_inverse.py --validate-only
.venv/bin/python scripts/backtest_low_anchor_inverse.py --smoke-days 1 \
  --out labs/results/low-anchor-inverse/smoke-20260703-v1
.venv/bin/python scripts/backtest_low_anchor_inverse.py \
  --out labs/results/low-anchor-inverse/full-20260703-v1
.venv/bin/python scripts/generate_low_anchor_inverse_plot.py
```

Independent raw replay matched all 87,355 attempts and 70,164 trades. A separate audit completed
2,342,417 provenance/statistical checks. Both found zero substantive mismatches. Summary SHA-256:
`34c16804fb037e9938a64436c52e5c099684a7e9709dabf4ae5ec3c13cb125e2`.

## What Was Learned

Weakness selection creates many more entries, especially for the three-minute timeout, but does
not change the basic economics. Four profile means improved by only 0.11-0.91 bps/trade, while the
dynamic mean worsened by 0.10 bps. These changes are tiny relative to 21 bps.

The literal short diagnostic on the original trades was also negative after fees: its best net
mean was -18.35 bps/trade. Direction reversal cannot manufacture enough gross movement to pay the
turnover cost.

## Decision

Retain `NO_TRADE`. Do not tune the inverse threshold or mechanics on the consumed interval. No
margin, short-selling, derivative, broker, testnet, or mainnet path was added. A new attempt needs
prospective evidence for a gross edge materially above all-in costs.
