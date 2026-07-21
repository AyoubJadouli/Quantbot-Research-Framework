# Regime Rotation Latest Three-Month Diagnostic

Status: completed diagnostic; operational `NO_TRADE`

Last updated: 2026-07-06

## Compact Summary

The canonical guarded regime-rotation baseline and the post-hoc fine-tuned regime-rotation
candidate were sliced over the latest three complete months available in the official daily
archive artifacts: April-June 2026, executed from 2026-04-01 through terminal liquidation at
2026-07-01. At all frozen cost scenarios, both guarded variants selected `NO_TRADE` in April,
May, and June, preserving 100.00 USDT with zero drawdown. Equal-weight hold and the fixed60 top-one
control both lost capital. This is consumed diagnostic evidence only and does not change the
operational `NO_TRADE` decision.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| Canonical `guard12_baseline`, 31 bps | Apr-Jun 2026 | 100.00 -> 100.00 USDT | Equal-weight hold 100.00 -> 86.06 USDT | 0 active days | 0 / 0 | `NO_TRADE` in all three months |
| Canonical `guard12_cap2`, 31 bps | Apr-Jun 2026 | 100.00 -> 100.00 USDT | Same | 0 active days | 0 / 0 | Same `NO_TRADE` decisions |
| Post-hoc fine-tuned `guard12_baseline`, 31 bps | Apr-Jun 2026 | 100.00 -> 100.00 USDT | Same | 0 active days | 0 / 0 | Same `NO_TRADE` decisions |
| Post-hoc fine-tuned `guard12_cap2`, 31 bps | Apr-Jun 2026 | 100.00 -> 100.00 USDT | Same | 0 active days | 0 / 0 | Same `NO_TRADE` decisions |
| Fixed60 top-one control, 31 bps | Apr-Jun 2026 | 100.00 -> 67.96 USDT | Same | 61 active days | 0 / 2 | May ETH then June BNB; -35.20% reset max drawdown |

## Evidence

- Diagnostic summary: `labs/results/regime-rotation-latest-3m-20260706/summary.json`
- Strategy summary: `labs/results/regime-rotation-latest-3m-20260706/strategy-summary.csv`
- Monthly slice: `labs/results/regime-rotation-latest-3m-20260706/monthly-slice.csv`
- Decision slice: `labs/results/regime-rotation-latest-3m-20260706/decisions-slice.csv`
- Canonical source artifacts: `labs/results/robust-regime-rotation/consumed-5y-20260705-v3/`
- Fine-tuned source artifacts:
  `labs/results/regime-rotation-fine-tune/posthoc-20260706-v1/best-spec-artifacts/`
- Related experiences:
  `docs/experiences/robust-regime-rotation-concentration-2026-07-05.md`,
  `docs/experiences/regime-rotation-fine-tune-2026-07-06.md`

## Parameters And Assumptions

- Window: latest complete three months on 2026-07-06, i.e. 2026-04-01 to 2026-07-01 exclusive.
- Costs: frozen 21, 31, and 51 bps round-trip scenarios; 31 bps is the primary comparison.
- Starting equity: 100 USDT reset at 2026-04-01 for the diagnostic summary.
- Data: previously generated official Binance Spot daily archive artifacts, not a new promotion
  trial.
- Safety/compliance: research-only, long-only, fully funded spot simulation. No broker, credential,
  order, testnet, or mainnet path.

## What Worked

- The guarded rotation logic abstained during a bad three-month slice for the benchmark universe.
- Capital was preserved at all cost settings, while equal-weight hold lost about 13.94% at 31 bps
  and fixed60 top-one lost about 32.04% at 31 bps.
- The diagnostic artifact is auditable back to the canonical and fine-tuned full-window outputs.

## What Failed

- The latest three complete months produced no active guarded regime-rotation trades, so there is
  no new active-return evidence.
- The result is a slice of consumed artifacts through June 2026, not a pristine prospective
  validation window.

## Decision

Treat the latest-three-month result as a capital-preservation diagnostic only. Keep both guarded
regime-rotation variants research-only with operational action `NO_TRADE`.

## Next Action

- Continue prospective observation only from a pre-registered spec.
- Do not tune thresholds, exits, or concentration rules from this three-month slice.
