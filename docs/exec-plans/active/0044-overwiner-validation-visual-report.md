# ExecPlan 0044: OverWiner Same-Window Validation Visual Report

Status: complete

Date: 2026-07-02

## Objective

Generate reproducible images and a Markdown report that compare the unattainable future-aware
OverWiner oracle with the causal model backtest on exactly the same January 2026 policy-validation
window. Document the architecture, chronology, costs, gates, results, and limitations with Mermaid
diagrams.

## Scope

- Shared window: 2026-01-01 00:00 UTC through 2026-01-31 22:59 UTC inclusive.
- Recompute the perfect-possibility upper bound using dynamic programming over stored 1-to-60-minute
  targets, restricting every oracle exit to the shared window.
- Plot the causal operational `NO_TRADE` result and the rejected validation diagnostic from the
  frozen full-campaign artifacts on that same window.
- Use 100 USDT starting equity and targets already net of 21 bps per completed round trip.
- Save machine-readable comparison metrics and oracle trades with the figures.
- Write a source-linked Markdown report with architecture, training/selection flow, exact results,
  Mermaid diagrams, and explicit anti-leakage disclosures.

## Non-Goals

- No tuning, retraining, threshold changes, or promotion.
- No claim that the oracle is causal, learnable, or achievable.
- No use of February-June outcomes to change the January comparison.
- No live/testnet order path or inference/execution integration.

## Acceptance Criteria

- Both figures use identical x-axis boundaries and state the 21 bps included cost.
- Oracle trades cannot exit after the validation window and do not overlap.
- Causal diagnostic values reproduce the saved January trade ledger and summary.
- Operational `NO_TRADE` remains visually and textually distinct from the rejected diagnostic.
- The report includes at least one Mermaid architecture diagram and one chronology/data-flow
  diagram.
- Script, figures, CSV/JSON, report, and durable experience-memory update are linked.

## Final Evidence

- Strict shared interval: 44,580 rows from 2026-01-01 00:00 through 2026-01-31 22:59 UTC; every
  oracle and causal exit remains inside the interval.
- Future-aware oracle: 3,660 trades, 3,660 wins, 105,938.1571 summed net bps, 100 to
  3,835,538.43 USDT, 58.77% exposure. Independent recomputation matched log growth to floating-point
  precision.
- Causal diagnostic: three trades, two wins, 197.8157 summed net bps, 100 to 101.98, but failed
  minimum trades, Brier, and ECE. Operational result remains `NO_TRADE`, flat at 100.
- Images: `labs/results/overwiner-validation-visual-report-20260702/` (both 2520×1620 PNG).
- Report: `docs/research/overwiner-validation-backtest-report-2026-07-02.md` with three Mermaid
  diagrams, exact architecture, chronology, costs, gates, limitations, and artifact links.
- Generator/optimizer: `scripts/generate_overwiner_validation_report.py` and
  `src/quantbot/research/overwiner_validation_report.py`.
- Machine evidence: `comparison.json`, `oracle-validation-trades.csv`, and verified SHA-256 values
  in `artifact-manifest.json`.
- Focused oracle optimizer tests, Ruff, strict mypy, architecture check, and artifact-hash checks
  passed.
