# ExecPlan 0079: Publication Empirical Visualization Revision

Status: completed

Date: 2026-07-20

## Goal

Replace the manuscript's sparse and primarily illustrative graphics with detailed,
artifact-backed empirical visualizations that let a reader inspect chronology, support, cycle-level
outcomes, cost sensitivity, model-selection results, equity paths, drawdowns, and concentration.

## Safety And Evidence Constraints

- Preserve research-only `NO_TRADE`; no chart may imply trading authority.
- Plot only values loaded from required local artifacts or explicit experimental-contract metadata.
- Fail if a required source, column, row count, cost scenario, or reconciliation check is absent.
- Keep prospective, model-specific later-period, consumed, and post-hoc evidence visually distinct.
- Do not reconstruct missing One4All results or reuse the removed numeric fallbacks.

## Delivered Figures

- Evidence chronology and selection map with split dates, search budgets, support, and evidence class.
- Frozen July mandatory-selector dashboard with all 19 daily cycles, 20/31/51-bps equity paths,
  segment boundary, symbol concentration, and terminal statistics.
- Local-extrema dashboard with all 14 minimum and all 14 maximum models, window scout, later-period
  discrimination/economics, and exact compounded cost break-even diagnostics.
- Paired-daily dashboard with all 15 CV profiles, seven folds, 366 daily marks, seven completed
  cycles, and cost-matched strategy/holding paths.
- Consumed rotation-control dashboard with 45 months of equity, drawdown, monthly returns, the
  November 2024 concentration outlier, and leave-one-month-out wealth.

## Acceptance Criteria

- [x] Every empirical panel is generated fail-closed from an exact source file.
- [x] Headline plotted endpoints reconcile with the evidence audit and manuscript tables.
- [x] Figures remain readable at manuscript page width and are visually inspected after rendering.
- [x] Captions explain data status, cost, support, return definition, and major limitation.
- [x] The manuscript, README, metadata counts, experience memory, and arXiv manifest are updated.
- [x] Focused lint/tests and the evidence audit pass.
- [x] A new minimal ZIP compiles from a clean extraction and contains only referenced sources.

## Verification And Outcome

- `ruff format` and `ruff check` passed for the audit, figure, and orchestration scripts.
- `generate_publication_assets.py` returned `PASS_WITH_DISCLOSED_LIMITATIONS`, no numeric fallbacks,
  `trade_authorized: false`, and `NO_TRADE`.
- Tectonic compiled the working tree and the cleanly extracted archive to 23 pages with 5 figures and
  8 tables; no unresolved citations, overfull boxes, or TeX errors were reported.
- A separately tasked hostile-referee pass inspected the final PDF figures at page size and found no
  publication-blocking visualization issue.
- The exact 15-file upload archive is
  `latex-publication/arxiv-submission-final-2026-07-20.zip`, SHA-256
  `6a6af4602e01e0cb83acd71a0e5330b0f5558537e2d57eabb98edded6db16fd7`.
- Four superseded packages were moved to `latex-publication/archive/`; only the canonical final ZIP
  remains at the publication root.

The empirical-figure complaint is resolved. The operational decision remains `NO_TRADE`.
