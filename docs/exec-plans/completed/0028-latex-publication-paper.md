# ExecPlan 0028: LaTeX Publication Paper

Status: completed on 2026-07-20

Date: 2026-06-29

## Goal

Create an academic-style LaTeX publication that documents the Quantbot research program, including datasets, periods, architectures, training protocols, validation methods, figures, tables, successful signals, failed strategies, and safety constraints.

## Safety Constraints

- Research-only documentation.
- Do not describe or introduce any Binance mainnet order path.
- Preserve the `NO_TRADE` conclusion for unpromoted strategies.
- Clearly mark validation-tuned results versus causal or holdout evidence.

## Checklist

- [x] Create LaTeX publication tree under `latex-publication/`.
- [x] Generate result tables from recorded strategy evidence.
- [x] Generate publication figures.
- [x] Add architecture diagrams for All4One and One4All.
- [x] Add data-period, label-construction, and holdout diagnostics.
- [x] Expand paper with training methods, model details, datasets, periods, and conclusions.
- [x] Add build instructions and Makefile fallbacks for TeX engines.
- [x] Add author metadata and local arXiv-style preprint template.
- [x] Harden manuscript against arXiv moderation risks by sharpening the contribution, adding related work, reducing internal-project wording, and improving reproducibility language.
- [x] Incorporate completed study families through 2026-07-19, with explicit no-promotion conclusions and artifact pointers.
- [x] Document the meaning and resolution path for arXiv's `incomplete` status.
- [x] Add an AI-agent-assisted workflow section that separates human-supervised research automation from the shadow-only runtime supervisor and from trading authority.
- [x] Create and document six project-local AI-agent skills under `.agents/skills/`.

## Artifacts

- Paper source: `latex-publication/main.tex`
- arXiv-style template: `latex-publication/arxiv.sty`
- Bibliography: `latex-publication/references.bib`
- Asset generator: `latex-publication/scripts/generate_publication_assets.py`
- Figures: `latex-publication/figures/`
- Tables: `latex-publication/tables/`
- Build instructions: `latex-publication/README.md`

## Notes

The local workspace builds successfully with `tectonic`.  The common external `arxiv.sty` package
was not available in the TeX bundle, so the publication includes a small local
`latex-publication/arxiv.sty` preprint layout.  The current PDF is 14 pages with 3 figures and 5
tables.  The verified minimal archive is
`latex-publication/archive/arxiv-submission-audited-2026-07-20.zip`.  That historical package is now archived
and superseded by the 23-page package recorded in completed ExecPlan 0079; it must not be uploaded.

## 2026-07-20 Revision Evidence

- Updated manuscript source and compiled PDF: `latex-publication/main.tex` and
  `latex-publication/main.pdf`.
- Recast the paper as an audit of the prediction--policy disconnect across artifact-backed candle
  studies rather than as a catalog of loosely comparable model results.
- Extended the unchanged frozen mandatory-daily policy through July 19 and disclosed its predecessor
  search: at least 946 enumerated candidates across eight July 9 summaries, plus earlier campaigns.
- Added a fail-closed empirical-evidence audit at
  `latex-publication/scripts/audit_empirical_evidence.py`; its summary is
  `labs/results/paper-evidence-audit-20260720/summary.json` and reports
  `PASS_WITH_DISCLOSED_LIMITATIONS`, `trade_authorized: false`, and `NO_TRADE`.
- Updated author metadata from the account information supplied for the pending arXiv draft.
- `incomplete` on arXiv means the draft was not finalized; it is not a rejection or a TeX-processing status. The exact outstanding field is visible only after opening the submission's **Update** workflow.
- The AI-first revision states that five skills supported evidence synthesis, chronology audits,
  experience memory, manuscript maintenance, and packaging preparation; the cataloged shadow-review
  skill was not used for the economic evidence, and none can route or alter a trade.
- AI disclosure is motivated by WAME transparency guidance, but full conformance is not claimed
  because neither a complete prompt transcript nor the exact service build was retained.  Separately
  tasked agent critiques are not described as independent external peer review.

## 2026-07-20 Referee And Artifact-Integrity Pass

The earlier draft overstated the evidential status of the May--June One4All diagnostic and allowed
publication figures to fall back to hard-coded numbers when source artifacts were absent.  This
pass treats those discoveries as mandatory corrections, not cosmetic edits.

- [x] Run separately tasked internal-agent manuscript, chronology, methods, and reference critique
  passes without describing them as independent external review.
- [x] Confirm that the nominal One4All 30-day period was previously exposed to architecture
  selection, lacked a four-hour purge at both split boundaries, and used same-close entry.
- [x] Confirm that the two One4All summary directories and the earlier rotation figure inputs are
  absent locally, while the publication asset generator silently substitutes hard-coded values.
- [x] Remove silent empirical fallbacks and make publication generation fail closed.
- [x] Replace heterogeneous hard-coded comparisons with an artifact-backed evidence ledger that
  records period, support, cost, metric definition, benchmark, and data status.
- [x] Extend the already-frozen July mandatory-daily policy only on later data, without retuning,
  and record the result as a short prospective diagnostic.
- [x] Add descriptive uncertainty, search-budget, fee-break-even, and artifact-provenance checks.
- [x] Reframe the One4All values as a repartitioned archival diagnostic, not an unseen
  holdout, and remove unsupported empirical figures.
- [x] Expand related work with the closest walk-forward crypto trading, policy-learning,
  rare-event evaluation, and AI-disclosure sources.
- [x] Rebuild and visually inspect the 14-page PDF from the corrected source.
- [x] Build a new minimal arXiv source archive from only referenced files, compile it after
  extraction, verify its contents, and record its final filename.  The ten-file archive is
  `latex-publication/archive/arxiv-submission-audited-2026-07-20.zip` (SHA-256
  `829512a59397188442f43cf52e19fc7a6b24a6d12ec91f6638cc11668502d327`); the extracted build is
  14 pages with source-identical text.  This records the historical package only; completed
  ExecPlan 0079 identifies the current upload archive.
