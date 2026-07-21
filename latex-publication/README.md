# Quantbot Research Paper

This directory contains the source for *Predictive Extrema, Unprofitable Policies: An AI-Assisted Audit of Candle-Based Binance Spot Timing Models*. The current manuscript is a simulation-only negative empirical audit of candle-based Binance Spot timing policies. Its evidence includes observations through 2026-07-19; the provenance, chronology, and source-integrity revision is dated 2026-07-20. The compiled paper is 23 pages with 5 figures and 8 tables.

AI agents assisted the July 20 literature, critique, artifact-audit, documentation, and packaging workflow. They did not make market decisions, authorize trades, or create a Binance mainnet order path. The operational result remains `NO_TRADE`.

## Source and audit files

- `main.tex`: manuscript entry point.
- `arxiv-metadata.md`: copy/paste title, author, abstract, comments, categories, and license reminder; not part of the source ZIP.
- `references.bib`: bibliography.
- `arxiv.sty`: local preprint style required by `main.tex`.
- `scripts/audit_empirical_evidence.py`: fail-closed reconciliation of empirical claims, artifacts, costs, intervals, search history, and model identity.
- `scripts/generate_publication_assets.py`: fail-closed orchestrator for five artifact-backed empirical figure suites and audited table inputs; it invokes the evidence audit and contains no numeric fallbacks.
- `figures/`: PDF publication figures plus non-submission working assets.
- `tables/`: audited LaTeX table inputs plus non-submission working assets.
- `../labs/results/paper-evidence-audit-20260720/summary.json`: machine-readable audit result (`PASS_WITH_DISCLOSED_LIMITATIONS`, `NO_TRADE`).

The absence of a required empirical source is an error. Do not replace a missing artifact with a hard-coded value, reconstructed equity path, or placeholder result.

## Reproduce the audited assets and paper

From `latex-publication/`, run the audit directly, regenerate assets, and compile:

```bash
../.venv/bin/python scripts/audit_empirical_evidence.py
../.venv/bin/python scripts/generate_publication_assets.py
tectonic --keep-logs --keep-intermediates main.tex
```

The generator reruns the audit before writing publication assets. `make pdf` is also supported and selects `latexmk`, then `tectonic`, then `pdflatex`/`bibtex` according to what is installed:

```bash
make pdf
```

If no TeX engine is available on macOS, install one, for example `brew install tectonic`. A full TeX distribution can instead be installed with `brew install --cask mactex-no-gui`.

After compilation, inspect `main.pdf`, including the title and author metadata, all 23 pages, the 5 figures, the 8 tables, references, and page breaks. A successful command alone is not a visual review.

## arXiv category and metadata positioning

Use **Trading and Market Microstructure (`q-fin.TR`)** as the primary category. Use **Statistical Finance (`q-fin.ST`)** and **Machine Learning (`cs.LG`)** as cross-lists. Do not use `cs.AI` as the primary category for this version: AI agents assisted the evidence-integrity workflow, but the paper neither proposes a new artificial-intelligence method nor evaluates an autonomous trading agent. Review the current [arXiv category taxonomy](https://arxiv.org/category_taxonomy) before the final submission.

Keep the arXiv title, author, affiliation, abstract, comments, license, and categories identical to the manuscript and final author choices. In particular, replace metadata from the older *Failure Modes of Intraday Crypto Trading Models Under Chronological Validation* draft rather than carrying it into this revision.

## Exact minimal arXiv source manifest

The submission archive must have these fifteen files, with `main.tex` at the archive root:

1. `main.tex`
2. `references.bib`
3. `arxiv.sty`
4. `figures/evidence_chronology.pdf`
5. `figures/prospective_july_dashboard.pdf`
6. `figures/local_extrema_dashboard.pdf`
7. `figures/paired_daily_dashboard.pdf`
8. `figures/rotation_control_dashboard.pdf`
9. `tables/artifact_provenance.tex`
10. `tables/experimental_contracts.tex`
11. `tables/artifact_backed_evidence.tex`
12. `tables/prediction_policy_disconnect.tex`
13. `tables/adaptive_search_ledger.tex`
14. `tables/local_minimum_all_models.tex`
15. `tables/local_maximum_all_models.tex`

From `latex-publication/`, an explicit package command is:

```bash
zip -X arxiv-submission-final-2026-07-20.zip \
  main.tex references.bib arxiv.sty \
  figures/evidence_chronology.pdf \
  figures/prospective_july_dashboard.pdf \
  figures/local_extrema_dashboard.pdf \
  figures/paired_daily_dashboard.pdf \
  figures/rotation_control_dashboard.pdf \
  tables/artifact_provenance.tex \
  tables/experimental_contracts.tex \
  tables/artifact_backed_evidence.tex \
  tables/prediction_policy_disconnect.tex \
  tables/adaptive_search_ledger.tex \
  tables/local_minimum_all_models.tex \
  tables/local_maximum_all_models.tex
```

Do not use directory wildcards. Exclude `main.pdf`; TeX logs and auxiliary files; PNG, CSV, and cache files; scripts; raw candles and result directories; model checkpoints; credentials or private data; backup files; old submission ZIPs; and unreferenced legacy figures or tables. In particular, earlier `arxiv-submission-*` archives are stale and must not be uploaded.

## Verify the archive in a clean extraction

Test both archive integrity and compilation from the archive root, not from the working source tree:

```bash
unzip -t arxiv-submission-final-2026-07-20.zip
verify_dir="$(mktemp -d)"
unzip -q arxiv-submission-final-2026-07-20.zip -d "$verify_dir"
(cd "$verify_dir" && tectonic --keep-logs main.tex)
```

Confirm that the listing contains exactly the fifteen files above and no enclosing `latex-publication/` directory. Inspect the newly built `$verify_dir/main.pdf` and verify the 23-page, 5-figure, 8-table output before upload. The verified archive SHA-256 is `6a6af4602e01e0cb83acd71a0e5330b0f5558537e2d57eabb98edded6db16fd7`. See the official [arXiv TeX source guidance](https://info.arxiv.org/help/submit_tex.html) for current source restrictions.

`arxiv-submission-final-2026-07-20.zip` is the only upload candidate in this directory.  Superseded
packages are retained under `archive/` for recovery and provenance only; do not upload them.

## Incomplete or expired arXiv drafts

An arXiv status of **incomplete** means the draft has not been submitted; it is not a moderation rejection and does not by itself mean TeX processing failed. For an active draft, open **Update**, accept the submission agreement if requested, replace the source and metadata, resolve category conflicts, inspect the generated PDF, and complete the final **Submit Article** action. Updating an active incomplete draft refreshes its two-week retention period.

The previously shown draft had an expiry date of 2026-07-14. Because this revision is dated 2026-07-20, do not assume that draft still exists. If it has expired or disappeared from the account, start a new submission and upload the newly verified fifteen-file archive. If it is still listed, update it rather than creating a duplicate. The [arXiv submission-status guide](https://info.arxiv.org/help/submit_status.html) describes the current status meanings.
