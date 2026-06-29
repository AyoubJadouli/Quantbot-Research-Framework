# ExecPlan 0028: LaTeX Publication Paper

Status: active, publication source generated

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

## Artifacts

- Paper source: `latex-publication/main.tex`
- arXiv-style template: `latex-publication/arxiv.sty`
- Bibliography: `latex-publication/references.bib`
- Asset generator: `latex-publication/scripts/generate_publication_assets.py`
- Figures: `latex-publication/figures/`
- Tables: `latex-publication/tables/`
- Build instructions: `latex-publication/README.md`

## Notes

The local workspace builds successfully with `tectonic` through `make pdf`.  The common external `arxiv.sty` package was not available in the TeX bundle, so the publication includes a small local `latex-publication/arxiv.sty` preprint layout.  The Makefile regenerates assets and then tries `latexmk`, `tectonic`, or `pdflatex`/`bibtex` when available.
