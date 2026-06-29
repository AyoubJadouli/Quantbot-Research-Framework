# Quantbot Research Paper

This directory contains an academic-style LaTeX paper summarizing the Quantbot strategy research through 2026-06-29.

## Contents

- `main.tex`: paper source.
- `arxiv.sty`: local arXiv-style preprint layout used by `main.tex`.
- `references.bib`: bibliography.
- `figures/`: generated PDF and PNG figures.
- `tables/`: generated CSV and LaTeX tables.
- `scripts/generate_publication_assets.py`: reproducible asset generator.

## Build

Regenerate figures and tables:

```bash
../.venv/bin/python scripts/generate_publication_assets.py
```

Build the paper when a TeX engine is installed:

```bash
latexmk -pdf main.tex
```

or simply:

```bash
make pdf
```

The Makefile tries `latexmk`, then `tectonic`, then `pdflatex`/`bibtex`.

If none are installed, the smallest convenient option on macOS is usually:

```bash
brew install tectonic
```

For a fuller TeX distribution:

```bash
brew install --cask mactex-no-gui
```

Manual fallback when `pdflatex` and `bibtex` are installed:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

This workspace currently builds with `tectonic` through `make pdf`.

## arXiv Positioning

The manuscript is now framed as a negative empirical study of intraday crypto sequence models under chronological validation.  The most natural primary categories are likely `q-fin.ST` or `q-fin.TR`; `cs.LG` should be secondary only if the machine-learning methodology is emphasized in a future revision.

If submitting TeX source, include `main.tex`, `references.bib`, `arxiv.sty`, `figures/*.pdf`, and `tables/*.tex`.  The local `arxiv.sty` is a minimal preprint layout used because the local TeX bundle did not provide the common external package.
