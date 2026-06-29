# ExecPlan 0031: README Research Framework And Reference Expansion

Status: active, complete

Date: 2026-06-29

## Objective

Rewrite the README from scratch as a research-framework-to-production guide and expand the academic paper references so the project is easier to understand as a disciplined research platform.

## Scope

- Replace `README.md` with a fresh guide focused on research workflow, promotion gates, safety boundaries, and production readiness.
- Add more scholarly references to `latex-publication/references.bib`.
- Cite the new references in `latex-publication/main.tex`.
- Rebuild the LaTeX paper without restoring large local data/results.

## Non-goals

- No strategy or execution behavior changes.
- No live Binance mainnet order path.
- No reintroduction of personal identifiers.
- No restoration of deleted generated data or heavy labs artifacts.

## Safety Impact

Documentation-only.  Must preserve research-only, fail-closed, and no-mainnet constraints.

## Design

Keep the README practical and operational: what the project is, how to work with it, how experiments are recorded, how evidence graduates toward production, and what remains blocked.  Keep references in the paper source rather than relying on external generated labs artifacts.

## Files Expected To Change

- `README.md`
- `latex-publication/main.tex`
- `latex-publication/references.bib`
- `docs/exec-plans/active/0031-readme-research-framework-and-reference-expansion.md`

## Implementation Milestones

- [x] Verify candidate references.
- [x] Add references and citations.
- [x] Rewrite README.
- [x] Rebuild PDF and run checks.

## Test Plan

- `.venv/bin/python -m py_compile latex-publication/scripts/generate_publication_assets.py`
- `cd latex-publication && make pdf`
- `rg` privacy scan for removed identifiers.
- `scripts/secret_scan.py .`

## Acceptance Criteria

- README explains how to use the repo as a research framework moving toward production readiness.
- Paper builds after reference expansion.
- No personal identifiers are reintroduced.
- No large generated data is restored.

## Final Evidence

- Rewrote `README.md` from scratch as a research-framework-to-production guide.
- Expanded `latex-publication/references.bib` with additional finance, cryptocurrency, deep-learning, calibration, and backtest-overfitting references.
- Updated `latex-publication/main.tex` related-work citations.
- `.venv/bin/python -m py_compile latex-publication/scripts/generate_publication_assets.py`: pass.
- `cd latex-publication && make pdf`: pass; regenerated anonymized `main.pdf`.
- Privacy scan for removed name, email, affiliation, and local absolute path strings: no matches.
- `.venv/bin/python scripts/secret_scan.py .`: `secret_scan=PASS`.
- No non-venv files larger than 10MB found.
- `du -sh data labs latex-publication .venv`: `data=4.0K`, `labs=68K`, `latex-publication=2.3M`, `.venv=1.2G`.
