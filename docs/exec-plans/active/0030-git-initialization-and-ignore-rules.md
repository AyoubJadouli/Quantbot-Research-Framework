# ExecPlan 0030: Git Initialization And Ignore Rules

Status: active, privacy cleanup complete, blocked on git init approval

Date: 2026-06-29

## Objective

Initialize local Git metadata for the project and expand ignore rules so source, documentation, examples, tests, notebooks, and publication sources can be tracked while local secrets, caches, virtual environments, generated datasets, build output, and heavy research results stay out of version control.

## Scope

- Update root `.gitignore`.
- Add `.gitattributes` for stable text handling and common binary classification.
- Initialize a local Git repository.
- Report the resulting ignored/tracked status.
- Remove local generated data/results and personal identifiers before repository initialization.

## Non-goals

- No commit unless explicitly requested.
- No deletion of existing generated artifacts.
- No change to strategy, ML, risk, execution, compliance, or supervisor behavior.
- No Binance mainnet order path or credential handling changes.

## Safety Impact

Documentation and repository hygiene only.  Ignore rules must keep `.env`, local portfolio data, credentials, caches, and generated research outputs out of Git.

## Design

Use a conservative `.gitignore` that preserves source-like files and `.gitkeep` placeholders, ignores local/private state, and avoids accidentally tracking large generated data.

## Files Expected To Change

- `.gitignore`
- `.gitattributes`
- `docs/exec-plans/active/0030-git-initialization-and-ignore-rules.md`

## Implementation Milestones

- [x] Inspect current repository state and existing `.gitignore`.
- [x] Update ignore rules and attributes.
- [ ] Initialize Git repository.
- [ ] Inspect status and ignored files.
- [x] Remove generated data/results/checkpoints.
- [x] Remove local sensitive files.
- [x] Anonymize publication and local path references.

## Test Plan

- `git status --short`
- `git check-ignore` on representative secret/cache/artifact/source paths.
- `rg` privacy scan for removed name, email, affiliation, and local absolute path strings, excluding binary/venv paths.
- `find . -path './.venv' -prune -o -path './.git' -prune -o -type f -size +10M -exec ls -lh {} +`
- `scripts/secret_scan.py .`

## Observability Impact

None.

## Migration Impact

Adds local `.git/` metadata.

## Rollback

Remove `.git/` if initialization should be undone, and revert `.gitignore`/`.gitattributes`.

## Acceptance Criteria

- `git status` works from the project root.
- `.env`, `.venv`, caches, build outputs, data payloads, and labs result payloads are ignored.
- Source, docs, tests, config examples, and publication source are not ignored.

## Decision Log

- Keep generated publication PDF/figures/tables trackable because the user explicitly created a publication artifact.
- Keep notebooks trackable as research documentation.

## Progress Checklist

- [x] Current state inspected.
- [x] Ignore rules updated.
- [ ] Git repository initialized.
- [ ] Status and ignore checks complete.
- [x] Generated data/results removed.
- [x] Sensitive local files removed.
- [x] Personal identifiers removed from source-like files and rebuilt PDF.

## Discovered Issues

- The project had `.gitignore` but no `.git` directory.
- Two attempts to run `git init` with required elevated permissions were not approved before the review deadline.
- `git check-ignore` cannot run until `.git/` exists.
- `git check-ignore --no-index` also failed outside a repository in this environment.
- PDF metadata tools (`pdfinfo`, `exiftool`, `mutool`) are not installed; `strings latex-publication/main.pdf | rg ...` found no removed identifier strings.

## Final Evidence

- Added expanded `.gitignore`.
- Added `.gitattributes`.
- Removed generated local payloads from `data/`, `labs/results/`, `labs/checkpoints/`, `labs/data/`, `dist/`, local caches, `.env`, `config/portfolio.local.yaml`, and `screenlog.0`.
- Recreated only `.gitkeep` placeholders for data/labs artifact directories.
- Anonymized `latex-publication/main.tex`, rebuilt `latex-publication/main.pdf`, and made `latex-publication/scripts/generate_publication_assets.py` independent from removed `labs/results` payloads.
- Cleared notebook outputs and replaced embedded absolute local paths with placeholders.
- `du -sh data labs latex-publication .venv`: `data=4.0K`, `labs=68K`, `latex-publication=2.3M`, `.venv=1.2G`.
- No non-venv files larger than 10MB found.
- Personal identifier scan over source-like files found no remaining matches.
- `.venv/bin/python scripts/secret_scan.py .`: `secret_scan=PASS`.
- `.venv/bin/python -m py_compile latex-publication/scripts/generate_publication_assets.py`: pass.
- `cd latex-publication && make pdf`: pass.
- Confirmed `.git/` is still absent because `git init` approval timed out twice.
- Next local command to finish initialization: `git init`.
- After initialization, verify with:
  - `git status --short`
  - `git check-ignore -v .env .venv/ data/replays/demo_events.jsonl.gz labs/results/coverage.json`
