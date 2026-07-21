# AI-Agent Research Workflow And Evidence-Integrity Revision

Status: revision audit and arXiv source package complete; research-only `NO_TRADE`

Last updated: 2026-07-20

## Compact Summary

The July 20 publication revision used five project-local AI-agent skills under human supervision to
trace claims, audit chronology, preserve experience memory, revise the manuscript, and prepare for
arXiv packaging.  A sixth cataloged skill, `shadow-supervisor-review`, was not used to generate,
evaluate, or write the economic results.  The revision found material evidence-integrity problems in
the earlier draft, corrected them, extended one already-frozen policy without retuning, and retained
the operational decision `NO_TRADE`.  The current manuscript is a 23-page simulation-only study with
5 artifact-backed empirical figures and 8 tables.  Its final fifteen-file source ZIP was integrity-tested and compiled successfully
from a clean extraction.

## Key Results And Corrections

- The former May--June One4All "unseen holdout" is now a **repartitioned archival diagnostic**.
  Its period had influenced architecture selection, its four-hour label horizon was not purged at
  both split boundaries, and the simulator filled at the same close used for the decision.
- The missing One4All result directories and earlier hard-coded/synthetic publication fallbacks
  cannot support confirmatory claims.  Unsupported empirical figures and tables were removed.
- The replacement publication generator has no numeric fallback values and fails when required
  empirical inputs are missing.  The evidence audit reconciles available trades, summaries, the
  frozen model hash, costs, uncertainty intervals, search counts, and artifact provenance.  Its
  result is `PASS_WITH_DISCLOSED_LIMITATIONS`, with `trade_authorized: false` and `NO_TRADE`.
- Five detailed dashboards now show the shared evidence chronology; every one of the 19 prospective
  July cycles; all 28 local-extrema model evaluations and exact cost break-even points; all 15 paired
  daily CV profiles, seven folds, equity path, and seven realized cycles; and the 45-month rotation
  path, drawdowns, monthly concentration, and leave-one-month-out sensitivity.  The appendix retains
  every local-model row rather than only the selected examples.
- Before the July freeze, at least 946 candidates were enumerated across eight July 9 mandatory-action
  campaign summaries, plus earlier campaigns.  January--March was used for within-family selection,
  while April--June was consumed by final cross-family selection.  The July evidence is therefore
  prospective only conditional on that extensive adaptive history.
- The exact frozen model, SHA-256
  `484d501bd477d8960ce79f722c3e46c39f3ce72330f941117b5c2a06b00f2eae`, was evaluated once on the
  disjoint July 8--19 extension.  At 31 bps it lost -354.28 bps over 12 cycles (3 wins, 9 losses).
  Combined July 1--19 performance was -671.85 compounded bps over 19 cycles (3 wins, 16 losses),
  with mean net -36.40 bps per cycle.  No July result was used for retuning.

## Skills And Actual Use

| Skill | Role in this revision |
|---|---|
| `research-evidence-synthesis` | Located and reconciled reports, summaries, trades, and model evidence; retained negative findings. |
| `chronological-validation-audit` | Exposed period reuse, the missing horizon purge, same-close execution, adaptive search, and overstrong holdout language. |
| `experience-memory-curator` | Preserved the frozen extension, exact artifacts, limitations, and `NO_TRADE` decision in durable project memory. |
| `manuscript-evidence-update` | Rewrote claims from auditable evidence and removed unsupported empirical assets. |
| `arxiv-source-package` | Defined and verified the minimal-source and extracted-build checks for the arXiv ZIP; it cannot submit for the author. |
| `shadow-supervisor-review` | Cataloged but not used in the experiments or revision; reserved for sanitized, advisory, shadow-only runtime summaries. |

## Evidence

- [Current manuscript source](../../latex-publication/main.tex)
- [Current compiled paper](../../latex-publication/main.pdf)
- [Verified arXiv source ZIP](../../latex-publication/arxiv-submission-final-2026-07-20.zip)
- [Copy/paste arXiv metadata](../../latex-publication/arxiv-metadata.md)
- [Evidence-audit script](../../latex-publication/scripts/audit_empirical_evidence.py)
- [Evidence-audit summary](../../labs/results/paper-evidence-audit-20260720/summary.json)
- [Fail-closed asset generator](../../latex-publication/scripts/generate_publication_assets.py)
- [Frozen prospective extension](../../labs/results/all4one-1m-july-prospective-extension-20260720/summary.json)
- [Frozen evaluator](../../scripts/evaluate_all4one_1m_july_prospective.py)
- [Project-local skill catalog](../../.agents/skills/CATALOG.md)
- [Empirical-visualization ExecPlan](../exec-plans/completed/0079-publication-empirical-visualization-revision.md)

## Limitations And Boundaries

- AI agents assisted research operations only.  They had no broker authority and did not create
  evidence merely by stating a result; numerical claims required local artifact reconciliation.
- The manuscript/method/reference reviews were separately tasked agent critiques, not independent
  external peer review.  The author retains responsibility for interpretation and publication.
- The AI disclosure is motivated by WAME transparency guidance, but full WAME conformance is not
  claimed because the exact service build and a complete prompt transcript were not retained.
- Runtime LLM supervision remains sanitized, advisory, and shadow-only.  It cannot construct orders,
  loosen deterministic risk controls, or introduce a Binance mainnet order path.
- The repository and public code URL are mutable discovery locations, not immutable archives.

## Decision And Next Action

Keep `NO_TRADE`.  Upload only
`latex-publication/arxiv-submission-final-2026-07-20.zip`; its SHA-256 is
`6a6af4602e01e0cb83acd71a0e5330b0f5558537e2d57eabb98edded6db16fd7`.  Do not upload any older ZIP
from `latex-publication/archive/` or describe the agent critiques as independent validation.
