# Experience Documents

Purpose: durable, LLM-readable project memory. These files preserve what was tried, what happened, why it matters, and what decision follows.

Before strategy, ML, backtesting, data, compliance, or research work, read this index and any relevant experience document. After the work, update the relevant experience document before finalizing.

## Rules

- One Markdown file per coherent experience thread.
- Keep the top summary short enough for an LLM to absorb quickly.
- Link raw artifacts instead of pasting large JSON, CSV, logs, or plots.
- Record negative results and rejected ideas.
- Include exact dates, parameters, returns, win/loss counts, and comparison to hold when available.
- Mark validation-tuned results as validation-tuned.
- Keep every result paper/research-only unless project policy changes through explicit safety review.

## Template

Use `docs/experiences/TEMPLATE.md` for new experience documents.

## Current Experience Index

| Experience | Status | Summary |
|---|---|---|
| `docs/experiences/strategy-research-results.md` | Current champion tracked | Compact experience memory for all strategy families and the current best approach. |
| `docs/research/all-strategies-and-results-through-2026-06-28.md` | Current complete strategy ledger | Single-file ledger covering every strategy family, result, rejection, and current decision through 2026-06-28. |
| `docs/research/all-experiments-and-results-2026-06-27.md` | Consolidated experiment report | Single-file report covering all major strategy experiments, results, rejections, artifacts, and current decisions through 2026-06-27. |
| `docs/research/all4one-market-breadth-blacklist-winning-strategy-2026-06-27.md` | Current validation-tuned winner | Named strategy document for the `market-breadth-blacklist` All4One champion and its causal calibration plan. |
| `docs/research/regime-momentum-rotation-baseline-2026-06-27.md` | Positive slow baseline | Monthly spot-only regime momentum baseline found during post-failure research; positive after fees but not promoted. |
| `docs/research/regime-rotation-generalization-2026-06-27.md` | Alternate-data validation | Generalized monthly rotation on 5y high-volume data and 27m/15m cross-interval data; positive but not universally better than the simpler selector. |
| `docs/exec-plans/active/0019-regime-rotation-meta-selector.md` | Guarded selector evidence | Causal meta-selector for simple/generalized/top-k/no-trade rotation; guard disables complex families before 12 months of calibration. |
| `docs/exec-plans/active/0020-regime-rotation-exit-overlay.md` | Exit overlay evidence | Fixed and causal stop/target overlays for guarded monthly rotation entries; fixed stops help diagnostically, causal stop switching is mixed. |
| `docs/research/all4one-dl-cascade-megamesh-summary-2026-06-25.md` | Current DL cascade summary | Consolidated report for the All4One DL cascade, dynamic stop, Megamesh tests, current best validation pocket, and required next validation. |
| `docs/research/all4one-actual-experiments-results-2026-06-26.md` | Current All4One / One4All experiment ledger | Standalone table and conclusions for the 5y volume retrain, One4All single-model naming, recent-regime runs, weekly 2w retraining, multi-output heads, and augmented tree-head test. |
| `docs/experiences/live-agent-13m-one4all-rotation-2026-06-28.md` | Paper live-test wiring | 12m train / 1m validation One4All LSTM snapshot plus guarded monthly rotation mode wired into the current paper live tester. |
| `docs/experiences/one4all-false-minmax-lstm-2026-06-28.md` | Staged false-head research | 12m train / 3m validation One4All LSTM with per-pair 4h min/max heads and staged false-min/false-max heads; positive validation-tuned pocket, below hold, not promoted. |
| `docs/experiences/one4all-first-touch-best-peak-lstm-2026-06-28.md` | First-touch best-peak research | Single shared 10-pair LSTM with exact +30 bps first-touch viability and best future-peak pair labels; win-dominant profiles found, but all tested exits remained negative. |
| `docs/experiences/one4all-after-min-first-touch-lstm-2026-06-28.md` | After-min first-touch research | Single shared 10-pair LSTM excluding exact-low entries; after-min labels increased win dominance and fills, but timeout tails and stopouts kept all tested exits negative. |
| `docs/experiences/one4all-after-min-outcome-heads-lstm-2026-06-28.md` | After-min outcome-head research | Single shared 10-pair LSTM with expected-net and tail-loss heads; positive sparse validation pocket found, but 2+/day high-coverage profiles remain negative. |
| `docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md` | 30d holdout calibration failure | 12m train / 3m calibration / latest-30d holdout test for after-min and sell30-outcome One4All LSTMs; balanced sampler fixed positive-only training, but no frozen profile met positive 2+/day holdout requirements. |
| `docs/experiences/lstm-predictable-targets-literature-2026-06-29.md` | LSTM target literature guidance | Academic check of what LSTMs can predict better than exact min/max; recommends barrier events, expected net, risk quantiles, volatility/range, uncertainty, and utility ranking. |
| `docs/experiences/near-peak-exit-design-2026-06-29.md` | Near-peak exit design | Research design for separating entry utility from exit continuation so the model learns when to keep holding versus sell near the local peak. |
| `docs/experiences/research-live-ui-dashboard-2026-06-28.md` | Local research UI | Dashboard for candle/model charts, selectable guarded-rotation backtests, and paper live-test process monitoring. |
