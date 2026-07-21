# One-Minute 120-Window Extrema Visual Notebook

Status: completed descriptive test; hindsight-only; operational `NO_TRADE`

Last updated: 2026-07-14

## Compact Summary

An executable JupyterLab notebook now divides contiguous one-minute BTCUSDT candles into exact,
non-overlapping 120-bar windows, locates the first lowest low and first highest high in each
window, and measures how far each lies from the start and from the other extremum. The 2026-06-30
local-data test produced 12 complete windows and three visually audited graphs. Median absolute
minimum/maximum separation was 62 minutes. These extrema require the full window and are labels
for descriptive/model research, not causal buy or sell signals.

## Key Results

| Test | Period | Bars | Windows | Mean separation | Median separation | Min before max |
|---|---|---:|---:|---:|---:|---:|
| BTCUSDT exact 120-bar windows | 2026-06-30 UTC | 1,440 | 12 | 58 min | 62 min | 1/12 |

The mean full low-to-high range was 83.18 bps. The automatically selected largest-range window
was window 7 (14:00-15:59 UTC): maximum offset 2 minutes, minimum offset 66 minutes, signed
minimum-to-maximum distance -64 minutes, absolute separation 64 minutes, and range 184.81 bps.

## Evidence

- Notebook: `labs/notebooks/one_minute_120_window_extrema_visual_test.ipynb`
- Reusable detector: `src/quantbot/research/window_extrema.py`
- Unit tests: `tests/unit/test_window_extrema.py`
- Window measurements:
  `labs/results/one-minute-120-window-extrema/btcusdt-120-window-extrema.csv`
- Full-day overview:
  `labs/results/one-minute-120-window-extrema/btcusdt-120-window-overview.png`
- Annotated selected window:
  `labs/results/one-minute-120-window-extrema/btcusdt-selected-120-window.png`
- Offset/separation diagnostics:
  `labs/results/one-minute-120-window-extrema/btcusdt-120-window-distance-diagnostics.png`
- Source archive: `data/raw/flat-multitimeframe/archive-1m/BTCUSDT-1m-2026-06-30.zip`,
  SHA-256 `067469b3b972081f7d910a44aa141686f2e976ede15c7ecd26c68301adcc0951`.

## Parameters And Assumptions

- `WINDOW_BARS=120` means exactly 120 one-minute observations, spanning bar offsets 0-119.
- `WINDOW_STRIDE=120` creates non-overlapping windows. Setting it to 1 provides rolling windows,
  but those samples overlap heavily and are not independent.
- Minimum uses candle `low`; maximum uses candle `high`. Ties use the first occurrence.
- Signed distance is `maximum_offset - minimum_offset`; positive means minimum first, negative
  means maximum first. Absolute separation ignores order.
- The loader uses only local official public Binance ZIP archives, supports ms/us timestamps, and
  rejects incomplete or duplicated one-minute grids.
- Research only: no cost/PnL simulation, broker, authentication, or order path.

## What Worked

- The notebook executed all cells from a clean shared namespace and loaded exactly 1,440
  contiguous one-minute bars.
- All 12 window markers visually align with their local high/low ranges. The selected-window
  graph clearly reports both extremum offsets, direction, absolute separation, and range.
- The overview separates windows with alternating shading; the diagnostic graph shows location
  histograms, extremum order, and separation by window.
- Four focused tests cover exact offsets/order, deterministic tie handling, incomplete-tail
  behavior, fail-closed grid validation, and window selection.

## What Failed Or Is Not Claimed

- The extrema cannot be detected in real time at the marked minute because confirming them uses
  the rest of the 120-minute window.
- One BTC day is a visual smoke test, not evidence for a profitable minimum-buy/maximum-sell
  strategy or a stable population distribution.
- Non-overlapping windows depend on the chosen UTC alignment; rolling windows answer a different,
  highly overlapping question.

## Decision

Retain the notebook as a correct visual/label audit tool. It is suitable for inspecting extrema
geometry and target construction, but it does not authorize or validate a trading strategy.
Operational action remains `NO_TRADE`.

## Next Action

- In JupyterLab, change `SYMBOL`, `START`, `END_EXCLUSIVE`, or `SELECTED_WINDOW_ID` and rerun all
  cells to inspect another local period.
- Before using these labels for ML, define a chronological split and purge at least the complete
  future confirmation horizon.
