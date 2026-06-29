# ExecPlan 0016: All4One Window Sweep

Status: active

## Goal

Find the best research-only All4One dip-detection buy lookback from 30 minutes through 24 hours, with sell/timeout windows up to 48 hours and conservative stop-loss variants.

## Scope

- Add a reproducible sweep runner around the existing All4One research pipeline.
- Keep Binance Spot research/paper-trading boundaries intact.
- Save fold-level and aggregate CSV/JSON artifacts under `labs/results/`.
- Update `docs/experiences/strategy-research-results.md` with the result.

## Acceptance Criteria

- The sweep can run without introducing any mainnet order path.
- Output includes aggregate return, hold comparison, fills, wins/losses, win rate, stop-loss count, and fold stability per candidate.
- The final report clearly marks the result as research-only and validation/walk-forward evidence, not a live signal.

