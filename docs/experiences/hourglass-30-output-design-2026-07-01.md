# Hourglass 30 Output Design

Status: research design; implementation pending

Last updated: 2026-07-01

## Compact Summary

All prior ChronosEdge, One4All, flattened, GRU/LSTM, and Transformer evidence was synthesized into
a fixed one-hour target design. The recommended predictable object is a policy-conditioned
competing-risk distribution over multi-level net-profit barriers, stop events, and timeout return,
not exact future maxima or independently selected TP/SL/horizon classes.

## Durable Lessons Used

- Exact peak targets had large error and weak pair/policy selection.
- Target-touch labels could show high win rates while timeout tails made expectancy negative.
- Expected-net and tail heads exposed sparse positive pockets but broad profiles remained negative.
- A calibrated 30-day holdout showed severe regime collapse despite strong calibration metrics.
- Flattening 423 inputs did not rescue the oracle-policy target.
- GRU/LSTM/Transformer changes did not produce a positive validation policy.
- GRU residual-attention made March positive but failed the frozen next-three-month comparison.

## Proposed Contract

- Fixed horizon: 60 minutes.
- Minimum profit: 30 bps net after fees and modeled slippage.
- Net ladder: 30/45/60/80/120 bps.
- Gross downside ladder: 20/35/50/80 bps plus costs in realized net loss.
- Twenty target/stop candidate policies per decision.
- First-event labels at one-minute resolution: TP, SL, or timeout plus event time.
- Outputs: event hazards, barrier/time cumulative incidence, net and timeout quantiles, expected
  net, expected shortfall, uncertainty, and monotonic ordinal MFE/MAE reach probabilities.
- In-trade continuation model protects executable 30-net profit and advances only when the next
  level has positive conservative incremental utility.

## Evidence

- Design: `docs/research/hourglass-30-output-design.md`
- Predictable-target synthesis: `docs/experiences/lstm-predictable-targets-literature-2026-06-29.md`
- Outcome-head evidence: `docs/experiences/one4all-after-min-outcome-heads-lstm-2026-06-28.md`
- Holdout failure: `docs/experiences/one4all-30d-holdout-calibration-2026-06-29.md`
- Sequence comparison: `docs/experiences/multitimeframe-sequence-comparison-2026-07-01.md`
- GRU refinement: `docs/experiences/gru-architecture-refinement-2026-07-01.md`

## Decision

Stop architecture refinement against the old labels. Implement Hourglass 30 targets first, begin
with a policy-conditioned boosting baseline, and require calibrated distributional improvement
before testing another deep encoder.

## Next Action

- Build the one-minute first-event policy-label generator for the 20 target/stop policies.
- Add monotonic barrier ladder and net quantile outputs.
- Validate the target/model with purged rolling folds before opening a prospective paper period.
