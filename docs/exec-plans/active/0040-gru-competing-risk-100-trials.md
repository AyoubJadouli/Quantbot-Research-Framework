# ExecPlan 0040: GRU Competing-Risk 100-Trial Validation

Status: completed; no GRU passed calibration plus validation

Date: 2026-07-02

## Goal

Run 100 deterministic GRU sequence experiments for a maximum 60-minute spot trade. Predict
policy-conditioned executable outcomes rather than an oracle maximum, select configurations using
chronological validation only, and report the selected policy on a locked comparative period after
20 bps round-trip cost.

## Model And Policy

- Input remains the causal `[6 timeframes, 5 lags, 14 features]` tensor.
- Every candidate uses a GRU encoder; no flattened/tabular estimator is allowed.
- Outputs are competing outcomes (`TARGET`, `STOP`, `TIMEOUT`) for a bounded matrix of net target,
  net stop, and time-limit policies up to 60 minutes.
- At inference, the policy is selected from predicted outcome probabilities and timeout return.
- Entry requires a validation-frozen confidence threshold and positive conservative expected net.
- Candle collisions resolve stop-first and all results include a 20 bps round-trip cost.

## Validity

- Search train: March-December 2025.
- Model-selection validation: January-March 2026 with a one-hour purge boundary.
- Comparative test: April-June 2026, opened once after trial and policy selection.
- April-June has been exposed by previous strategy families, so it is a historical comparative test,
  not a pristine prospective holdout.
- All checkpoints remain research-only and `deployment_ready=false`; failure remains `NO_TRADE`.

## Checklist

- [x] Implement causal policy-outcome labels and invariants.
- [x] Implement GRU competing-risk outputs and loss.
- [x] Implement deterministic trial generation and validation-only policy selection.
- [x] Add focused unit tests.
- [x] Run exactly 100 GRU trials.
- [x] Freeze the winner and run the comparative backtest once.
- [x] Save detailed artifacts and update experience memory.
- [x] Run focused, architecture, and security checks.

## Acceptance Criteria

- Exactly 100 completed GRU trials are present in the summary artifact.
- No test-period value participates in model or policy selection.
- The report includes returns after costs, trade counts, average trade, win rate, maximum drawdown,
  and monthly/symbol concentration.
- Any non-positive or insufficiently supported result is explicitly rejected and defaults to
  `NO_TRADE`.

## Result

All 100 deterministic GRU trials completed. Thirty-six traded in March, 22 had at least eight
trades, seven sparse/active trials were positive, one trial passed January-February calibration,
and zero passed both calibration and March validation. The best supported diagnostic was trial 11:
- January-February: -685.12 bps over 22 trades;
- March: +92.92 bps over 22 trades;
- April-June active diagnostic: +13.82 bps over 11 trades;
- frozen behavior: 0 bps over 0 trades.

The test diagnostic's 234.90 gross bps was almost fully consumed by 220 bps of declared fees and
turns negative with 2 bps of additional round-trip friction. Promotion decision:
`REJECT_NO_TRADE`.

## Evidence

- `labs/results/gru-competing-risk-100/summary.json`
- `labs/results/gru-competing-risk-100/trials.csv`
- `labs/checkpoints/gru-competing-risk-100/winner.pt`
- `docs/experiences/gru-competing-risk-100-2026-07-02.md`
- Verification: 15 focused/adjacent tests passed; Ruff, compilation, architecture check, secret
  scan, and diff check passed. The full suite reported 93 passed and one unrelated UI failure because
  `data/klines/public_2y_top_halal_5m` was absent. Optional import-linter, Bandit, and pip-audit were
  not installed.
