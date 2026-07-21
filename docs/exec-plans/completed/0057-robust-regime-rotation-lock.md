# ExecPlan 0057: Robust Regime-Rotation Concentration Lock

Status: completed

Date: 2026-07-05

## Objective

Rebuild the project's best historical causal family, guarded monthly regime-momentum rotation, on
one canonical daily next-open portfolio engine and test exactly one economically motivated
challenger: the same guarded monthly decisions with at most two selected symbols, at most 50% of
capital per symbol, and any unused allocation left in cash. The work is research/backtest only and
must not add a broker, authenticated exchange, testnet-order, or mainnet-order path.

All data through June 2026 are consumed research evidence. This run can correct mechanics, restore
reproducibility, and produce a locked prospective candidate; it cannot promote a strategy from the
historical result.

## Frozen Data And Chronology

- Universe: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`,
  `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT` in stable order.
- Compliance status: mechanically selected research universe, `needs_scholar_review`; operational
  action is always `NO_TRADE`.
- Source: official public Binance Spot `1d` ZIP archives only, cached under
  `data/raw/robust-regime-rotation-1d` with source URL, SHA-256, size, coverage, and OHLC checks.
- Load the half-open range `[2021-06-01T00:00Z, 2026-07-02T00:00Z)`. July 1 supplies only the
  terminal/rebalance open; later values on that candle are outside the scored period.
- Require a complete shared UTC daily grid and valid OHLC envelopes for the frozen ten-pair panel.
  Point-in-time eligibility additionally requires 365 completed prior daily bars and complete
  120-day formation coverage; no full-sample row-count filter may decide eligibility.
- Candidate history starts only after 120 completed days. Twelve completed monthly candidate rows
  calibrate each guarded decision. The scored consumed replication is
  `[2022-10-01T00:00Z, 2026-07-01T00:00Z)`, 45 complete monthly windows.
- Because point-in-time listing age is raised to 365 days while the frozen archive begins in June
  2021, the first October 2022 decision has twelve calendar calibration rows but only four rows in
  which the ten-pair universe is eligible to trade. Preserve and report this conservative warm-up;
  do not silently move the score start after seeing results.
- Signals use completed closes strictly before the execution open. Allocation changes execute at
  the next UTC daily open. The July 1 open liquidates the terminal portfolio.
- Daily open-to-open marks, drift-aware weights, actual one-way turnover, and terminal liquidation
  use the existing audited portfolio engine. Replay identical target weights at 21, 31, and 51 bps
  round-trip cost assumptions.

## Frozen Baseline And Challenger

The corrected guard-12 baseline keeps the prior bounded policy family:

- formation horizons: `30,45,60,90,120` completed days;
- top-k: `1,2,3`;
- market mean-return thresholds: `-500,0,500,1000` bps;
- minimum selected mean momentum: `0,500,1000,2000` bps;
- families: simple, generalized, top-k risk, and explicit cash;
- complex-family minimum history: 12 monthly rows;
- selection cost: the historical 20-bps assumption, used only inside trailing calibration;
- score penalties: drawdown weight `0.2`, loss `150` bps, missing calibration trade `250` bps,
  family complexity `0/300/100` bps for simple/generalized/top-k risk, and the existing soft
  45%-share concentration penalty of `1500` bps per unit excess;
- stable parameter and universe order break all ties.

The sole primary challenger is `guard12_cap2`:

- If the baseline chooses cash, the challenger chooses cash.
- Otherwise reuse the baseline's chosen formation horizon and entry gates.
- Rank symbols from the same completed formation data.
- Hold at most the first two individually eligible positive-momentum symbols, 50% each.
- A symbol must individually exceed the baseline's chosen minimum-momentum threshold. Missing
  allocation remains cash; it is never transferred to the first symbol.
- No stop, target, leverage, short, margin, derivatives, yield, or intra-month parameter change.

Controls are `NO_TRADE`, equal-weight buy-and-hold, and fixed 60-day top-one guarded momentum. No
additional grid, model, stop overlay, or post-result threshold repair is allowed in this plan.

## Metrics And Decision Rule

Report, for every arm and cost:

- final equity, compounded net/gross return, fees, turnover, daily maximum drawdown, volatility,
  Sharpe as descriptive only, average/maximum exposure, positive months, and worst month;
- monthly decisions, wins/losses, pair capital-month share, invested-exposure concentration, and
  largest winning-month contribution;
- first-half and second-half compounded return;
- leave-one-traded-month-out minimum terminal wealth;
- paired monthly log-return difference between challenger and baseline, with a deterministic
  four-month moving-block bootstrap and one-sided 90% lower bound.

The consumed historical run may label the challenger `historical_improvement_diagnostic` only if,
at 31 bps, it has positive final wealth, beats the baseline, has no worse drawdown, respects the
50% capital-month cap, is positive in both halves and at 51 bps, and remains above starting wealth
after removing any one traded month. Failure of any gate keeps the baseline and challenger at
`NO_TRADE` and is recorded as a negative experience.

Prospective promotion is explicitly outside this run. Before a prospective epoch, freeze the
source/config/data manifest and evaluate once after the later of 24 completed months and 12 traded
months, capped at 36 months. A positive historical diagnostic does not authorize paper or live
orders.

## Expected Outputs

- `src/quantbot/research/robust_regime_rotation.py`
- `scripts/run_robust_regime_rotation.py`
- `config/robust-regime-rotation.research.yaml`
- focused unit and runner tests
- `labs/results/robust-regime-rotation/consumed-5y-20260705-v3/**`
- report with equity/cost/concentration plots
- concise `docs/experiences/` memory linked from its index

## Acceptance Checklist

- [x] Future mutation cannot alter an earlier feature, candidate, or decision.
- [x] Point-in-time eligibility and 120-day coverage use no future row counts.
- [x] Every signal timestamp precedes its next-open execution and every calibration row is closed.
- [x] Partial months and missing/stale panels fail closed.
- [x] Long-only weights are finite, nonnegative, deterministic, and sum to at most one.
- [x] `guard12_cap2` never assigns more than 50% capital to one symbol.
- [x] Exact 21/31/51 turnover fees and terminal liquidation reconcile.
- [x] Source/config/artifact hashes and complete provenance are written.
- [x] Focused tests, Ruff, strict mypy, architecture check, and relevant security checks pass.
- [x] Report and experience memory state the consumed-data limitation and final `NO_TRADE` action.

## Decision Log

- 2026-07-05: Improve concentration only. Prior top-k searches and stop grids already consumed the
  historical data; adding another architecture or exit grid would confound attribution.
- 2026-07-05: Reuse the audited daily drift/turnover engine rather than extending the six
  script-coupled legacy runners with their additive full-roundtrip approximation.
- 2026-07-05: Use the original 20-bps calibration assumption for baseline fidelity, but evaluate
  identical weights at the project's current 21/31/51-bps cost scenarios.
- 2026-07-05: Treat the entire historical campaign as consumed replication and engineering
  evidence. Only a later locked prospective period can support paper promotion.
- 2026-07-05: Preserve `consumed-5y-20260705-v1` as a superseded audit run. Its economics and
  weights are valid, but its descriptive `traded_months` counted target/exposure-active months and
  therefore excluded turnover-only exit months. V2 changes only activity diagnostics to use
  exposure or turnover; it does not alter signals, target weights, fees, equity, or acceptance.
- 2026-07-05: Preserve v2 as the first corrected activity run. V3 adds only the predeclared
  descriptive annualized compounded return, Calmar ratio, and monthly 20% CVaR fields omitted from
  v2. Signals, weights, fees, equity, bootstrap, and acceptance status remain byte-equivalent.

## Outcome

The canonical v3 campaign completed with `historical_challenger_rejected`. At the primary 31-bps
cost the guard-12 baseline ended at 413.013877 USDT (+313.013877%) and the cap2 challenger at
350.217962 USDT (+250.217962%). Cap2 improved daily maximum drawdown from 48.381410% to 38.692671%,
monthly CVaR20 from -13.458311% to -9.535574%, and Calmar from 0.950114 to 1.025706, but failed the
predeclared return gate. The paired cap2-minus-baseline log-return sum was -0.164925 with a
one-sided 90% four-month moving-block lower bound of -0.738153.

The baseline remains the historical profit leader, but its entire terminal lead over cap2 depends
on the concentrated November 2024 DOGE winner. This is consumed diagnostic evidence, not a
promotion result. Both arms remain research-only and the operational action is `NO_TRADE`.

Canonical evidence is under `labs/results/robust-regime-rotation/consumed-5y-20260705-v3/`.
Manifest SHA-256 is
`fab6db904ca99e54bfb0ccd3633b229f5c2726c32113e734905f1196e2e601b9`.

## Verification Evidence

- Focused strategy/runner/shared-engine tests: 23 passed.
- Ruff and strict mypy for the new stack: passed.
- Architecture check: passed. Optional `import-linter` was not installed.
- Bandit passed after excluding B105 and B108 as reviewed false positives: a historical status
  label is not a password, and the fixed `/tmp` location is a non-sensitive Matplotlib cache.
- `pip-audit`: no known third-party vulnerabilities; the local project package is not on PyPI and
  was skipped as expected.
- Archive-only validation: 910 hashes, ten pairs, 1,857 contiguous rows per pair, complete grid,
  valid OHLC, and terminal open all passed.
- Three independent read-only audits reconciled current source/config hashes, every archive and
  artifact hash, causality, weights, fees, equity, monthly products, bootstrap, and decision gates.
  A full frozen-source rerun reproduced all material artifacts exactly.
- Full `.venv` suite: 511 passed and one unrelated pre-existing UI test failed because
  `data/klines/public_2y_top_halal_5m` is absent. The strategy stack and relevant tests passed.
- Plain `make test` used the shell's non-project Python and stopped before collection because that
  interpreter lacks `pytest-cov`; the `.venv` run above is the authoritative complete-suite check.
