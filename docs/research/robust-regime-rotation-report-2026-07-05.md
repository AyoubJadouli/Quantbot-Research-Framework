# Robust Regime-Rotation Concentration Report

Date: 2026-07-05

Status: completed consumed-data research; concentration challenger rejected; operational `NO_TRADE`

## Executive Conclusion

The canonical v3 campaign rebuilt the project's guarded monthly regime-momentum family on one
audited daily next-open portfolio engine and tested one frozen change: cap every target position at
50% by holding at most two individually positive-momentum pairs. The historical result is
unambiguous but not deployable:

- `guard12_baseline` remains the historical profit leader. At the primary 31-bps round-trip cost,
  100 USDT became **413.0139 USDT**, a **+313.0139%** net return.
- `guard12_cap2` finished at **350.2180 USDT**, a **+250.2180%** net return. It reduced maximum
  drawdown from **48.3814%** to **38.6927%**, improved monthly 20% CVaR from **-13.4583%** to
  **-9.5356%**, and improved Calmar from **0.9501** to **1.0257**.
- The challenger therefore failed the predeclared `beats_baseline_at_31bps` gate and is rejected as
  an absolute-return replacement. It passed every other historical gate.
- The baseline's return advantage depends entirely on November 2024. It held 100% DOGE during a
  +160.8% open-to-open DOGE month; cap2 split DOGE and TRX. Removing that same month leaves
  baseline at **158.5939 USDT** and cap2 at **183.4042 USDT**. Cap2 would lead by **15.64%**.

This campaign uses consumed data through June 2026. It can identify the historical profit leader
and expose its concentration risk, but it cannot establish prospective profitability. Neither arm
is approved for paper, testnet, or live trading. The final operational action is **`NO_TRADE`**.

## Frozen Question

The experiment tested exactly one economic question: can a hard two-pair, 50%-per-target cap
improve the corrected guard-12 strategy without sacrificing its historical return?

The comparison did not add stops, take-profit rules, leverage, shorts, derivatives, yield,
intra-month switching, a new model, or a post-result threshold. The challenger reused the
baseline's chosen formation horizon and entry gates each month. This keeps the return difference
attributable to concentration control.

## Data And Chronology

- Source: 910 pinned official public Binance Spot `1d` ZIP archives.
- Universe: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`, `DOGEUSDT`, `SHIBUSDT`,
  `ADAUSDT`, `AVAXUSDT`, and `TRXUSDT` in frozen order.
- Loaded half-open interval: `2021-06-01T00:00Z` through `2026-07-02T00:00Z`; every pair has
  1,857 aligned rows with a complete shared grid and valid OHLC envelopes.
- Scored interval: `2022-10-01T00:00Z` through `2026-07-01T00:00Z`, comprising 45 complete months
  and 1,369 scored daily open-to-open observations. The July 1 open is liquidation only.
- Point-in-time eligibility requires 365 completed daily bars and complete formation history.
  Because the archive starts in June 2021, the first scored decision has twelve calendar
  calibration rows but only four trade-eligible rows. This conservative warm-up is retained.
- Signals use completed closes strictly before the next month open. Positions execute at that open,
  drift with asset returns, and are rebalanced only by the next frozen target decision.

All observations through June 2026 had already been consumed by project research. This is a causal
historical reconstruction and engineering audit, not a pristine holdout or promotion trial.

## Methodology

Each month, the baseline scores a frozen 240-policy grid using only the previous twelve completed
monthly windows:

- formation: 30, 45, 60, 90, or 120 completed days;
- allocation: equal-weight top one, two, or three pairs;
- broad-market threshold: -500, 0, 500, or 1,000 bps;
- minimum selected mean momentum: 0, 500, 1,000, or 2,000 bps;
- families: simple, generalized, top-k risk, plus explicit cash.

Calibration uses the historical 20-bps round-trip assumption. The score penalizes drawdown,
losses, too few calibration trades, family complexity, and excess historical symbol
concentration. A non-positive best score selects cash. Stable parameter order and frozen universe
order resolve ties. Across the 45 scored decisions, the chosen minimum selected-momentum threshold
was 0 bps every time; formation choices were 90 days in 26 months, 45 days in 15, 60 days in three,
and cash in one.

`guard12_cap2` takes the chosen baseline horizon and gates, reranks the same point-in-time momentum,
and assigns 50% to each of at most two individually qualifying positive-momentum pairs. Missing
allocation remains cash. If the baseline chooses cash, cap2 also chooses cash.

Both target streams are replayed unchanged under 21, 31, and 51 bps round-trip costs. The accounting
engine charges half the selected round-trip cost on each one-way turnover, includes terminal
liquidation, uses daily open-to-open returns, and tracks drifted rather than fictitiously rebalanced
weights.

## Architecture

```mermaid
flowchart LR
    A[Official public Binance Spot 1d archives] --> B[SHA-256, coverage, grid, and OHLC validation]
    B --> C[Aligned ten-pair daily panel]
    C --> D[Completed-close monthly features]
    D --> E[Trailing 12-month causal calibration]
    E --> F[240 frozen policies plus cash]
    F --> G[Guard-12 baseline target]
    G --> H[Baseline top-k allocation]
    G --> I[Reuse horizon and gates]
    I --> J[Cap2: at most two pairs at 50% each]
    H --> K[Audited next-open drift-aware portfolio replay]
    J --> K
    K --> L[21 / 31 / 51 bps cost replays]
    L --> M[Return, drawdown, CVaR, concentration, and LOO diagnostics]
    M --> N{All frozen challenger gates pass?}
    N -->|No: does not beat baseline| O[Historical challenger rejected]
    O --> P[Operational action: NO_TRADE]
```

The strategy layer produces deterministic research weights and decisions only. It has no broker,
credential, authenticated exchange, or order-submission path.

## Cost-Stress Results

Net results include actual turnover fees and terminal liquidation. Gross returns are identical
across costs because target weights do not change.

| Cost | Baseline final USDT | Baseline net return | Baseline max DD | Cap2 final USDT | Cap2 net return | Cap2 max DD |
|---:|---:|---:|---:|---:|---:|---:|
| 21 bps | 417.4169 | +317.4169% | -48.3296% | 353.6051 | +253.6051% | -38.5697% |
| 31 bps | 413.0139 | +313.0139% | -48.3814% | 350.2180 | +250.2180% | -38.6927% |
| 51 bps | 404.3378 | +304.3378% | -48.4850% | 343.5348 | +243.5348% | -38.9382% |

At 31 bps, baseline gross return was +326.8064%, one-way turnover was 21.1705, and fees paid were
11.1451 USDT. Cap2 gross return was +260.8183%, turnover was 19.2200, and fees were 8.4172 USDT.
Higher costs reduce both outcomes but do not reverse their order.

## Primary 31-Bps Risk Comparison

| Metric | `guard12_baseline` | `guard12_cap2` | Interpretation |
|---|---:|---:|---|
| Net compounded return | +313.0139% | +250.2180% | Baseline is the absolute-return leader |
| Annualized compounded return | 45.9679% | 39.6873% | Descriptive historical rate only |
| Maximum drawdown | -48.3814% | -38.6927% | Cap2 improves drawdown by 9.6887 points |
| Annualized Sharpe | 0.9538 | 0.9172 | Baseline is slightly higher |
| Calmar ratio | 0.9501 | 1.0257 | Cap2 is more drawdown-efficient |
| Monthly CVaR, worst 20% | -13.4583% | -9.5356% | Cap2 has a smaller historical tail loss |
| Worst month | -39.5949% | -33.4609% | Cap2 limits the worst monthly outcome |
| First-half return | +120.5428% | +93.4830% | Oct 2022 through Jul 2024 |
| Second-half return | +87.2715% | +81.0071% | Aug 2024 through Jun 2026 |
| Target-active months | 15 / 45 | 15 / 45 | Both are abstention-heavy |
| Months with exposure or turnover | 21 / 45 | 21 / 45 | Includes fee-only exit months |
| Winning / losing active-or-turnover months | 8 / 13 | 9 / 12 | Not a prospective success rate |
| Transaction events | 19 | 21 | Cap2 sometimes changes two holdings |
| Average daily exposure | 33.3820% | 33.3820% | Same aggregate exposure, different composition |
| Maximum target pair weight | 100.00% | 50.00% | Challenger satisfies the frozen target cap |
| Maximum drifted daily pair weight | 100.00% | 70.14% | Winners can drift above 50% intra-month |
| Invested-exposure concentration | 0.2458 | 0.1960 | Cap2 distributes risky capital more broadly |
| Minimum leave-one-traded-month-out equity | 158.5939 | 183.4042 | Cap2 is less dependent on one winner |
| Largest winning-month share of total net log gain | 67.4841% | 51.6093% | Both remain outlier-sensitive |

The 50% challenger limit applies at target formation. It is not an intra-month drift cap: relative
performance pushed cap2's largest observed daily pair weight to 70.14%. Enforcing a daily cap would
be a different, higher-turnover strategy and was not tested post hoc.

At the primary cost, the fixed 60-day top-one control returned +106.7537% with a -64.8398% maximum
drawdown. Equal-weight buy-and-hold returned +78.6903% with -60.1234% drawdown, and cash returned
0%. The guard-12 baseline is therefore the highest-profit historical profile in this canonical
campaign, not merely the better of the two primary arms.

## Concentration And Outlier Attribution

The headline baseline advantage is a concentrated-winner effect, not a broad month-by-month cap2
defeat.

| Month | Baseline target | Cap2 target | Baseline net month | Cap2 net month | Main effect |
|---|---|---|---:|---:|---|
| Nov 2024 | 100% DOGE | 50% DOGE / 50% TRX | +160.4222% | +90.9541% | DOGE rose about 160.8%; creates the entire terminal lead |
| Dec 2024 | 100% DOGE | 50% XRP / 50% DOGE | -25.0474% | -9.2772% | Cap2 cushions DOGE's reversal |
| Jan 2025 | 100% XRP | 50% XRP / 50% TRX | +45.2624% | +22.4902% | Concentration helps baseline in a winning XRP month |
| Aug 2025 | 100% ETH | 50% ETH / 50% XRP | +18.5657% | +5.1320% | XRP dilution hurts cap2 |
| Oct 2025 | 100% AVAX | 50% BNB / 50% AVAX | -39.5949% | -15.9792% | Cap2 cushions AVAX's 39.4% decline |

November 2024 contributes 67.48% of the baseline's total net log gain and 51.61% of cap2's. The
paired cap2-minus-baseline log-return sum over all 45 months is **-0.164925**. The deterministic
four-month moving-block bootstrap has a one-sided 90% lower bound of **-0.738153**, so the campaign
does not support claiming that cap2 improves return.

However, November's paired log difference is -0.310271, larger in magnitude than the full-period
difference. Removing November changes the relative result: baseline ends at 158.5939 USDT and cap2
at 183.4042 USDT. This is why the correct conclusion has two parts: baseline wins the frozen
absolute-return test, while cap2 is the less concentrated and less outlier-dependent historical
profile.

Baseline target capital-month share was concentrated most in AVAX (8.148% of all scored
capital-months), ETH (6.667%), SOL (5.926%), and DOGE (5.185%); it assigned no target capital to ADA
or TRX. Cap2's largest shares were SOL (6.667%), AVAX (5.556%), DOGE (4.444%), and XRP (4.444%), and
it used all ten pairs. The corresponding invested target-concentration metric falls from 0.2444 to
0.2000.

## Frozen Acceptance Decision

| Challenger gate | Result |
|---|---|
| Positive at 31 bps | Pass |
| Beats baseline at 31 bps | **Fail** |
| Drawdown no worse than baseline | Pass |
| Maximum target pair weight at most 50% | Pass |
| Positive first half | Pass |
| Positive second half | Pass |
| Positive at 51 bps | Pass |
| Above starting wealth after removing any one traded month | Pass |

The exact campaign status is `historical_challenger_rejected`. Cap2 is rejected as the absolute-
return replacement; the baseline remains the historical profit leader. That label does not promote
the baseline. Both remain research-only with `trade_authorized=false`, `deployment_ready=false`,
and operational action `NO_TRADE`.

## Limits And Next Decision

- The complete period is consumed evidence. Selecting either arm for deployment from this result
  would reuse data already involved in strategy development.
- Daily OHLC cannot model spread variation, slippage, impact, latency, queue position, or missed
  fills. Cost scenarios are sensitivity tests, not executable fill evidence.
- The ten-pair universe is mechanically selected and marked `needs_scholar_review`; this report is
  not a halal ruling.
- Only 15 months have active targets, and the baseline's terminal lead is explained by one highly
  concentrated DOGE month. Historical CAGR, Sharpe, Calmar, and win counts are descriptive.
- V3 carries forward v2's corrected activity diagnostics and adds the predeclared CAGR, Calmar,
  and CVaR fields. Its signals, targets, fees, equity, monthly returns, and acceptance outcome are
  unchanged from the preserved audit runs.

Do not repair cap2 or the baseline on this interval. Preserve the frozen result and `NO_TRADE`.
Any promotion question must use a new, preregistered prospective epoch outside this campaign,
evaluated once after at least 24 completed months and 12 traded months, with a maximum of 36
completed months.

## Canonical Evidence

- [Campaign summary](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/summary.json)
- [Leaderboard](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/leaderboard.csv)
  and [scenario table](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/scenario-summary.csv)
- [Monthly candidate selections](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/candidate-months.csv),
  [decision audit](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/decisions.csv),
  and [monthly returns](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/monthly-returns.csv)
- [Daily equity](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/daily-equity.csv)
  and [daily weights](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/daily-weights.csv)
- [Validation](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/validation.json),
  [provenance](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/provenance.json),
  [artifact hashes](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/artifact-hashes.json),
  and [archive hashes](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/archive-hashes.json)
- [Core strategy](../../src/quantbot/research/robust_regime_rotation.py),
  [portfolio engine](../../src/quantbot/research/published_strategy_comparison.py), and
  [runner](../../scripts/run_robust_regime_rotation.py)
- [Frozen configuration](../../config/robust-regime-rotation.research.yaml) and
  [ExecPlan 0057](../exec-plans/completed/0057-robust-regime-rotation-lock.md)
- [Durable experience note](../experiences/robust-regime-rotation-concentration-2026-07-05.md)

## Plots

![Canonical equity curves](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/equity-curves.png)

![Identical-target cost stress](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/cost-stress.png)

![Target capital concentration](../../labs/results/robust-regime-rotation/consumed-5y-20260705-v3/capital-concentration.png)
