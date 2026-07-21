# Gurgul-Inspired Paired Daily Extrema Strategy

Status: completed; holdout failed; operational `NO_TRADE`

Last updated: 2026-07-14

## Compact Summary

Separate daily local-minimum and local-maximum classifiers were trained for BTCUSDT and ETHUSDT
over centered 7-, 14-, and 21-day windows, following the trading structure of Gurgul, Lessmann,
and Härdle (2025). Fifteen window/model profiles received the same seven-fold expanding
evaluation. The frozen 14-day histogram-gradient-boosting profile looked profitable in six of
seven validation folds, but its median excess versus buy-and-hold was -1,859.61 bps. On the
untouched July 2025-June 2026 holdout it fell from 100.00 to 55.70 USDT at 31 bps, worse than the
58.80 USDT buy-and-hold benchmark. Six of seven completed cycles lost. The research gate failed
and the only permitted action remains `NO_TRADE`.

## Key Results

| Run | Period | Return | Buy-and-hold | Cycles | Wins/Losses | Decision |
|---|---|---:|---:|---:|---:|---|
| Frozen 14d HGB, CV aggregate | Oct 2023-Jun 2025 | +73.93% compounded folds | Median excess -18.60% | 23 | 17/6 | Freeze for holdout; weak relative evidence |
| Final threshold calibration, 31 bps | Apr-Jun 2025 | +50.60% | Not a holdout | 4 | 4/0 | Threshold 0.80 frozen |
| Frozen strategy, 21 bps | Jul 2025-Jun 2026 | -44.10% | -41.14% | 7 | 1/6 | Fail |
| Frozen strategy, 31 bps | Jul 2025-Jun 2026 | -44.30% | -41.20% | 7 | 1/6 | Fail |
| Frozen strategy, 51 bps | Jul 2025-Jun 2026 | -44.70% | -41.32% | 7 | 1/6 | Fail |

The 31-bps holdout maximum drawdown was 51.69%. BTC contributed four completed cycles with one
win and a mean -1,041.68 bps per cycle; all three ETH cycles lost and averaged -2,019.06 bps.
The strategy underperformed buy-and-hold by 309.92 bps at the primary cost.

## Evidence

- Canonical corrected summary:
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/summary.json`
- Profile and fold comparisons:
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/cv-profile-comparison.csv` and
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/cv-folds.csv`
- Holdout predictions, daily equity, and events:
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/holdout-predictions.csv`,
  `holdout-daily-{21,31,51}bps.csv`, and `holdout-events-{21,31,51}bps.csv`
- Reloadable final estimators:
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/models/`
- Source manifest:
  `labs/results/gurgul-paired-daily-extrema-20260714-portable/source-manifest.json`
- Runner and implementation: `scripts/run_gurgul_paired_extrema.py` and
  `src/quantbot/research/gurgul_extrema.py`
- Config and tests: `config/gurgul-paired-extrema.research.yaml` and
  `tests/unit/test_gurgul_extrema.py`
- Research report: `docs/research/gurgul-paired-daily-extrema-2026-07-14.md`
- Completed ExecPlan:
  `docs/exec-plans/completed/0078-gurgul-paired-daily-extrema-strategy.md`

## Parameters And Assumptions

- Official public Binance Spot daily BTCUSDT and ETHUSDT candles: 1,857 bars per symbol from
  2021-06-01 through the 2026-07-01 terminal open; 124 source archives.
- Inputs: 45 causal OHLCV, activity, and technical fields in 14-day sequences. The paper's
  on-chain, macro, text, GitHub, and Google Trends variables were unavailable and were not
  replaced with invented proxies.
- Models: L2 logistic, histogram gradient boosting as an explicit XGBoost proxy, MLP, LSTM, and
  a gated-LSTM/self-attention TFT proxy. Separate minimum and maximum models were fitted per
  symbol for all three target windows.
- Seven expanding quarterly test folds, each with a trailing 90-day inner calibration period and
  target-horizon purge. The local folds are shorter than the paper's approximately 1.5-year folds.
- Completed day `t` produces a signal for execution at day `t+1` open. The simulation starts in
  cash, allocates independent 50/50 sleeves, cannot sell absent inventory, holds state on a
  minimum/maximum conflict, and liquidates at the terminal open.
- A completed cycle costs 31 bps in the primary result, with 21/51-bps stress. The paper's
  published experiment assumes zero transaction costs.
- Config hash: `72dfee8247e5e8f374078be933b6ecf1e23e4603e3eb085d32032e7659e76f55`.
- Source-manifest hash:
  `61984aa46f0bd0c75d95f237599f9f37e698f29072bd96c947c97bf9ce3a647e`.

## What Worked

- The paired policy obeyed the intended state machine: unopposed minimum forecasts buy Spot,
  unopposed maximum forecasts sell held inventory, conflicts hold, and no short path exists.
- The 14-day HGB profile produced positive absolute returns in six of seven CV folds and met the
  pre-registered absolute-return/support gate with 23 cycles.
- Holdout event ranking was informative in isolation: minimum ROC AUC 0.8742 and maximum ROC AUC
  0.8962. At low event prevalence, average precision was only 0.1341 and 0.1158 respectively.
- An independent reload audit reconstructed all four saved HGB models and reproduced stored
  holdout scores to machine precision. Config/source hashes and all safety flags reconciled.

## What Failed

- Event discrimination did not transfer to profitable buy/sell timing. The frozen policy lost
  44.30% and underperformed an already weak buy-and-hold year.
- Six of seven holdout cycles lost. Lowering cost to 21 bps changed the result by only 19.83 bps,
  so fees were not the primary failure.
- The validation profile beat buy-and-hold in only three of seven folds and had -1,859.61 bps
  median excess. Selection on absolute profit benefited from bullish folds.
- Two of the seven selected-profile inner threshold calibrations failed their minimum-cycle or
  positive-return condition. Those folds were retained under the frozen absolute CV contract,
  but they further weaken the apparent validation result.
- HGB and TFT are local approximations, and OHLCV-only data is not an exact replication of the
  paper's multimodal XGBoost/TFT experiment.

## Decision

Reject the paired extrema strategy for promotion. Keep the artifact as a faithful, cost-aware,
Spot-safe local adaptation, but do not deploy, paper-observe as a candidate, or retune it on the
consumed holdout. Operational action is `NO_TRADE`; `trade_authorized=false`,
`deployment_ready=false`, and `promotion_eligible=false`.

## Verification

- Eight focused unit tests pass; focused Ruff and strict mypy pass.
- Architecture and import-boundary checks, focused Bandit, and the repository secret scan pass.
- The full repository run has 680 passing tests and one unrelated existing UI failure because
  the optional `data/klines/public_2y_top_halal_5m` fixture is absent locally.
- The four final checkpoints reload outside the runner and reproduce stored scores to machine
  precision; config/source hashes and fail-closed safety metadata reconcile.

## Next Action

- Do not reselect a window, family, or threshold using July 2025-June 2026.
- If this research line continues, pre-register a gate requiring positive excess versus
  buy-and-hold and successful inner calibration in most or all folds, then wait for genuinely new
  daily data.
- Prefer policy-value or executable-return targets over centered extrema labels; high AUC alone
  is insufficient evidence of economic timing value.
