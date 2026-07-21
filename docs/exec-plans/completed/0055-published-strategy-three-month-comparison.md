# ExecPlan 0055: Published-Strategy Three-Month Comparison

Status: completed

Date: 2026-07-03

## Objective

Backtest every strategy named in the 2026-07-03 literature-search answer on the same ten
OverWiner Binance Spot pairs and the same latest three complete calendar months. The comparison
is long/cash, fully funded, cost-aware, chronological, and research-only. It does not add an
exchange order path and cannot change operational `NO_TRADE`.

## Frozen Data And Validation

- Symbols, in stable order: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `XRPUSDT`, `BNBUSDT`,
  `DOGEUSDT`, `SHIBUSDT`, `ADAUSDT`, `AVAXUSDT`, `TRXUSDT`.
- Source: official Binance public Spot daily-kline archives, cached locally with source URL,
  SHA-256, row-count, timestamp, and OHLC validation.
- Required slice: `2024-09-01T00:00:00Z` through `2026-07-02T00:00:00Z` exclusive. The
  `2026-07-01` daily row supplies only the terminal open; its later OHLC values are never scored or
  used by a signal.
- Scored validation: `2026-04-01T00:00:00Z` through `2026-07-01T00:00:00Z` exclusive,
  exactly 91 open-to-open return days when the terminal `2026-07-01` open is present for
  liquidation/valuation only.
- All signals use completed daily candles and become holdings no earlier than the next UTC open.
- The period was exposed in earlier project work. Results are descriptive consumed evidence, not
  a pristine holdout and not promotion evidence.
- All ten assets are mechanically pre-screened only and retain `needs_scholar_review` status.

## Frozen Strategies

### CTREND-Inspired Rolling Elastic Net

The paper's exact 28 indicators are computed daily: five oscillators (`rsi`, `stochRSI`,
`stochK`, `stochD`, `cci`); seven price-SMA ratios plus `macd` and its signal difference; seven
quote-volume-SMA ratios plus volume MACD, its signal difference, and Chaikin money flow; and four
Bollinger features. Sunday values are cross-sectionally ranked into `[-0.5, 0.5]`.

This ten-pair test is explicitly an adaptation, not an exact reproduction of the paper's
CS-C-ENet or value weighting. At each weekly decision, fit a pooled elastic net on the latest 52
fully observed weekly cross-sections, with `l1_ratio=0.5`. Select alpha only inside that training
window from the frozen grid `[1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2,
3e-2, 1e-1]` by corrected AIC. Targets are next-Monday-open to following-Monday-open returns.

Two predeclared portfolios use the same forecasts:

1. `ctrend_top2`: equal-weight the two highest forecasts; this is the ten-pair analogue of a top
   quintile and always invests.
2. `ctrend_top1_net_gate`: hold only the highest forecast when it exceeds the 21-bps base
   round-trip cost; otherwise cash. This is the exploratory OverWiner adaptation.

The initial 2026-04-01 holdings use the last forecast available before validation. Subsequent
changes occur at Monday opens. No validation result tunes features, alpha candidates, rank count,
or gate.

### Long-Only Donchian Ensemble

- Independent horizons: `5, 10, 20, 30, 60, 90, 150, 250, 360` completed daily closes.
- A horizon enters when the completed close equals its rolling high and exits when the completed
  close is at or below its nondecreasing Donchian-midpoint trailing stop. The stop initialized at
  entry can act only from the following day.
- Each active horizon is scaled by `min(1, 0.25 / trailing_90d_annualized_volatility)`. Unlike the
  paper, leverage is prohibited; the cap is 100%.
- The asset signal is the equal mean of its nine capped horizon weights. Each of ten assets owns an
  equal 10% capital sleeve, so total gross exposure cannot exceed 100%.
- Signal entry/exit changes trade immediately at the next open. Volatility-only target changes
  trade only when the relative change exceeds 20%, matching the paper's turnover-control intent.

### Monthly Long/Cash Time-Series Momentum

At each completed UTC month-end, form holdings for the next open. Two frozen variants are tested:

1. `tsmom_12m_long_cash`: a pair is eligible when its trailing 365-day close return is positive.
2. `tsmom_blend_1_3_12_long_cash`: a pair is eligible when the equally weighted signs of trailing
   30-, 90-, and 365-day close returns are positive.

Eligible pairs receive inverse trailing-90-day-volatility weights with a strict 25% per-pair cap;
unallocated capital remains cash. No leverage, negative weights, or short implementation exists.

### Benchmarks

- `equal_weight_buy_hold`: equal 10% initial weights, no rebalance, terminal liquidation.
- `btc_buy_hold`: 100% BTC, terminal liquidation.
- `regime_rotation_30d_top1`: at each month-end, calculate trailing 30-day returns. If
  their equal-weight mean is positive, hold the single best-return pair for the next month;
  otherwise cash. This is the frozen simple local regime-momentum benchmark, not a new sweep.
- `no_trade`: 100% cash.

## Portfolio Accounting And Costs

- Holdings earn next-open-to-next-open simple returns.
- A generic stateful portfolio tracks asset-weight drift between rebalances; it must not silently
  rebalance on nondecision days.
- Cost is `10.5` bps per side times absolute portfolio turnover. A complete cash-to-asset-to-cash
  round trip therefore costs exactly `21` bps at unchanged notional.
- Run identical `31`- and `51`-bps round-trip stress replays without changing signals.
- No spread, slippage, market impact, funding yield, staking yield, or interest is credited.
- Liquidate remaining assets at the exclusive-end open and charge the final one-way fee.

## Outputs And Acceptance

Persist source provenance, frozen configuration, daily equity/weights, decisions, leaderboard,
base/stress summaries, and plots. For each strategy report net compounded return, gross return,
fee drag, maximum drawdown, annualized volatility and Sharpe (explicitly unstable over three
months), average/max exposure, turnover, transaction events, positive active-day rate, positive
months, and pair concentration.

Implementation acceptance requires:

- complete ten-pair daily data with no gaps or invalid OHLC;
- feature future-invariance and next-open tests;
- 52 fully labeled weeks for every CTREND fit;
- no position above 100%, no portfolio gross exposure above 100%, and no negative weight;
- exact turnover/fee/liquidation reconciliation;
- deterministic rerun hashes;
- focused tests, Ruff, mypy for new modules, architecture check, and relevant repository tests.

No performance threshold promotes a strategy. The three-month sample has only 14 weekly CTREND
decisions and three economically effective monthly allocations. The honest terminal decision is
either "descriptively positive, requires prospective testing" or rejection; operational status
remains `NO_TRADE`.

## Expected Files

- `src/quantbot/research/published_strategy_comparison.py`
- `scripts/backtest_published_strategies.py`
- `config/published-strategy-comparison.research.yaml`
- focused unit tests
- `labs/results/published-strategy-comparison/three-month-20260703-v1/**`
- a concise research report, plot, and experience-memory document

## Milestones

- [x] Implement and test deterministic data, features, signals, portfolio accounting, and metrics.
- [x] Validate/download only the required official daily archive history.
- [x] Run one frozen base/stress comparison on April-June 2026.
- [x] Independently reconcile results and hashes.
- [x] Record evidence, decision, and close the plan only after acceptance checks pass.

## Decision Log

- 2026-07-03: Use the latest three complete months and all ten canonical OverWiner pairs. Extend
  history only for warm-up rather than shortening CTREND's rolling window after seeing outcomes.
- 2026-07-03: Name the CTREND implementation as inspired/adapted because ten pairs, equal weights,
  Binance quote volume, and pooled elastic net do not reproduce the paper's thousands-coin,
  market-cap-weighted CS-C-ENet design.
- 2026-07-03: Cap Donchian volatility sizing at 100% and convert negative trend states to cash to
  preserve Spot-only, fully funded policy.
- 2026-07-03: An independent pre-final audit found that the initial CTREND sample builder omitted
  the June 29 forecast because it unnecessarily required that forecast's future label. Fix the
  boundary, add a regression test, preserve the invalid run under the explicit
  `v1-preaudit-boundary-bug` name, and regenerate all final evidence before interpretation.
- 2026-07-03: Mark July 1 monthly decisions as `terminal_suppressed=true`. They are prospective
  signals calculated from the completed June 30 candle, but terminal liquidation overrides them
  and they are not trades in the scored comparison.
- 2026-07-03: All 14 CTREND fits selected an intercept-only model. Treat the forced top-two result
  as deterministic BTC/ETH tie fallback, not cross-sectional feature evidence.
- 2026-07-03: A final metadata audit replaced the stale “about thirteen weekly” limitation with
  the exact 14 CTREND decisions and three economically effective monthly allocations, then
  regenerated the final artifact manifest. Performance and decision paths were byte-identical.

## Outcome And Evidence

The terminal decision is rejection with operational `NO_TRADE`. At 21 bps, cash and the gated
CTREND variant returned 0%; the least-negative active strategy was Donchian at -1.8845% net and
-1.6776% gross. Every active strategy was negative before fees. The forced CTREND top-two variant
lost 20.0533% net after all 14 rolling fits selected zero features.

Final artifacts are in `labs/results/published-strategy-comparison/three-month-20260703-v1/`.
Three independent read-only audits reconciled all 27 strategy/cost paths, 520 archive hashes,
source/configuration hashes, turnover, fees, terminal liquidation, and final summaries. A clean
rerun reproduced the material artifacts byte-for-byte; `summary.json` differs across alternate
output roots only by its recorded paths. The final canonical artifact-manifest SHA-256 is
`c22a2d971cfb409ea3a26ae31383237503270f3fa235c416b20ee084a8cbe43a`.

Focused tests pass (11/11), Ruff passes, strict mypy passes, and the architecture check passes.
The broader repository suite passes when the unrelated UI smoke test is excluded; that smoke test
requires absent local files under `data/klines/public_2y_top_halal_5m` and is not exercised by this
daily-archive research path. `make security` passes the repository secret scan; optional Bandit and
pip-audit checks report `NOT_RUN` because those tools are not installed.
