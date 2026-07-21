# OverWiner Strategy And Training Dataset

Status: causal timing predictor retained; fixed-exit and cadence selectors rejected; operational action is `NO_TRADE`

Last updated: 2026-07-03

## Purpose

OverWiner is a research-only ten-pair selection and optimal-stopping design. The intended complete
model uses only information available after a completed one-minute candle to choose either
`NO_TRADE` or one Spot pair, enter at the next minute open, and then choose `EXIT_NOW` or
`HOLD_ONE_MINUTE` for at most 60 minutes. The completed baseline covers causal pair selection with
a globally frozen fixed exit; dynamic stopping remains future work.

The first phase produced a synchronized causal feature store, future-outcome target store, and
clairvoyant upper-bound diagnostic. The second phase trained a causal distributional GRU and
evaluated a frozen fixed-exit policy. Exact future winners and exits remained diagnostic-only and
never entered the model input. The model was statistically well calibrated but did not establish a
selective net trading edge, so the result remains `NO_TRADE`.

## Fixed Contract

- Period: 2025-04-01 00:00 UTC through 2026-07-01 00:00 UTC exclusive, exactly 15
  closed calendar months.
- Source: official public Binance Spot one-minute kline archives.
- Universe: BTCUSDT, ETHUSDT, SOLUSDT, XRPUSDT, BNBUSDT, DOGEUSDT, SHIBUSDT,
  ADAUSDT, AVAXUSDT, and TRXUSDT.
- Decision time: after the current one-minute candle is complete.
- Entry: next minute open.
- Candidate exits: future minute closes 1 through 60.
- Cost: 21 bps total per completed buy/sell round trip.
- Portfolio: one fully allocated paper position at a time; overlapping trades are forbidden.
- Default: `NO_TRADE` on missing data, schema mismatch, stale/gapped data, unready model,
  uncalibrated outputs, or non-positive conservative utility.

The net target is calculated as:

```text
net_bps = 10,000 * (exit_close / next_minute_open - 1) - 21
```

This follows the repository's additive round-trip-cost convention. Spread and slippage are zero in
the target because candles do not reveal them, so even the fee-adjusted labels are optimistic.

## Universe And Compliance

The ten symbols are the project's prior long-lived mechanically pre-screened research universe.
They were chosen to avoid short listing histories and provide a stable ten-pair dimension through
the full experiment. Every asset remains `needs_scholar_review`; this list is not a halal ruling or
approved allowlist. The entire artifact remains `research_only_no_orders`.

## Causal Inputs

Each timestamp stores a `[10, 44]` float32 feature slice. Per-pair features include returns from one
minute through one day, realized volatility, rolling range, base and quote-volume z-scores, taker
buy ratio, trade-count z-score, candle body/wicks, RSI, EMA gap, and Bollinger z-score. The tensor
also contains cross-sectional ranks and market return/breadth/volatility context calculated only
from the same completed timestamp.

The complete store is `[656,640, 10, 44]`. A one-month warmup precedes the scored period. All
6,566,400 pair-minutes are present and every stored feature is finite. The final 60 timestamps are
preserved but masked because a complete label horizon is unavailable.

Targets are physically separate from features. They include:

- terminal net bps at 5, 15, 30, and 60 minutes for every pair;
- all 1-to-60-minute best cross-pair net returns and pair IDs;
- per-pair 60-minute best close/net and best exit minute;
- per-pair 60-minute net MFE and MAE;
- 30-net-bps-target / 50-gross-bps-stop first-touch outcome and event minutes;
- local hindsight winner or `NO_TRADE`;
- the non-overlapping global oracle action path.

## Why The Exact Winner Is Not The Primary Model Output

Previous One4All experiments showed that exact future-maximum and best-pair labels were weakly
predictable and did not produce reliable fee-positive trading. OverWiner therefore retains the
exact winner only for teacher diagnostics. A trainable model should output a coherent executable
net-PnL distribution for every pair:

- ordered `q05/q10/q25/q50/q75/q90/q95` net-bps quantiles;
- derived `P(net >= 0/30/45/60/80/120 bps)`;
- derived `P(net <= -30/-50/-80 bps)`;
- expected net, CVaR05/CVaR10, a calibrated lower confidence bound, and uncertainty/OOD;
- selected pair or `NO_TRADE`;
- for an open position, the same distributional comparison for `EXIT_NOW` versus
  `HOLD_ONE_MINUTE`.

Selection ranks only pairs that pass calibration, downside, uncertainty, and positive-lower-bound
gates. It maximizes conservative expected utility, not the predicted exact peak.

## Fifteen-Month Oracle Diagnostic

The hindsight optimizer solves the maximum compounded sequence of non-overlapping trades from the
available one-to-60-minute close exits. It uses full future knowledge. Its result is an intentionally
unattainable upper bound, not an estimate of future profit.

| Metric | Result |
|---|---:|
| Scored rows | 656,640 |
| Fully labeled rows | 656,580 |
| Local rows with some positive future pair | 596,453 (90.84%) |
| Oracle trades | 57,837 |
| Oracle wins/losses | 57,837 / 0 |
| Average / median net per trade | 31.65 / 20.75 bps |
| Average / median / p90 hold | 6.69 / 5 / 15 minutes |
| Exposure | 58.92% |
| Declared fee drag | 1,214,577 cumulative trade-bps |
| Oracle cash from 100 USDT | 8.42e80 USDT |
| Equal-weight hold | -3,792.60 bps |

The enormous terminal value and 100% win rate prove only that future knowledge is overwhelmingly
powerful when compounded across 57,837 selected intervals. They are exactly why this number must
not be described as strategy performance. A causal model has not earned any part of this return.

Pair-level fixed-exit profitability after 21 bps was 9.49% at five minutes, 18.61% at 15 minutes,
24.76% at 30 minutes, and 30.40% at 60 minutes. Under the fixed 30-net target / 50-gross stop /
60-minute policy across all valid pair rows, 1,791,874 labels were target-first, 1,969,328 were
stop-first, and 2,804,598 timed out. These distributions are model targets, not realized portfolio
trades.

## Historical Context Without Expanded Copies

`OverWinerHistoryDataset` slices either a fixed or expanding causal history lazily from the memory-
mapped feature array. `OverWinerChunkDataset` yields contiguous chronological chunks and a
`reset_state` flag, allowing a recurrent model to carry hidden state across every earlier chunk.
This supplies all past observations without materializing hundreds of thousands of overlapping
expanding tensors.

Previous model predictions may become features only when they are frozen out-of-fold predictions.
Previous target labels may become inputs only after their full 60-minute outcome window has closed.
Using same-fold predictions or still-open labels would leak future information.

## Executed Causal Campaign

The bounded CPU campaign used only `terminal_net_bps` and `label_mask` from the physically separate
target store. A shared ten-pair encoder and causal recurrent state consumed every chronological
feature row. It predicted the winsorized conditional mean, seven monotone net-return quantiles,
`P(net>0)`, and coherent `P(net>=30) = P(net>0) * P(net>=30 | net>0)` at fixed 5, 15, 30, and
60-minute exits.

- April-November 2025 trained each architecture; December proper loss selected architecture and
  epoch, with 60-minute purges.
- The winner was the best of five evaluated candidates before campaign patience stopped the
  declared maximum-eight search: one-layer GRU, hidden 48, pair embedding 8, head 64, dropout 0.10,
  learning rate 0.001, epoch 3, December loss 0.194309.
- April-December refit three seeds. January selected a global fixed exit horizon and per-minute
  pair/`NO_TRADE` gates from 1,536 candidates.
- Zero candidates passed all January requirements. The best positive diagnostic made only three
  trades and failed minimum-trade, Brier, and calibration-error gates. Operational policy therefore
  froze `NO_TRADE` before February-June scoring.
- Operational locked-test result: zero trades and zero loss. The rejected diagnostic 60-minute
  rule made four trades, won two, summed -21.15 net bps, and compounded -21.35 bps. Under +5 bps
  extra friction it summed -41.15 bps.

Across all pair/horizon test predictions, positive-event Brier was 0.1423 with ECE 0.0079;
30-net-event Brier was 0.0574 with ECE 0.0103; quantile mean absolute coverage error was 0.0091.
Calibration alone therefore did not create a fee-positive selector.

The January rule frontier was widened after a one-trial selection-only smoke run showed the initial
frontier was mechanically too restrictive. February-June targets stayed unopened during that
change, but January was adaptively reused and this must not be described as one-shot calibration.
The test is mechanically locked for this campaign, not a pristine project-level holdout, because
the earlier oracle phase already summarized the full period.

This implementation freezes one exit horizon globally and chooses only the pair dynamically. It is
not the full `EXIT_NOW`/`HOLD_ONE_MINUTE` optimal-stopping design. The realtime component validates
and prepares public input/state continuation only; it is not wired to inference or paper execution.

## Future Validation Protocol

The saved protocol uses five expanding walk-forward folds:

- initial training: April through December 2025;
- one calibration month immediately before each test;
- unseen monthly tests from February through June 2026;
- 60-minute purge before calibration and test boundaries;
- scalers fit on training indices only;
- thresholds and probability calibration selected inside each fold only.

Promotion still requires fee-positive causal performance across predeclared folds, stable
calibration, controlled downside, more than one contributing month/symbol, and prospective paper
evidence. The completed baseline did not pass these requirements, so the fail-closed adapter remains
`NO_TRADE`.

## Artifacts And Code

- Summary: `labs/results/overwiner-15m-1m/summary.json`
- Data manifest: `labs/results/overwiner-15m-1m/data-manifest.json`
- Monthly oracle results: `labs/results/overwiner-15m-1m/monthly-results.csv`
- Oracle trades: `labs/results/overwiner-15m-1m/oracle-trades.csv`
- Model-ready arrays: `data/processed/overwiner-15m-1m/`
- Research core: `src/quantbot/research/overwiner.py`
- Lazy/stateful ML store: `src/quantbot/ml/overwiner.py`
- Fail-closed adapter: `src/quantbot/strategy/overwiner.py`
- Reproducible runner: `scripts/run_overwiner_15m.py`
- Configuration: `config/overwiner.research.yaml`
- Causal campaign summary: `labs/results/overwiner-causal-training/full-20260702-v1/summary.json`
- Causal model metadata: `labs/results/overwiner-causal-training/full-20260702-v1/model-metadata.json`
- Campaign runner: `scripts/train_overwiner_models.py`
- Realtime input runner: `scripts/prepare_overwiner_realtime.py`
- Training configuration: `config/overwiner-training.research.yaml`
- Same-window visual report: `docs/research/overwiner-validation-backtest-report-2026-07-02.md`
- Visual-report generator: `scripts/generate_overwiner_validation_report.py`
- Precision comparison: `src/quantbot/ml/overwiner_precision.py` and
  `scripts/compare_overwiner_precision.py`
- Joint scenario baseline: `src/quantbot/ml/overwiner_joint.py` and
  `scripts/evaluate_overwiner_joint.py`
- Opportunity surface and anchor-plus-five targets:
  `src/quantbot/ml/overwiner_opportunity_surface.py`
- Precision/set-valued experience:
  `docs/experiences/overwiner-precision-joint-points-2026-07-02.md`
- Hybrid recurrent screen:
  `docs/experiences/overwiner-hybrid-recurrent-2026-07-02.md`
- Matched hybrid/GRU January comparison:
  `labs/results/overwiner-hybrid/selection-20260702/comparison-validation-vs-matched-gru-seed20260720.json`
- Set-valued timing report:
  `docs/research/overwiner-set-valued-timing-report-2026-07-02.md`
- One-capital-slot cadence frontier:
  `docs/research/overwiner-frequency-cadence-report-2026-07-03.md`
- Cadence result:
  `labs/results/overwiner-cadence/full-20260703-v1/summary.json`

## Decision

The data/output contract and calibrated causal baseline are accepted as research evidence. The
oracle remains target-generation context only. The causal baseline failed the policy gates, and its
rejected holdout diagnostic lost after the included fee, so active paper selection is not
authorized. Any next attempt needs a predeclared nested/prospective validation period and must add
open-position path state before claiming dynamic optimal stopping.

The proposed next output contract is documented in
`docs/research/overwiner-opportunity-basin-output.md`. It replaces additional independent heads
with coupled cash/pair scenarios, capital-release time, selection-adjusted regret, and a conservative
implementation opportunity basin. This is a design only; it does not change the current
`NO_TRADE` decision.

The initial implementation found a more accurate marginal distribution and a more accurate joint
cross-pair copula, but neither is an authorized strategy. The final three-seed converged GRU's
rejected February-June diagnostic made 85.08 summed net bps and 30.08 under +5 bps friction, but
January had only two selections, 82% of test trades were BNB, and +10 bps friction made it negative.
The copula's nominal q90 cash-aware-regret bound covered only 86.97%. The dataset tooling now
supports one anchor plus up to five nearby/later net-positive points per row/pair so the next model
can learn a set of acceptable timings rather than an exact oracle timestamp.

A subsequent bounded hybrid screen did not replace the GRU. Parallel gated GRU/LSTM reduced the
December loss by only 0.00006491, while both sequential stacks were worse. On a same-seed January
refit, the parallel model worsened pinball by 0.01433 bps and worsened both probability Brier
scores with paired-day intervals above zero. It improved MAE and quantile coverage, but failed the
declared primary distributional gate. The hybrid was rejected without three-seed expansion or
February-June repair; operational status remains `NO_TRADE`.

The next frozen-GRU experiment successfully learned the unordered anchor-plus-five timing target.
Relative to a train-only pair-constant hurdle, January joint set NLL improved from 1.35460 to
1.27592, opportunity Brier from 0.18335 to 0.15507, and conditional set NLL from 3.09659 to
3.07748. The paired-day NLL interval was entirely favorable. This is the best timing-target
predictor so far. It is not the best trading policy: independently selected January pair/action
rows averaged -18.03 bps after the included 21 bps cost and had 170.07 bps q90 cash-aware regret.
No cross-pair portfolio authority was added, February-June stayed unopened, and `NO_TRADE` remains.

A final threshold-only cadence test asked whether the same predictor could safely trade more
often. December counts calibrated exactly 1, 2, 4, and 8 one-slot trades/day without looking at
returns; the frozen January rules produced 0.45, 0.65, 1.13, and 2.77 trades/day. The only positive
January row had just 14 trades on seven days, exceeded symbol concentration, and had lost 11.98%
in December. Every rule above one actual January trade/day lost, and the unrestricted hurdle lost
57.61% compounded. Every selected trade used the same five-minute-delay/68-minute-exit action.
Frequency cannot be repaired by lowering this model's threshold; action-specific net-return
utility is required. Operational status remains `NO_TRADE`.

The subsequent action-coordinate utility experiment exhausted that candle-only output refinement.
Its five-quantile surface improved mean pinball from 9.7574 to 8.9724 bps in December and from
10.1849 to 9.3176 bps on the consumed January quantile replay, yet every corrected +10-bps score
remained below cash. The direct expected-net head was worse than its constant baseline. A final
selection-aware head trained with 0.25 absolute plus 0.75 cross-pair-centered MSE passed the
absolute-ratio tolerance but worsened centered MSE from 444.4296 to 448.5624 bps2, supplied zero
preliminary trades, and collapsed every December winner to BTC/action 1. Its expected-policy
January branch was not scored, February-June remained unopened, and `NO_TRADE` remains the only
supported action. See `docs/research/overwiner-action-utility-report-2026-07-03.md`.

A final architecture futility screen then excluded December and January entirely and tested Patch
Mixer, dilated TCN/action graph, and axial set attention on fixed July, September, and November
walk-forward folds. Their pooled complete-surface loss ratios to a fit-only constant were 1.000993,
1.005279, and 1.007410; none met the frozen 0.995 gate or improved both pair- and action-centered
errors. All three chose cash on 100% of +10-bps-stressed validation decisions. No architecture
survived, so the predeclared terminal condition stops further candle-only capacity changes. The
result, plots, and integrity audit are in
`docs/research/overwiner-predecember-architecture-screen-report-2026-07-03.md`.

At the user's request, one small recurrent model was then checked as an explicitly post-hoc
experiment rather than inserted into the frozen screen. The one-layer hidden-32 GRU had 13,696
parameters and achieved the closest neural pooled ratio yet, 1.000334 versus the fit-only
constant. That remained worse than parity and the 0.995 gate; only November improved, both pooled
centered errors worsened, and model and constant chose cash on all 1,898 validation decisions.
December and January remained unopened. The small GRU is therefore rejected and does not change
the terminal `NO_TRADE` decision. See
`docs/research/overwiner-small-gru-exploratory-report-2026-07-03.md`.

A final forced-cadence diagnostic then tested the explicit requirement of one completed trade every
30 minutes. Six frozen causal selectors each produced exactly 48 non-overlapping trades/day over
91 pre-December days. The small GRU was best but still averaged -19.96 bps after the included 21
bps cost; all other selectors averaged between -20.02 and -21.23 bps. Full-slot compounding lost
more than 99.98% for every policy. A hindsight oracle found a positive outcome in 91.71% of slots,
but none of the causal selectors captured more than +1.04 gross bps/trade. The requirement is
mechanically achievable and economically unsupported. December and January remained unopened;
operational status stays `NO_TRADE`. See
`docs/research/overwiner-forced-30minute-cadence-report-2026-07-03.md`.
