# Four-Hour Extrema Three-Point LSTM

Date: 2026-07-04

Status: completed consumed-data paper experiment; no April policy passed; operational `NO_TRADE`

## Executive Conclusion

The requested causal four-hour range strategy was implemented and tested on ten Binance Spot pairs
with one-minute candles. The model learned three acceptable next-open entry points after a trailing
four-hour low and three acceptable next-open exit points after a future-label peak. Labels and
portfolio replay both charge an exact 10.5 bps at entry and 10.5 bps at exit.

The result is negative. All 27 frozen April policies lost money at the 31-bps selection cost. The
deterministic best active row lost **2.5671%** in April, exceeded the 5% drawdown limit, and placed
64.00% of its trades in one pair. The gate therefore selected no policy.

May and June correctly stayed in cash: **100.00 USDT, zero trades, 0% return**. For diagnosis only,
the rejected April thresholds were replayed unchanged with freshly retrained monthly models. They
lost **0.2061% at 21 bps** and **0.6050% at 31 bps**, with only four trades, two wins, 2.81%
maximum drawdown, and 75% concentration in ADA. This does not meet the earlier one-trade-per-30-
minutes request: it averaged 0.066 trades/day, or one trade every 15.25 days.

The high set-classification scores did not translate to executable profit. On the four selected May-
June actions, the predicted q10 averaged +34.40 bps, yet 50% of realized 21-bps returns fell below
their predicted q10; this selected sample is too small for a stable calibration estimate. The value
head predicts the best hindsight 3x3 exit opportunity, while the causal runtime must use a generic
exit head plus stops, giveback, and timeout. That target-policy mismatch is the main modeling lesson.

No result authorizes live or paper deployment. May-June were already exposed by earlier project
work, candle data omit executable microstructure, and every asset still requires qualified scholar
review.

## Frozen Interpretation

- At minute close `t`, use the 240 completed one-minute candles ending at `t`.
- `H4 = max(high)`, `L4 = min(low)`, and `M4 = median(close)` over those candles.
- Require `10,000 * (H4 - L4) / M4 > 80 bps`.
- A low anchor is the latest equal occurrence of the trailing low.
- Candidate buys execute at opens `m+1`, `m+2`, and `m+3`; a new equal/lower low cancels remaining
  alternatives from the prior anchor.
- For labels only, choose the latest maximum high in `m+3..m+237`. Candidate sells execute at the
  next three opens, no later than `m+240`.
- The complete 3x3 target matrix uses
  `10,000 * (exit / entry * (1 - 0.00105)^2 - 1)`. A point is acceptable only when it belongs to a
  strictly positive joint cell.
- Future peaks and target matrices are physically separate from model inputs.
- Runtime uses one fully funded long Spot slot, next-open execution, no leverage, no shorting, no
  derivatives, an -80 gross-bps completed-close stop, a 40-bps profitable giveback, and a hard
  event age of 240 minutes.

## Data And Chronology

The runner loaded 360 pinned official public Binance archive files. Each pair has 260,940 continuous
one-minute rows from 2025-12-31 19:00 UTC through 2026-06-30 23:59 UTC. There are zero missing
minutes, extras, duplicates, missing archive days, or OHLC envelope violations.

| Fold | Model training | Scored month | Purpose | Eligible groups / unique model rows |
|---|---|---|---|---:|
| Calibration | Jan-Mar 2026 | Apr 2026 | Select one threshold tuple or cash | 35,620 / 32,887 |
| Test May | Feb-Apr 2026 | May 2026 | Frozen-policy campaign replay | 35,070 / 32,704 |
| Test June | Mar-May 2026 | Jun 2026 | Frozen-policy campaign replay | 32,082 / 32,577 |

Each fold fits its scaler only on uncapped training minutes. Event anchors require `m+240` strictly
before the next split, enforced by a conservative 241-row purge. New anchors stop four hours before
month end, so every execution and timeout remains inside its scored month.

April, May, and June are consumed evidence because earlier experiments used these dates. May and
June are forward relative to this campaign's fitting and April threshold selection, but they are not
pristine promotion holdouts.

## Architecture

```mermaid
flowchart LR
    A[Official public Binance 1m archives] --> B[Hash, coverage, OHLC validation]
    B --> C[Aligned 10-pair panel]
    C --> D[44 causal market features per pair]
    C --> E[4 causal 4h extrema features]
    D --> F[60 x 10 x 48 sequence]
    E --> F
    F --> G[Shared pair projection 48 to 8]
    G --> H[Flatten 10 x 8 and project to 64]
    H --> I[One-layer LSTM, hidden 32]
    I --> J[Shared head, width 64]
    J --> K[10 entry logits]
    J --> L[10 generic post-high exit logits]
    J --> M[10 monotone q10 q50 q90 forecasts]
    N[Future-only 3 x 3 target matrices] -. labels only .-> K
    N -. labels only .-> L
    N -. labels only .-> M
    K --> O[April frozen policy grid]
    L --> O
    M --> O
    O --> P[One-slot next-open paper replay]
    P --> Q[21 / 31 / 51 bps identical-trade scenarios]
    Q --> R[Operational decision: NO_TRADE]
```

The shared model projects each pair's 48 inputs to width 8, combines all ten markets, projects to
width 64, and feeds a one-layer LSTM with hidden size 32. Training uses AdamW for three epochs, batch
size 256, gradient clipping at 1.0, and loss weights 0.35 entry BCE / 0.25 exit BCE / 0.40 quantile
pinball. Quantile targets are clipped at +/-500 bps during loss calculation. Complete event groups
are selected by seeded SHA-256 before dense reduction; no group is split by the 60,000-unique-row
cap. V1 incorrectly counted repeated per-event incidences and used only about 21,000 unique rows per
fold. A final independent audit found that mismatch; v2 corrects it and uses every eligible group
because each fold remains below 60,000 unique synchronized rows. No economic/model hyperparameter
changed, and v1 is preserved only as superseded audit history.

Overlapping exit events are reduced with logical OR because the exit head has no held-event
identity. The calibration, May, and June folds respectively produced 87,869 / 86,787 / 77,997
duplicate exit writes and 3,585 / 3,372 / 3,220 conflicting exit cells. This limitation is
preserved in the artifacts.

### Rolling campaign

```mermaid
flowchart LR
    A[Jan-Mar train] --> B[April score]
    B --> C{27 fixed threshold tuples}
    C -->|0 eligible| D[Freeze NO_TRADE]
    C -->|best row only| E[Rejected diagnostic]
    F[Feb-Apr retrain] --> G[May predictions]
    H[Mar-May retrain] --> I[June predictions]
    D --> G
    D --> I
    E -. diagnostic only .-> G
    E -. diagnostic only .-> I
```

## April Selection

Eligibility required at least ten trades, positive 31-bps compounded return, drawdown no worse than
500 bps, and no pair above 50% of trades. None of the 27 tuples passed.

| April row | Thresholds `(entry, exit, q10 bps)` | Trades | 31-bps return | Max drawdown | Max pair share | Decision |
|---|---:|---:|---:|---:|---:|---|
| Deterministic best active | `(0.80, 0.80, 30)` | 25 | -2.5671% | 6.5230% | 64.00% | Rejected |
| Operational | cash | 0 | 0.0000% | 0.0000% | 0.00% | `NO_TRADE` |

All 27 rows had negative return. The best row failed return, drawdown, and concentration gates; its
trade count alone passed.

## May-June Paper Results

The operational row is cash because April selected no policy. The active row below is retained only
to diagnose the frozen model and must not be interpreted as an approved strategy.

| Profile | Cost | Final USDT | Return | Trades | Wins | Win rate | Max drawdown | Max pair share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Operational cash | 21 bps | 100.00 | 0.0000% | 0 | 0 | N/A | 0.0000% | 0.00% |
| Operational cash | 31 bps | 100.00 | 0.0000% | 0 | 0 | N/A | 0.0000% | 0.00% |
| Rejected LSTM diagnostic | 21 bps | 99.79 | -0.2061% | 4 | 2 | 50.00% | 2.6135% | 75.00% |
| Rejected LSTM diagnostic | 31 bps | 99.39 | -0.6050% | 4 | 2 | 50.00% | 2.8083% | 75.00% |
| Rejected LSTM diagnostic | 51 bps | 98.60 | -1.3986% | 4 | 2 | 50.00% | 3.1971% | 75.00% |
| Causal post-low baseline | 21 bps | 34.04 | -65.9626% | 423 | 197 | 46.57% | 68.1693% | 30.26% |
| Causal post-low baseline | 31 bps | 22.28 | -77.7151% | 423 | 186 | 43.97% | 78.4403% | 30.26% |
| Causal post-low baseline | 51 bps | 9.55 | -90.4535% | 423 | 119 | 28.13% | 90.5294% | 30.26% |

At 31 bps, the rejected diagnostic gained 0.6155% in May on three trades and lost 1.2130% in June on
one trade. Its combined exits were two completed-close stops, one timeout, and one profitable
giveback; no exit came from the model head. ADA accounted for three of four trades and XRP for one.

The simple causal baseline made 423 trades and still averaged only 6.93/day, or one every 3.46
hours. It was negative at every tested cost. Neither it nor the LSTM comes close to 48 profitable
trades/day.

![May-June causal paper equity](../../labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/equity-curves.png)

![Identical-trade cost stress](../../labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/cost-stress.png)

## “Perfect Possibility” Comparison

The red curve below is deliberately invalid for deployment. It sees every future 3x3 target cell
and uses weighted interval scheduling to choose the maximum compounded 21-bps path with one capital
slot. It is an `ExtremaTargets` action-space ceiling, not a causal model and not a universal upper
bound on the frozen stop/giveback/timeout policy.

| Future-aware ceiling | Candidate cells | Selected trades | Final USDT at 21 bps | Return | Meaning |
|---|---:|---:|---:|---:|---|
| May | 33,952 | 250 | 892.44 | +792.44% | Future leakage |
| June | 51,789 | 293 | 4,876.47 | +4,776.47% | Future leakage |
| Chained May-June | — | 543 | 43,519.36 | +43,419.36% | Impossible-information ceiling |

The gap is not proof that a better LSTM can recover this return. The ceiling knows the exact future
peak, the best entry/exit cell, and every competing interval. It excludes causal uncertainty and
the full runtime action rules. Its purpose is to show that profitable labeled cells exist while the
causal selection problem remains unsolved.

![Future-aware 3x3 action-space ceiling versus causal paths](../../labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/perfect-possibility-action-space.png)

## Predictive Diagnostics

| Fold | Entry Brier | Exit Brier | Mean pinball | q10 coverage | Entry hit@1 | Exit hit@1 |
|---|---:|---:|---:|---:|---:|---:|
| April calibration | 0.2208 | 0.0754 | 19.79 bps | 17.57% | 94.32% | 98.25% |
| May | 0.1912 | 0.0772 | 16.79 bps | 9.62% | 93.95% | 98.10% |
| June | 0.1704 | 0.0683 | 26.35 bps | 17.81% | 93.97% | 97.22% |

Hit rates are conditional: on rows with at least one labeled acceptable pair, they rank only labeled
pairs. They are not win probabilities and do not include cash, execution tails, or post-selection
calibration. This explains why apparently strong hit@1 values coexist with negative returns.

The full panel produced 68,624 causal low events, 68,513 complete target events, and 16,159 complete
events with no positive 3x3 cell after 21-bps fees (23.59%). The best diagnostic's May-June mean
realized result was -4.58 bps/trade at the base cost even though its mean predicted q10 was +34.40
bps. Four trades cannot establish a success rate; the sparse negative result is more decision-
relevant than aggregate classification accuracy.

## What Was Learned

- Fees matter: the April diagnostic gained 5.2906% gross, but 25 round trips reduced it to -0.0973%
  at 21 bps and -2.5671% at the 31-bps selection cost. May gained 1.5563% gross and June lost
  0.9061% gross; their four combined round trips finished -0.2061% at 21 bps.
- Aggregate label metrics are insufficient. Selection changes the distribution, and the selected
  q10 tail was badly miscalibrated.
- A best-future-3x3 value label is not the same random variable as the return generated by a causal
  exit policy. The next model should predict policy-conditioned net outcomes or use cross-fitted
  optimal stopping, not another exact-peak imitation head.
- The generic exit head conflates overlapping anchors. A held-event state, time since entry, entry
  price, current net PnL, and remaining event horizon belong in any future exit model.
- Forcing more trades cannot fix negative expectancy. The causal baseline increased cadence but
  destroyed capital, matching prior cadence experiments.
- More epochs, a wider LSTM, or threshold changes on April-June would only tune consumed evidence.
  They are not justified by this result.

## Safety And Limitations

- Research/paper only; there is no authenticated exchange, broker-native request, testnet-order, or
  mainnet-order path.
- Default and final action are `NO_TRADE`.
- Long Spot only, one capital slot, no leverage, margin, shorting, derivatives, or cash yield.
- One-minute OHLCV candles cannot model spread, queue priority, partial fills, slippage, impact,
  latency, or adverse selection. Reported costs are fixed scenarios, not a fill model.
- April-June are consumed, not pristine holdout evidence.
- Mechanical asset screening is not a fatwa. Every asset and trading mechanism requires qualified
  scholar review before any future deployment consideration.

## Evidence And Reproduction

- Summary: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/summary.json`
- Artifact manifest: `labs/results/four-hour-extrema-lstm/rolling-3m-20260704-v2/artifact-hashes.json`
  (SHA-256 `b534140de758d089748b46b345e042f1ab84b55a2822eb66a406866ee9330aec`)
- Policy grid and decision: `april-policy-grid.csv`, `policy-selection.json`
- Trades/equity/scenarios: `trades.csv`, `equity.csv`, `scenario-summary.csv`
- Predictions/checkpoints: `predictions/`, `checkpoints/`
- Future-aware ceiling: `hindsight-action-space-ceiling.json`
- Data validation/provenance: `validation.json`, `data-provenance.json`, `archive-hashes.json`
- Frozen config: `config/four-hour-extrema-lstm.research.yaml`
- Runner: `scripts/run_four_hour_extrema_lstm.py`
- Core: `src/quantbot/research/four_hour_extrema.py`
- Model: `src/quantbot/ml/four_hour_extrema_lstm.py`
- Paper replay: `src/quantbot/research/four_hour_extrema_backtest.py`
- Hindsight ceiling: `src/quantbot/research/four_hour_extrema_oracle.py`

Commands used:

```bash
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --validate-only --workers 10
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --smoke --workers 10 --torch-threads 8
.venv/bin/python scripts/run_four_hour_extrema_lstm.py --workers 10 --torch-threads 8
.venv/bin/python -m pytest -q tests/unit/test_four_hour_extrema.py \
  tests/unit/test_four_hour_extrema_backtest.py \
  tests/unit/test_four_hour_extrema_oracle.py \
  tests/unit/test_four_hour_extrema_campaign.py \
  tests/unit/test_four_hour_extrema_lstm.py \
  tests/unit/test_four_hour_extrema_runner.py
```

Two independent read-only audits matched all 40 artifact hashes, six source hashes, the config hash,
and all 360 archive hashes. They reconstructed event-group selection, the April policy order, all
1,180 recorded profile trades, all 33 scenario rows, and 1,442,880 marked-equity rows. Exact fee
reconciliation error was below `5.7e-14` bps; CSV serialization discrepancies were below `1e-7`
bps. Every path was next-open, non-overlapping, terminal-flat, and within the 240-minute event age.

Focused tests pass 41/41; Ruff and strict mypy pass for the new stack; architecture contracts pass;
focused Bandit reports no issue; and `pip-audit` reports no known dependency vulnerability (the
local project package itself is not on PyPI). The full repository suite passes 498 tests and has one
unrelated UI failure because `data/klines/public_2y_top_halal_5m` is absent. Repository-wide Bandit
also reports pre-existing issues outside this change, including an unsafe-load warning in AegisFlow
and UI subprocess findings; no finding names the new four-hour files.

## Decision

Keep `NO_TRADE`. Do not tune this model, thresholds, range gate, points, or architecture on April-
June 2026. Preserve the negative result and the future-aware ceiling as separate evidence.

Any continuation needs a pre-registered prospective paper interval and a policy-conditioned outcome
target that includes entry price, held-event identity, causal exit state, costs, and downside tails.
Until then, a “perfect” profitable model has not been found.
