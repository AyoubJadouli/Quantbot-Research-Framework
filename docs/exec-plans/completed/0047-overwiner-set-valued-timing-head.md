# ExecPlan 0047: OverWiner Compact Set Targets And Timing Hurdle Head

Status: completed -- timing predictor passed; economic selector rejected; `NO_TRADE`

Date: 2026-07-02

## Objective

Train the retained causal GRU representation to support the actual OverWiner timing output: for
each pair, either `NO_OPPORTUNITY` or probability mass over an unordered set containing one anchor
plus at most five nearby/later buy/sell points that remain above 30 net bps after the included
21 bps round-trip cost.

This is research-only target and calibration work. It cannot authorize paper, testnet, or mainnet
orders and it does not yet solve joint selection of one pair from ten.

## Why This Campaign

The bounded hybrid GRU/LSTM campaign failed the same-seed January proper-score gate. Adding
recurrent capacity is therefore rejected for now. The more meaningful next change is the target:
reward any robust near-optimal timing rather than one exact hindsight timestamp.

The existing dense opportunity surface is a correctness oracle but would require roughly 14 GiB
when materialized for all rows. The training store must preserve the unordered acceptable set and
erase anchor rank in a compact representation.

## Frozen Target Contract

- Base decisions: the authoritative 656,640-row, ten-pair, one-minute OverWiner panel.
- Actions: 140 distinct `(entry_delay, actual_exit_offset)` points from five entry delays and 28
  unique exit offsets per delay, plus an implicit `NO_OPPORTUNITY` action.
- Entry: `open[t + delay + 1]`; exit: `close[t + actual_exit_offset]`.
- Base round-trip cost: 21 bps, already subtracted.
- Retention floor: strictly greater than 30 net bps.
- Maximum regret from the best point: 20 bps.
- Alternatives: at most five; each is near the anchor or no earlier on both coordinates.
- Maximum lookahead and required purge: 68 minutes.
- Complete rows with no retained point are genuine `NO_OPPORTUNITY` labels.
- Incomplete rows are invalid labels, never converted to `NO_OPPORTUNITY`.
- Stored action IDs are sorted canonically; anchor flag, point rank, winner, return, and regret are
  absent from the training store.

## Compact Store

Create a sibling immutable store, not a mutation of the base array store:

```text
data/processed/overwiner-15m-1m-set-v1/
  acceptable_action_indices.npy  uint8 [656640, 10, 6], sentinel 255
  target_valid.npy               bool  [656640, 10]
  open_prices.npy                float32 [656640, 10]
  close_prices.npy               float32 [656640, 10]
  manifest.json
```

The acceptable IDs and validity mask are about 44 MiB. Aligned prices add about 50 MiB and permit
economic scoring of wrong predicted actions without storing a 3.4 GiB all-action return cube.
The manifest freezes schema, vocabulary, symbols, timestamps, source/base hashes, parameters,
histograms, and target-only authority.

A direct unique-action generator may be used for speed only after it is byte/set equivalent to the
existing dense surface plus point extractor across synthetic gaps, randomized chunks, and real
boundary slices. Net returns must be cast to float32 before deterministic ranking.

## Model Contract

Expose the existing per-pair GRU representation without changing legacy forward outputs,
parameter keys, or checkpoint loading. Attach a separate factorized linear hurdle head:

```text
representation                       [B, T, 10, 64]
opportunity_logit                     [B, T, 10]
conditional_action_logits             [B, T, 10, 140]
P(NO_OPPORTUNITY) = 1 - sigmoid(z)
P(action a) = sigmoid(z) * softmax(action_logits)[a]
```

Freeze the GRU and all existing distributional heads. Only the timing head trains. This preserves
the accepted marginal forecast and makes the experiment a target/head test rather than another
encoder search.

The proper factorized set loss is:

```text
empty target:      -log(1 - p_opportunity)
non-empty set S:   -log(p_opportunity) - log(sum(q[a] for a in S))
```

Use no inverse-frequency or focal weighting. Log occurrence and conditional components
separately. Combine `target_valid` with feature availability and fail closed on malformed IDs.

## Bounded Comparison

- Inner encoder: retrain the frozen epoch-eight GRU recipe only on April-November fixed-horizon
  targets; an April-December checkpoint may not select on December.
- Candidate: one linear feature-conditioned hurdle head.
- Baseline: one trainable pair-specific constant hurdle head using the same loss and training rows.
- Head epochs: bounded and early-stopped only on December joint set NLL.
- No alternative encoder, nonlinear head, class weighting, threshold sweep, or hybrid repair in
  this campaign.
- Final January evaluation: reuse the three retained April-December GRU checkpoints and fit one
  timing head per seed through the purged December boundary.
- February-June may be scored once only after model/head/epoch freeze and a passed January gate;
  it is already-consumed development evidence and cannot repair the candidate.

Chronology with a 68-minute purge:

| Stage | Indices |
|---|---:|
| Inner train | `[0, 351292)` |
| December selection | `[351360, 395932)` |
| Final train | `[0, 395932)` |
| January calibration | `[396000, 440572)` |
| Consumed February-June diagnostic | `[440640, 656572)` |

## Metrics And Gates

Primary metrics:

- joint set NLL;
- opportunity Brier, log loss, and ECE;
- conditional set NLL on non-empty targets;
- acceptable-set probability mass;
- top-one and top-three intersection rates;
- macro results by UTC day, symbol, and month.

December expansion gate: versus the train-only constant baseline, joint set NLL must have a paired
UTC-day 95% upper delta below zero, while occurrence Brier and conditional set NLL do not worsen.
If this fails, stop with `NO_TRADE`.

January corroboration uses the same primary gates. Economic diagnostics recompute MAP action net,
cash-aware regret, and +5/+10/+20 bps cost stress from aligned prices. These are per-pair target
diagnostics, not a ten-pair portfolio backtest. Promotion would additionally require a newly
prospective frozen paper period, at least 30 selections, supported q90 regret coverage of 0.90,
positive conservative return after +10 bps stress, and concentration/drawdown controls.

## Expected Files

- `src/quantbot/ml/overwiner_set_target_store.py`
- `scripts/build_overwiner_set_targets.py`
- `src/quantbot/ml/overwiner_timing.py`
- `scripts/train_overwiner_set_model.py`
- `config/overwiner-set-model.research.yaml`
- focused unit tests
- target/campaign artifacts and durable experience memory

## Milestones

- [x] Implement compact direct targets and immutable store/manifest.
- [x] Prove direct targets equivalent to the dense oracle.
- [x] Build the full 15-month set store and record hashes/statistics.
- [x] Expose the legacy-compatible GRU pair representation.
- [x] Implement hurdle head, proper set loss, baseline, and metrics.
- [x] Pass one-chunk and one-epoch real-data smokes.
- [x] Run the bounded December comparison.
- [x] Expand to January only if the declared gate passes.
- [x] Freeze the decision and update tests, reports, and experience memory.

## Decision Log

- 2026-07-02: Use the 30-bps floor rather than barely positive points because unmodelled spread,
  slippage, and fills can erase tiny candle-only surplus.
- 2026-07-02: Store canonical action IDs and omit anchor identity so the model cannot learn an
  exact-anchor classification target.
- 2026-07-02: Freeze the retained GRU for the first timing experiment. Any encoder unfreezing or
  loss reweighting is a separate future campaign.
- 2026-07-02: Treat all existing historical periods as development evidence; no present result can
  grant trading authority.
- 2026-07-02: Built the immutable 94 MiB full store with 6,565,720 valid pair rows,
  2,115,685 non-empty sets, zero missing archive days, and exactly 680 invalid tail pair rows.
- 2026-07-02: A real-store smoke found sentinel padding could overwrite valid action 140 in a
  naive scatter. The corrected membership accumulation and boundary regression now fail closed.
- 2026-07-02: December and January proper-score gates passed. January joint set NLL improved by
  5.81% and opportunity Brier by 15.43% relative to the constant baseline, with a paired NLL delta
  interval of `[-0.09791,-0.06143]`.
- 2026-07-02: Economic authority is rejected. January MAP pair/action rows averaged -18.03 bps,
  only 41.40% were positive, and q90 cash-aware regret was 170.07 bps. February-June remained
  unopened; final action is `NO_TRADE`.
