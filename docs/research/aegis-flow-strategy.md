# AegisFlow Adaptive Barrier Strategy

Status: research framework only; no trained model and no live-order authority

## Summary

AegisFlow is a capital-preserving order-book strategy framework. A shared DeepLOB/TCN encoder is intended to estimate competing probabilities for entry fill, take-profit first, stop first, and timeout. A deterministic policy converts those outputs into a tick-valid passive entry, dynamic take-profit, non-widening adaptive stop, and immutable hard stop. The strategy emits `SignalProposal` only and defaults to `NO_TRADE`.

The name reflects the design: **Aegis** is the hard capital boundary that the model cannot loosen, and **Flow** is the continuously updated order-book state used to refine execution and exits.

## Scope And Non-Goals

- Research and paper replay only.
- No Binance mainnet endpoint, credential, signed request, cancel path, or live order command.
- No promise of deterministic profit or guaranteed 40 bps outcomes.
- No averaging down, martingale, stop widening, or model override of the hard stop.
- Order-book data may be used for model features. Trades may be used only to build execution labels and evaluate queue consumption.

## Architecture

```text
prospective L2 snapshots + sequenced depth updates
                         |
                         v
             causal multi-resolution features
                         |
                         v
       DeepLOB spatial encoder + temporal TCN
                         |
                         v
   competing-risk and excursion prediction heads
       | entry fill | TP first | SL first | timeout |
                         |
                         v
       calibration + uncertainty + abstention
                         |
                         v
   expected-utility and valid-tick priority policy
                         |
                         v
 dynamic TP + tightening stop + immutable hard stop
                         |
                         v
                  SignalProposal
                         |
                         v
          risk/compliance/paper approval gates
```

Implementation: `src/quantbot/strategy/aegis_flow.py`

Example configuration: `config/aegis-flow.research.yaml`

Training and real-time workflow: `docs/research/aegis-flow-training-and-realtime.md`

## Model Contract

Every prediction row must set `_aegis_model_ready=true` and provide:

| Column | Meaning |
|---|---|
| `_aegis_p_entry_fill` | Probability the passive entry fills within its TTL. |
| `_aegis_p_take_profit_first` | Conditional probability TP fills before stop/timeout. |
| `_aegis_p_stop_first` | Conditional probability stop occurs before TP/timeout. |
| `_aegis_p_timeout` | Conditional probability neither barrier completes first. |
| `_aegis_expected_timeout_bps` | Expected executable return at timeout before costs. |
| `_aegis_mfe_q50_bps` | Median maximum favorable excursion. |
| `_aegis_mae_q95_bps` | Conservative adverse-excursion estimate. |
| `_aegis_uncertainty` | Calibrated uncertainty in `[0,1]`. |

The TP-first, stop-first, and timeout probabilities must sum to one within the configured tolerance. Optional `_aegis_take_profit_bps` and `_aegis_stop_loss_bps` outputs request barriers; deterministic bounds clamp unsafe values.

## Utility And Selection

For each of the 10 pairs, AegisFlow computes:

```text
TP net      = TP bps - round-trip costs
SL net      = -SL bps - round-trip costs
timeout net = expected timeout bps - round-trip costs

conditional utility =
    P(TP first) * TP net
  + P(SL first) * SL net
  + P(timeout) * timeout net

entry utility = P(entry fill) * conditional utility
              - uncertainty * hard-stop bps
```

The highest eligible pair is selected only when entry-fill probability, TP probability, uncertainty, spread, book integrity, and expected utility all pass. Otherwise the outcome is `NO_TRADE`.

## Dynamic Barrier Rules

After a confirmed paper fill:

1. Set the immutable hard stop from executed entry price.
2. Convert the model's adverse-excursion estimate into a bounded adaptive stop.
3. Update the adaptive stop with `max(previous_stop, new_stop, hard_stop)` for a long position. It can tighten but never widen.
4. Convert favorable-excursion output into a TP bounded by minimum edge, maximum TP, and estimated costs.
5. Exit priority is hard stop, adaptive stop, model-risk exit, negative continuation utility, then dynamic TP.
6. A risk-reducing sell may pass the expected-edge risk gate, but stale data, unreconciled execution, excessive inventory, and all other safety gates still apply.

## Tick And Queue Priority

Price precision is constrained by `tickSize`; extra decimal digits do not create priority. For passive orders:

```text
buy improvement  = desired buy + configured ticks
buy upper bound  = best ask - one tick

sell improvement = desired sell - configured ticks
sell lower bound = best bid + one tick
```

The price is also bounded by a maximum entry concession and minimum profitable exit. If the spread has no valid passive price, AegisFlow abstains. At the same price, a new order cannot jump existing time priority. Cancel/reprice should occur only when the queue-adjusted expected-utility gain exceeds lost queue progress and cancellation cost.

The current framework calculates valid priority prices but does not submit, cancel, or amend exchange orders.

## State Machine

```text
SCAN
  -> ENTRY_PROPOSED
  -> PAPER_FILL_CONFIRMED
  -> HOLD_WITH_DYNAMIC_BARRIERS
      -> TAKE_PROFIT_EXIT
      -> ADAPTIVE_STOP_EXIT
      -> HARD_STOP_EXIT
      -> MODEL_RISK_EXIT
  -> RECONCILED_CLOSED
  -> SCAN
```

An executed entry price is mandatory before position management. Proposed prices are never silently treated as fills.

## Training Protocol

1. Record prospective L2 diff depth plus initial snapshots for all 10 pairs at 100 ms or 1 second resolution.
2. Reject sequence gaps and rebuild from a new snapshot.
3. Use trade prints only to estimate queue consumption and label fills; do not expose them to an order-book-only model.
4. Generate queue-aware first-passage labels for TP-first, stop-first, timeout, MFE, and MAE across a bounded barrier grid.
5. Split all pairs on identical chronological boundaries with at least entry-TTL-plus-four-hour purge and embargo.
6. Fit scalers on training data only, calibrate on validation only, and freeze thresholds before the untouched test period.
7. Compare DeepLOB/TCN against logistic and gradient-boosted baselines using complete-trade net utility, not direction accuracy.
8. Apply selective abstention and report precision versus coverage. No zero-error or guaranteed-trade claim is permitted.

## Replay Requirements

The acceptance replay must model valid ticks, queue ahead, trade-through, cancellations conservatively, partial fills, maker/taker fees, timeout liquidation at executable bid, cancel latency, and missed fills. Report net expectancy, target/stop/timeout rates, drawdown, adverse excursion, queue-position sensitivity, pair concentration, calibration, and daily block-bootstrap confidence intervals.

The current one-minute proxy result for the predecessor strategy is a falsification baseline, not AegisFlow evidence. AegisFlow remains unvalidated until prospective L2 replay is complete.

## Fail-Closed Conditions

- Missing or invalid timestamp.
- Stale data or depth sequence gap.
- Invalid bid/ask or `tickSize`.
- Model not ready or model-version mismatch.
- Probabilities outside `[0,1]` or outcome probabilities not summing to one.
- Spread or imbalance beyond configured thresholds.
- Missing executed entry price for a held position.
- No valid post-only price after tick and profitability constraints.
- Unknown execution status, unreconciled balance, expired compliance screen, or breached risk controls.
