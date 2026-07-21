# OverWiner Frequency And One-Slot Cadence Report

Date: 2026-07-03

Decision: no economically supported cadence; operational `NO_TRADE`

## Outcome

The frozen timing model can be made mechanically more active, but the extra trades do not retain
net benefit. December trade counts alone calibrated one-capital-slot thresholds for 1, 2, 4, and
8 trades per UTC day. The thresholds were then frozen and replayed unchanged on January with the
declared 21 bps round-trip cost.

No cadence passed. The only positive January pocket was the least active rule: 14 trades, only
0.45 trades/day and seven active days. It failed the 30-trade floor, exceeded the 50% symbol-share
cap, and had lost 11.98% compounded in its December calibration replay. Every January rule with at
least one actual trade/day lost money.

| December target/day | Frozen threshold | January trades | January trades/day | Active days | Mean net/trade | January compounded | +10 bps compounded | Gate |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.081474 | 14 | 0.45 | 7 | +37.11 bps | +5.24% | +3.78% | Fail |
| 2 | 0.077333 | 20 | 0.65 | 8 | -7.55 bps | -1.64% | -3.59% | Fail |
| 4 | 0.072894 | 35 | 1.13 | 11 | -27.86 bps | -9.55% | -12.67% | Fail |
| 8 | 0.066447 | 86 | 2.77 | 16 | -23.65 bps | -18.96% | -25.65% | Fail |

The unrestricted 0.5 opportunity hurdle generated 350 January trades, or 11.29/day, but averaged
-23.94 bps per trade and compounded to -57.61%. This confirms that signal frequency is available;
positive post-fee utility is not.

## Frozen Replay Architecture

```mermaid
flowchart LR
    P[Frozen 1m predictions<br/>10 pairs] --> J[Joint score per pair<br/>P opportunity x P top action]
    J --> W[Global pair winner<br/>deterministic tie break]
    W --> H{Winner P opportunity<br/>> 0.5?}
    H -- no --> C[Cash / NO_TRADE]
    H -- yes --> T{Frozen cadence<br/>threshold met?}
    T -- no --> C
    T -- yes --> R[Reserve one capital slot]
    R --> E[Delayed next-open entry<br/>predicted close exit]
    E --> N[Net result<br/>gross - 21 bps]
    N --> G[Base and +5/+10/+20<br/>stress gates]
    G --> C
```

Pair selection occurs before the strict opportunity hurdle. If the winner fails the hurdle or
lacks executable evidence, the replay abstains; it never falls back to another pair. Capital is
reserved from the signal through the predicted exit close, and the next signal can occur no
earlier than that close.

## Why Frequency Failed

All selected trades used action 140: enter after a five-minute delay and exit at offset 68. The
conditional timing head has therefore collapsed onto its most common long action rather than
learning useful action-specific return rank. Its output estimates whether some acceptable timing
exists, but it does not estimate the selected action's expected net return, downside, opportunity
cost, or benefit per occupied minute.

December also lost at every calibrated cadence:

| Target/day | December trades | Mean net/trade | Compounded return | Maximum drawdown |
|---:|---:|---:|---:|---:|
| 1 | 31 | -40.63 bps | -11.98% | 12.63% |
| 2 | 62 | -32.86 bps | -18.71% | 21.21% |
| 4 | 124 | -29.69 bps | -31.17% | 33.04% |
| 8 | 248 | -28.77 bps | -51.59% | 52.18% |

The January positive 14-trade pocket is therefore an unstable reversal, not evidence that the
one-trade/day policy works. Lowering the threshold further mostly admits weaker versions of the
same action and magnifies fee drag.

An independent recomputation audited all 620 stored December/January trade rows. It found zero
joint-score errors, zero pair-winner mismatches, zero return errors, and zero capital-reservation
overlaps. The replay subtracts 21 bps exactly once. Target completeness is future-derived in the
immutable research store, but invalid-execution abstentions were zero, so it did not affect any
frontier result.

## Next Model Required For More Trades

The next justified output is a shared action-coordinate return surface over all ten pairs and 140
actions. For every action it should predict monotone net-return quantiles such as q10/q50/q90,
where the target already subtracts 21 bps. Selection should compare a +10-bps-stressed lower
confidence bound against cash and divide positive utility by reserved slot minutes. A cadence miss
must reject the candidate; it must never force a quota of weak trades.

That model needs expanding out-of-fold monthly training, a preceding-month calibration-only
selection tax, non-overlapping one-slot replay, and a new prospective shadow window of at least 60
full UTC days. April 2025 through June 2026 is consumed development evidence and cannot be reused
as a clean promotion test.

## Evidence

- Full summary: `labs/results/overwiner-cadence/full-20260703-v1/summary.json`
- Frontier: `labs/results/overwiner-cadence/full-20260703-v1/frontier.csv`
- Per-rule trades: `labs/results/overwiner-cadence/full-20260703-v1/trades-*.csv`
- Replay implementation: `src/quantbot/ml/overwiner_cadence.py`
- Reproducible evaluator: `scripts/evaluate_overwiner_cadence.py`
- Frozen configuration: `config/overwiner-cadence.research.yaml`
- ExecPlan: `docs/exec-plans/completed/0048-overwiner-frequency-cadence-frontier.md`

This evaluator has no broker dependency or order path. Every result is consumed historical
research evidence and retains the operational action `NO_TRADE`.
