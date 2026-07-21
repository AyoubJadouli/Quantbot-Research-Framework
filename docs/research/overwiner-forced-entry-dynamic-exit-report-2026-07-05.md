# OverWiner Forced Entry / Dynamic Exit Report

Date: 2026-07-05  
Status: `BEST_FORCED_CANDIDATE_UNPROFITABLE`  
Operational action: `NO_TRADE`

## Result

The requested two-model system was implemented and scored, but it did not find a profitable
forced-active policy. On the nominal January-June 2026 consumed score it completed 16,490 trades, averaged
91.13 trades/day, remained invested for 100% of valid research minutes, and had zero valid idle
minutes. Its mean gross result was already negative at -0.4040 bps/trade. After the frozen 21-bps
round-trip cost, mean net was -21.4040 bps/trade and 100 USDT fell to
`3.8528736914689326e-14` USDT.

This is not a near miss caused only by the chosen fee. The estimated break-even round-trip cost
was -0.4040 bps because the selected trades lost before fees. An unchanged zero-fee replay had a
-0.8251 total log return and reduced 100 USDT to 43.82 USDT. Every historical acceptance gate
failed. The result cannot be repaired on the consumed score window and creates no paper, testnet,
or live-order authority.

![Locked forced-policy equity](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/forced-policy-equity.png)

The chart uses a log scale because all active policies lose almost all starting capital. It is a
historical diagnostic, not a forecast.

## Architecture

```mermaid
flowchart LR
    A[Official public 1m Spot archives] --> B[Exact ten-pair UTC alignment]
    C[Immutable 44 causal indicators per pair] --> D[Training-only robust scaling]
    B --> E[O/H/L/C vs true previous close + log volume]
    E --> D

    D --> F{Research state}
    F -->|Flat and valid| G[Entry snapshot encoder]
    G --> H[40 joint scores: 10 pairs x 4 timeouts]
    H --> I[Buy selected pair at next open]

    F -->|Position open and valid| J[Exit snapshot encoder]
    I --> J
    J --> K[Entry context + current all-pair context]
    K --> L[Elapsed / remaining / net / MFE / MAE]
    L --> M[P sell next open + feasible remaining time + future-net estimate]
    M --> N[Sell next open on threshold, remaining zero, or timeout]
    N --> H

    F -->|Missing, stale, gapped, mismatched| O[NO_TRADE]
    O --> P[No broker-native request]
    N -. offline replay only .-> P
```

The entry model has no cash class in a valid offline state. It sees all ten pairs' 49 current
features and selects one `(pair, timeout)` action from 5, 15, 30, or 60 minutes. The exit model
sees current and entry market context plus the selected position's observed path. It predicts
whether to sell at the next open, a feasible remaining-time distribution, and best future net.
Impossible time bins are masked.

```mermaid
sequenceDiagram
    participant C as Completed candle t
    participant E as Entry model
    participant X as Exit model
    participant R as Offline replay
    C->>E: all-pair causal features through t
    E->>R: pair + maximum timeout
    R->>R: buy at open[t+1]
    loop each completed held candle
        C->>X: current context + entry/path state
        X->>R: sell probability + remaining time
    end
    R->>R: sell at next open
    R->>E: immediately choose next valid position
```

## Data and validation protocol

- Panel: 656,640 synchronized minutes, ten pairs, 2025-04-01 through 2026-07-01 UTC.
- Inputs: 44 immutable indicators plus five explicit OHLCV channels per pair.
- The 2025-03-31 23:59 candle supplies the true previous close for the first input row.
- Both buy and sell execute at the next open; a completed candle is never its own fill.
- Fee: 21 bps once per completed round trip; unchanged trades are stressed at 31 and 41 bps.
- Exit training uses a label-independent cycle over all 40 entry actions and every feasible elapsed
  minute. It does not admit trajectories based on future winning actions.
- Search folds use a 61-minute purge: July, September, and November 2025 validations.
- December 2025 selects only the sell threshold from 0.35, 0.50, and 0.65.
- The selection manifest, source/data hashes, checkpoints, and threshold were sealed before the
  nominal January-June replay. An exclusive marker was written before that replay.

### Boundary audit caveat

The post-run audit found a one-price overlap: December calibration terminal liquidation executed
at the `2026-01-01T00:00Z` open, and the nominal score used that same open as its first entry. No
future score return was used, but this violates the intended strictly disjoint boundary and means
the result must not be described as a pristine locked holdout.

As a materiality check performed only after rejection, December was replayed with terminal open
`2025-12-31T23:59Z`. All three threshold trade counts, net means, total log returns, and their
ordering were unchanged to the recorded precision; threshold 0.50 still won at -5.7807 total log
return. This does not restore holdout status. The January-June result is a boundary-overlapped,
consumed historical diagnostic. The chart and artifact filenames retain their originally frozen
“locked” labels, but this report supersedes that terminology.

## Bounded model search

| Candidate | Mean fold log return | Worst fold | Mean trades/fold | Mean net bps/trade |
|---|---:|---:|---:|---:|
| `medium_balanced` | -51.7796 | -71.9852 | 24,638 | -20.9978 |
| `compact_balanced` | -54.6040 | -71.9652 | 26,028 | -20.9975 |
| `compact_frequency` | -56.1101 | -71.4148 | 26,706 | -21.0123 |
| `compact_fast` | -67.1849 | -74.0893 | 32,000 | -20.9521 |

`medium_balanced` won the predeclared sequential-return ordering. It uses pair hidden size 32,
pair embedding 8, context size 48, exit hidden size 64, dropout 0.10, learning rate 0.0007, and a
0.10-bps/minute ranking penalty. The final fit used 120,000 entry rows and 660,000 open-position
states.

December chose threshold 0.50:

| Sell threshold | Trades | Trades/day | Net bps/trade | Total log return |
|---:|---:|---:|---:|---:|
| 0.50 | 2,690 | 86.77 | -21.3862 | -5.7807 |
| 0.35 | 2,808 | 90.58 | -21.1468 | -5.9667 |
| 0.65 | 2,793 | 90.10 | -21.5402 | -6.0455 |

## Boundary-overlapped January-June diagnostic

| Metric | Result |
|---|---:|
| Completed trades | 16,490 |
| Trades/day | 91.126 |
| Exposure / valid idle | 100% / 0 minutes |
| Mean holding / median holding | 15.80 / 1 minute |
| Gross mean / median | -0.4040 / 0.0000 bps |
| Net mean / median at 21 bps | -21.4040 / -21.0000 bps |
| Win rate | 13.5901% |
| Profit factor | 0.1974 |
| Final equity from 100 USDT | `3.8528736914689326e-14` USDT |
| Closed and conservative intratrade drawdown | approximately -100% |
| Largest pair capital-time share | 51.0657% AVAXUSDT |
| Positive months | 0 / 6 |

Every entry selected the 60-minute maximum timeout. The exit model nevertheless sold earlier:
13,453 trades exited because predicted remaining time reached zero, 2,912 on sell probability,
124 at timeout, and one at terminal liquidation. Median holding was one minute. This combination
created very high fee turnover without positive gross selection.

| Month | Log return | Compounded return |
|---|---:|---:|
| 2026-01 | -5.6869 | -99.6610% |
| 2026-02 | -6.2869 | -99.8140% |
| 2026-03 | -5.7736 | -99.6892% |
| 2026-04 | -5.6688 | -99.6548% |
| 2026-05 | -5.9437 | -99.7378% |
| 2026-06 | -6.1326 | -99.7829% |

Fee stress worsened mean net from -21.4040 bps at 21 bps to -31.4040 at 31 bps and -41.4040 at
41 bps. The trade path and gross fills were held unchanged.

## Model accuracy diagnostics

The entry model was evaluated over 260,580 score decisions. Exact `(pair, timeout)` oracle-action
accuracy was 8.27%, pair accuracy 19.57%, timeout accuracy 44.00%, mean economic regret 63.74 bps,
and selected-score MAE 140.04 bps. These numbers show that the forced argmax was not a reliable
return ranker.

The exit model was evaluated on 120,000 actually reached position states sampled from 8,000
trades. Sell Brier score was 0.1798, acceptable-set NLL 2.7843, mean distance to an acceptable
remaining time 14.13 minutes, and best-future-net MAE 35.99 bps. The exit head learned some
structure but not enough timing precision to create a fee-positive policy.

## Baselines at 21 bps

| Scenario | Trades/day | Gross bps/trade | Net bps/trade | Final 100 USDT |
|---|---:|---:|---:|---:|
| Training-only constant ETH/60m | 24.0 | -1.2561 | -22.2561 | 0.005708 |
| Round-robin 60m | 24.0 | -1.6111 | -22.6111 | 0.004939 |
| Learned entry, fixed timeout | 24.0 | -2.2544 | -23.2544 | 0.003498 |
| 15m reversal, 30m hold | 48.0 | +0.2431 | -20.7569 | `1.312847e-06` |
| Two-model dynamic exit | 91.13 | -0.4040 | -21.4040 | `3.852874e-14` |
| Round-robin 5m | 288.0 | -0.0474 | -21.0474 | `1.853830e-46` |

The least-loss net baseline traded ETH every 60 minutes, but it concentrated 100% in one pair and
still lost 99.9943%. The 15-minute reversal baseline was the only listed profile with positive
gross mean, but +0.2431 bps was less than 1.2% of the 21-bps fee and therefore not actionable.

## Decision

The constraint “no trade is not an option” was satisfied only inside valid offline replay: the
system always held one position and immediately re-entered. The result demonstrates why that
constraint is economically incompatible with capital preservation here. When the available
causal gross edge is near zero and a round trip costs 21 bps, increasing completed trades increases
losses. A different neural architecture cannot algebraically remove that cost floor.

Do not tune this family on January-June, lower thresholds, or add more forced trades. A new
experiment would require new prospective information with plausible executable edge above costs,
most likely timestamped order-book/queue data. It must also restore a cash/no-trade action for
capital preservation. Until then the operational result remains `NO_TRADE`.

## Artifacts and verification

- [Locked summary](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/summary.json)
- [Inner-fold trials](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/inner-fold-trials.csv)
- [December threshold calibration](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/december-threshold-calibration.csv)
- [Locked trades](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/locked-test-trades.csv)
- [Scenario summary](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/scenario-summary.csv)
- [Monthly returns](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/monthly-returns.csv)
- [Entry checkpoint](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/entry-model.pt)
- [Exit checkpoint](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/exit-model.pt)
- [Selection seal](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/selection-seal.json)
- [Irreversible score-open marker](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/locked-score-opened.json)
- [Artifact hashes](../../labs/results/overwiner-forced-entry-exit/full-20260705-v1/artifact-manifest.json)

All 12 entries in the final artifact manifest were re-hashed after scoring with zero mismatches.
Focused tests passed 18/18; Ruff, strict mypy, the project architecture check, and secret scan
passed. Optional `import-linter`, Bandit, and `pip-audit` were not installed and therefore did not
run. The repository-wide virtual-environment suite passed 533 tests and failed one unrelated UI
E2E because `data/klines/public_2y_top_halal_5m` was absent. `make test` itself did not start tests
in the shell's default Python because that environment lacked the configured `pytest-cov` plugin.

Limitations: all history is consumed project evidence; candle replay omits spread, slippage,
latency, impact, and missed fills beyond the fixed fee; the mechanical pair universe still needs
scholar review; and no result authorizes an exchange order path.
