# OverWiner After-Minimum Buy And Sell-Policy Report

Date: 2026-07-05  
Status: v1 stopped for support; underpowered v2 completed and was rejected  
Operational action: `NO_TRADE`

## Research question

Can the ten-pair one-minute feature panel predict a buy that occurs after the centered two-hour
local minimum and has at least +0.4% gross next-open upside within one hour, then use a separately
trained sell model to choose a net-profitable maximum hold and optional stop?

This formulation separates three quantities that are easy to conflate:

- the unknowable centered minimum, used only to create an offline target;
- the +40-bps gross reachability event, which is only +19 bps after the 21-bps round-trip cost; and
- the exact net result of the chosen sell action, which decides economic success.

## Architecture

```mermaid
flowchart LR
    A[10 synchronized 1m Spot pairs] --> B[49 causal features per pair at close t]
    B --> C[Shared compact pair encoder]
    C --> D[10 buy logits]
    C --> E[Gross mean and conservative heads]
    C --> F[60-bin exit-time auxiliary head]

    G[Centered low t-60 to t+60] --> H[Training labels only]
    I[Future next opens h=1..60] --> H
    H --> J[Two-epoch bounded hard-negative rounds]
    D --> J

    J --> K[Frozen calibrated buy selector]
    K --> L[Chronological non-overlapping OOF episodes]
    L --> M[Entry-time causal context + frozen buy outputs]
    M --> N[30-action sell utility surface]
    N --> O[6 holds x 5 stops]
    O --> P[Low crossing -> following open; otherwise timeout open]
    P --> Q[Net replay at 21/31/41 bps]

    R[Stale, missing, gapped, mismatched] --> S[Cash / NO_TRADE]
    Q -. research evidence only .-> S
```

## Validation design

```mermaid
flowchart TD
    A[Apr-May fit] --> B[June calibrate]
    B --> C[July OOF buy episodes: sell fit]
    D[Apr-Jul fit] --> E[August calibrate]
    E --> F[September OOF episodes: sell selection]
    G[Apr-Sep fit] --> H[October calibrate]
    H --> I[November joint validation]
    I --> J[Refit frozen design]
    J --> K[December final calibration/evidence]
    K --> L[Jan-Jun consumed diagnostic, opened once]
```

Each boundary purges the last 61 decisions because a target at `t` reads through `open[t+61]`.
The sell training ledger contains all frozen buy selections—wins and false positives—so the second
model sees the distribution it would actually receive.

## Results

The v1 buy campaign completed and selected hard-negative round 3. It stopped before fitting the
sell planner because July supplied 243 frozen OOF episodes, below the predeclared 500-episode fit
floor. September supplied 108 episodes across six symbols and November supplied 248, but the
primary fit requirement failed first.

| Stage | Result |
|---|---:|
| Selected buy round | 3, exactly two epochs per round |
| July OOF episodes / precision | 243 / 58.02% |
| September OOF episodes / precision | 108 / 53.70% |
| November OOF episodes / precision | 248 / 56.45% |
| Terminal status | `INSUFFICIENT_BUY_SELECTED_EPISODES` |
| Operational action | `NO_TRADE` |

The buy-label precision is not trade win rate. It measures the hindsight training event: after the
centered minimum with at least +40 gross bps available at some future next-open. No sell model or
chosen hold/stop existed in v1, so no executable profitability claim can be computed from it.

The full v1 run did not open December or January-June. A versioned v2 may lower the July fit floor
from 500 to 200 while tightening the September validation floor from 30 to 60 episodes, solely to
exercise the requested sell model. Because that adjustment follows observation of v1 counts, v2 is
an explicitly underpowered post-hoc diagnostic and cannot supersede the v1 support failure or
become deployable.

## V2 sell-model comparison

The isolated v2 made exactly those four declared configuration changes: campaign ID, output path,
July minimum 500→200, and September minimum 30→60. It linked six immutable v1 hashes in every
result and permanently replaced any success-like status with
`SUPPORT_ADJUSTED_UNDERPOWERED_POSTHOC_NEVER_PROMOTABLE`.

| Candidate | Parameters | September surface Huber | Selected-action regret | Selected net | Selected |
|---|---:|---:|---:|---:|---|
| MLP 64→32 | 14,014 | 46.89 | 58.71 bps | -18.16 bps | yes |
| MLP 96→48, dropout .10 | 22,542 | 47.03 | 58.84 bps | -18.28 bps | no |
| Multi-output ridge | 5,040 | 74.48 | 53.72 bps | -13.17 bps | no |

The frozen selection rule prioritized complete-surface Huber loss, so it chose the smaller MLP.
Ridge was less bad on realized selected-action net and regret, showing that surface fit and policy
utility were not aligned. With 243 fit episodes for 167 inputs, ridge had only 1.46 rows per input;
the two MLPs had 58x and 93x more parameters than fit episodes. Their comparison is underpowered.

## Exact sequential replay

| Window / policy | Trades | Trades/day | Gross mean | Net mean @21 | Total log | Final equity |
|---|---:|---:|---:|---:|---:|---:|
| November learned | 557 | 18.57 | -0.07 | -21.07 | -1.1860 | 30.55 |
| November constant hold60/no-stop | 248 | 8.27 | -6.20 | -27.20 | -0.6911 | 50.10 |
| December learned | 128 | 8.00 | -0.71 | -21.71 | -0.2796 | 75.61 |
| December constant hold45/no-stop | 79 | 4.94 | -6.09 | -27.09 | -0.2172 | 80.47 |
| Jan-Jun learned | 1,919 | 10.60 | -0.28 | -21.28 | -4.1279 | 1.61 |
| Jan-Jun constant | 1,022 | 5.65 | +1.86 | -19.14 | -2.0099 | 13.40 |

The sell model increased frequency and improved November/December gross return per trade relative
to the no-stop constants, but the extra fee-paying turnover made total equity worse. On consumed
January-June it was also worse per trade. At 31 bps, learned final equities were 17.47 in November,
66.50 in December, and 0.24 over January-June. All November and December return, profit-factor,
drawdown, concentration, and constant-baseline gates failed. Only count, symbol support, and action
diversity passed.

The learned model selected 20 or more distinct actions in evidence replay. Average holds were about
17-19 minutes; 77-88% timed out, while the remainder used the frozen low-trigger/following-open
stop semantics. A new decision was permitted at the prior exit candle, and every ledger remained
non-overlapping. Increased cadence therefore reflects actual chosen duration, not a one-hour lock.

## Uncertainty audit

Twenty thousand paired UTC-day bootstrap draws give the following 21-bps log-return intervals:

| Window | Learned 95% interval | Learned − constant 95% interval | P(learned > constant) |
|---|---:|---:|---:|
| November | [-1.5505, -0.8340] | [-0.7487, -0.2629] | 0.0% |
| December | [-0.3999, -0.1780] | [-0.1998, +0.0967] | 19.5% |
| Jan-Jun consumed | [-5.0093, -3.3120] | [-2.7888, -1.4981] | 0.0% |

Per-episode predictions for all three sell candidates were not retained in the sealed campaign, so
candidate selection-frequency bootstrap cannot be reconstructed. Model selection is therefore
explicitly `INCONCLUSIVE`; this limitation cannot rescue the economic result because gross edge is
near zero and every 21/31-bps point result is negative.

## Decision

Reject the after-centered-minimum buy policy and learned duration/stop surface. The experiment met
the user's requested high cadence—up to 18.57 trades/day in November—but did not create pre-fee
edge, so more frequent trading amplified costs. Do not tune on the now-opened consumed period.
Operational action remains `NO_TRADE`; no checkpoint is deployment-ready.

## Safety boundary

No broker-native request, testnet order, mainnet credential, or live-order route is introduced.
The models produce research scores and paper-replay ledgers only. Operational action remains
`NO_TRADE` for any result because the available score history is already consumed.
