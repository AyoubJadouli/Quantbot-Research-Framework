# All4One 1m Mandatory-Daily Extended Search — 2026-07-09

Status: no profitable causal candidate; research action remains mandatory daily

## Compact summary

The search continued after the first causal strategy was worse than the invalid historical result. More than 1,000 mandatory-action rules/models were evaluated across three- and ten-pair universes. Every reported candidate completed one paper buy/sell cycle on all 91 April-June holdout days; abstention was not available.

No validation-selected causal candidate was profitable. The least-negative valid candidate was a shared ten-pair extra-trees realized-net regressor at 16:00 UTC with a four-hour `+100/-150` bps exit: **-1102.91 bps at 20 bps** and **-1951.89 bps at 31 bps**.

## Correctness fix

The no-touch first-touch label had treated the equal “target not hit / stop not hit” sentinels as a stop. The corrected condition requires the stop to have actually occurred. A regression test now verifies that flat no-touch paths remain timeout outcomes. Binary target-hit labels were unaffected, but all realized-net and online-outcome campaigns were rerun.

## Campaign results

| Campaign selected on pre-holdout validation | Candidates | April-June 20 bps | April-June 31 bps | Daily coverage |
|---|---:|---:|---:|---:|
| Corrected expected-net diagnostic | 4 | -1040.18 bps | -1895.07 bps | 91/91 |
| Long-horizon fixed-time classifier | 36 | -2163.40 bps | -2912.21 bps | 91/91 |
| Corrected online outcome selector | 672 | -2898.41 bps | -3577.67 bps | 91/91 |
| Three-pair fixed-time net regression | 108 | -1996.91 bps | -2761.42 bps | 91/91 |
| Three-pair direct multiclass ranker | 72 | -2595.34 bps | -3303.27 bps | 91/91 |
| Balanced ten-pair multiclass ranker | 18 | -1879.71 bps | -2655.33 bps | 91/91 |
| Ten-pair shared net regression | 18 | **-1102.91 bps** | **-1951.89 bps** | 91/91 |
| Ten-pair pairwise ranker | 18 | -1770.87 bps | -2556.77 bps | 91/91 |

The corrected expected-net diagnostic still uses a retrospective full-day timestamp maximum and is not a valid deployable policy; it is included only to show the labeling correction’s effect. All fixed-time, online, multiclass, shared-net, and pairwise campaigns are causal with respect to the decision timestamp.

## Opportunity ceiling

The ten-pair 12:00 UTC, four-hour `+150/-200` profile has a hindsight best-of-ten ceiling of **+6440.23 bps at 31 bps**, 67/24 wins/losses, and 91/91 days. This uses each day’s future outcome to choose the symbol and is therefore noncausal. It proves that ex-post opportunity exists, not that it is predictable. All causal models failed to capture that ceiling.

## Decision

The original positive forced-daily result remains invalid because it selected the best timestamp after scanning the full day. Continuing to tune the consumed April-June holdout would manufacture a post-hoc winner rather than find a trustworthy optimum. The current best honest result is the least-negative ten-pair shared-net candidate, not a profitable strategy.

The next evidence-bearing step is prospective data: freeze one or more candidate rankers now, collect new unseen months and executable spread/order-book features, then compare them without reopening April-June selection.

## July prospective update

The least-negative ten-pair shared-net candidate was frozen and evaluated on newly downloaded July 1-7 data. It completed 7/7 cycles but lost -254.16 bps at 20 bps and -329.23 bps at 31 bps; all seven outcomes were negative at 31 bps. See the [prospective experience](all4one-july-prospective-check-2026-07-09.md).

## Artifacts

- [Corrected timeout-label implementation](../../scripts/train_all4one_1m_retrained_walkforward.py)
- [Corrected expected-net summary](../../labs/results/all4one-1m-expected-net-refinement-corrected-20260709/summary.json)
- [Long-horizon summary](../../labs/results/all4one-1m-mandatory-long-horizon-20260709/summary.json)
- [Corrected online selector summary](../../labs/results/all4one-1m-mandatory-online-selector-corrected-20260709/summary.json)
- [Three-pair fixed-net summary](../../labs/results/all4one-1m-mandatory-fixed-net-20260709/summary.json)
- [Three-pair ranker summary](../../labs/results/all4one-1m-mandatory-ranker-20260709/summary.json)
- [Balanced ten-pair ranker summary](../../labs/results/all4one-1m-mandatory-ranker-10pair-balanced-20260709/summary.json)
- [Ten-pair shared-net summary](../../labs/results/all4one-1m-mandatory-net-10pair-20260709/summary.json)
- [Ten-pair pairwise summary](../../labs/results/all4one-1m-mandatory-pairwise-10pair-20260709/summary.json)
- [Ten-pair oracle ceilings](../../labs/results/all4one-1m-mandatory-ranker-10pair-balanced-20260709/oracle_ceiling.json)
- [July prospective summary](../../labs/results/all4one-1m-july-prospective-20260709/summary.json)
