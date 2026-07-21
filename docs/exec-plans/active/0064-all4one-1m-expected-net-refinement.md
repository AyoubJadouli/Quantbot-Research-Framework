# ExecPlan 0064: All4One 1m Expected-Net Refinement

Status: completed; refinement rejected

Date: 2026-07-08

## Objective

Improve the forced-daily 1m All4One research strategy while retaining its causal
OHLCV/cross-pair inputs, one paper buy/sell cycle per UTC day, and `NO_TRADE`
operational safety boundary.

## Constraints

- Use only locally available closed 1m OHLCV data for BTCUSDT, ETHUSDT, and SOLUSDT.
- Use March 2026 for model/threshold selection and leave April-June 2026 as the latest
  three-month holdout.
- Select the candidate at the conservative 31 bps round-trip fee, then report 20/31/51 bps.
- Preserve no broker-native request, testnet, mainnet, credential, or live-order path.
- Record the experiment and negative findings in `docs/experiences/`.

## Method

1. Train a causal `HistGradientBoostingRegressor` on execution-consistent realized net bps,
   rather than only a binary target-hit label.
2. Compare four fixed target/stop/horizon variants.
3. Select the minimum predicted-net threshold using March validation at 31 bps.
4. Refit each selected variant on train plus validation and score April-June once.
5. Retain the best validation-selected variant only as a research candidate.

## Acceptance criteria

- The selected candidate must be positive at 31 bps on the untouched holdout to be considered
  a meaningful refinement.
- It must execute one paper round trip on every holdout UTC day available to the simulator.
- Any failure keeps the strategy `NO_TRADE` and is documented as a rejected refinement.

## Artifacts

- Runner: `scripts/refine_all4one_1m_expected_net.py`
- Results: `labs/results/all4one-1m-expected-net-refinement-20260708/`
- Experience: `docs/experiences/all4one-1m-refinement-audit-2026-07-08.md`

## Result

The expected-net campaign completed, but every variant lost on April-June. During audit, the
original full-day forced selector was also found to use future candles when choosing its decision
timestamp. The runner was corrected to causal first-signal/23:00 fallback selection. The corrected
canonical result was -1646.64 bps at 20 bps and -2444.25 bps at 31 bps over 91/91 trade days.

Acceptance criteria therefore failed; the strategy remains `NO_TRADE`.
