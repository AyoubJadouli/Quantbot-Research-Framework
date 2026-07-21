# OverWiner Causal Training And Realtime Preparation

Status: bounded causal campaign complete; rejected for trading; operational result `NO_TRADE`

Last updated: 2026-07-02

## Compact Summary

A shared ten-pair causal GRU was trained on the 15-month OverWiner one-minute store using only
fixed-horizon net targets already reduced by 21 bps. December selected the model, January selected
the fixed-horizon/pair gates, and February-June was mechanically locked until selection finished.
The forecasts were well calibrated, but zero January rules passed every capital-preservation gate.
The rejected diagnostic lost in the locked test, validating `NO_TRADE`.

## Runs And Exact Results

| Run | Purpose | Result |
|---|---|---|
| `smoke-20260702` | One trial/epoch/seed, selection-only | Pipeline passed; January never produced a policy under the initial 576-rule grid; test unopened |
| `full-20260702-v1` | Max 8 trials, patience 3, max 3 epochs, 3 final seeds | Patience stopped after 5 candidates; trial 2 / epoch 3 won at December loss 0.194309 |
| Frozen operational policy | January gates, minimum 30 trades, calibration/concentration/drawdown limits | 0 of 1,536 candidates accepted; `NO_TRADE` |
| February-June operational | Frozen `NO_TRADE` | 0 trades, 0 bps |
| Rejected diagnostic | Global 60m exit, dynamic pair, validation-tuned | 4 trades, 2 wins, -21.147 summed net bps, -21.351 compounded bps, 58.97 bps drawdown |
| Diagnostic +5 bps stress | Same four trades | -41.147 summed net bps |

The winning model was a one-layer GRU with pair embedding 8, hidden size 48, head size 64,
dropout 0.10, and AdamW learning rate 0.001. It was refit for three epochs with seeds 20260702,
20260703, and 20260704.

## Prediction Evidence

- Test MAE/RMSE: 26.544 / 44.792 bps across all 8,637,600 pair-horizon outcomes.
- `P(net>0)`: Brier 0.14229, ECE 0.00790.
- `P(net>=30)`: Brier 0.05744, ECE 0.01031.
- Seven-quantile mean absolute coverage error: 0.00914; maximum 0.01418.
- Forecast calibration did not translate into an executable selective edge after costs.

## Artifacts

- Full summary: `labs/results/overwiner-causal-training/full-20260702-v1/summary.json`
- Run evidence/source hashes: `labs/results/overwiner-causal-training/full-20260702-v1/run-evidence.json`
- Model metadata/checkpoint hashes: `labs/results/overwiner-causal-training/full-20260702-v1/model-metadata.json`
- Trial/epoch ledgers: `labs/results/overwiner-causal-training/full-20260702-v1/trials.csv` and `epoch-history.csv`
- January frontier: `labs/results/overwiner-causal-training/full-20260702-v1/calibration-frontier.csv`
- Saved validation/test predictions: `labs/results/overwiner-causal-training/full-20260702-v1/predictions-validation.npz` and `predictions-locked-test.npz`
- Three research checkpoints: `labs/results/overwiner-causal-training/full-20260702-v1/checkpoints/`
- Training runner/config: `scripts/train_overwiner_models.py`, `config/overwiner-training.research.yaml`
- Realtime preparation: `src/quantbot/ml/overwiner_realtime.py`, `scripts/prepare_overwiner_realtime.py`
- Final realtime manifest: `labs/runtime/overwiner-realtime-overwiner-452306/latest-manifest.json`

## What Worked

- Inputs remained causal; only `terminal_net_bps` and `label_mask` were consumed as targets.
- April-November/December and April-December/January boundaries each used 60-minute purges.
- Proper unweighted BCE kept probability heads calibrated; the 30-bps head is conditional on a
  positive outcome and therefore coherent with `P(net>0)`.
- Every previous feature row was processed through carried recurrent state. Three checkpoints also
  save the state through 2026-06-30 23:59 for exact contiguous continuation.
- Public realtime rebuilding matched offline features at the handoff with maximum absolute
  difference `2.85e-05` and mean difference `3.0e-09`.
- The final public-data smoke prepared `[1,4320,10,44]` fixed input through
  `2026-07-02T14:26:00Z` plus 2,307 exact continuation rows from the saved June cursor. Freshness
  was 25.72 seconds, `reset_state=false`, and authority remained `NO_TRADE`.
- All checkpoints matched their hashes and loaded with `torch.load(..., weights_only=True)`.

## What Failed And Limitations

- No January candidate met all minimum-trade, Brier, ECE, concentration, drawdown, and positive-net
  requirements. Fee stress was not the deciding gate because no rule reached that stage.
- The best positive January diagnostic had only three trades and failed the minimum-trade and
  calibration requirements. It then lost in February-June.
- The 1,536-rule grid was widened after inspecting a selection-only January smoke result. This is
  adaptive reuse of January, not a one-shot predeclared calibration. February-June remained closed,
  but future work should use nested or prospective calibration.
- February-June is mechanically locked for this causal campaign, not pristine at the project level:
  phase one had already reported a future-aware oracle over the full 15 months.
- The model freezes one exit horizon globally. It does not learn `EXIT_NOW` versus
  `HOLD_ONE_MINUTE`, and realtime code currently prepares inputs/state only—there is no inference or
  paper-execution bridge.
- The targets include 21 bps only. Spread, slippage, latency, and missed fills remain zero, so the
  already-negative diagnostic is still optimistic.

## Commands

```bash
.venv/bin/python scripts/train_overwiner_models.py \
  --selection-only --max-trials 1 --max-epochs 1 --final-seeds 1 \
  --out labs/results/overwiner-causal-training/smoke-20260702

.venv/bin/python scripts/train_overwiner_models.py \
  --out labs/results/overwiner-causal-training/full-20260702-v1
```

## Decision And Next Action

Keep the model research-only with `deployment_ready=false`, `trade_authorized=false`, and
operational `NO_TRADE`. Do not continue tuning on February-June. A new experiment needs untouched
prospective data or a predeclared nested walk-forward protocol; dynamic exits additionally require
open-position state and per-minute continuation labels.

## Same-Window Visual Report Addendum

The strict January validation interval was reoptimized separately as a future-aware, non-overlapping
oracle with both signals and exits confined to `2026-01-01 00:00` through
`2026-01-31 22:59 UTC`. It found 3,660/3,660 wins, 105,938.16 summed net bps, and grew nominal
100 USDT to 3,835,538.43 after the included 21 bps. This is an unattainable hindsight ceiling.

On the identical window, the rejected causal diagnostic made three trades, two wins, and grew 100
to 101.98, but failed the 30-trade, Brier, and ECE gates. The operational line therefore remained
flat at 100 under `NO_TRADE`. Images, Mermaid architecture, boundary treatment, and artifacts are
documented in `docs/research/overwiner-validation-backtest-report-2026-07-02.md`.
