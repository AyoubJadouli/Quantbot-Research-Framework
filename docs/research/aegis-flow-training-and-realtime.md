# AegisFlow Training And Real-Time Paper Test

Status: data pipeline and simulator implemented; valid trained checkpoint pending sufficient L2 data

## Why Training Is Pending

The repository and Binance's official Spot archive do not contain historical L2 depth for the requested 10-pair universe. Public datasets found during research were futures, single-pair, or different-exchange datasets and were rejected as mismatched training evidence. A model was not trained on candles, synthetic labels, or futures and presented as a Binance Spot L2 model.

The included short recorder smoke is intentionally insufficient: four-hour competing-risk labels require observations after each decision, and reliable validation requires many independent days and regimes.

## High-Selectivity Profile

`config/aegis-flow.high-selectivity.research.yaml` tightens the original framework around the loss economics seen in the predecessor backtest:

- Minimum entry-fill probability: 0.65.
- Minimum TP-first probability: 0.75.
- Maximum uncertainty: 0.12.
- Minimum expected utility: 8 bps.
- Default dynamic TP/SL: +50/-30 bps.
- Hard stop: 60 bps; adaptive stop may tighten only.
- Maximum spread: 12 bps.
- Entry price improvement: one valid tick with at most 2 bps concession.
- Fee assumption: 10 bps per side.

These values favor precision and abstention. They are research hypotheses, not tuned profitability claims.

## Data Collection

Record the ten public Spot depth-20 streams at 100 ms and aggregate trades used only for fill labels:

```bash
PYTHONPATH=src ./scripts/record_aegis_flow_l2.py
```

For a bounded smoke run:

```bash
PYTHONPATH=src ./scripts/record_aegis_flow_l2.py --duration-seconds 60
```

Files are written under `data/raw/aegis-flow-l2/` with a SHA-256 manifest. Recording is public-data-only and has no authenticated exchange path.

Collect at least seven continuous days before an engineering smoke model and preferably 30-90 days across regimes before evaluating economic performance. Each file must preserve at least four future hours for labels.

## Dataset Construction

```bash
PYTHONPATH=src python scripts/build_aegis_flow_dataset.py \
  data/raw/aegis-flow-l2/*.jsonl.gz \
  --out data/processed/aegis-flow-training.npz
```

The builder creates 120-step one-second sequences containing spread, microprice displacement, top/depth imbalance, depth notional, short returns, order-flow imbalance, and a symbol indicator. Labels are:

- Passive entry trade-through within 45 minutes.
- TP first, stop first, or timeout over four hours after fill.
- Timeout return, maximum favorable excursion, and maximum adverse excursion.

Trade-through is still an approximation to queue position, so later acceptance replay must be more conservative.

## Model Training

Install the optional local research dependency:

```bash
python -m pip install -e '.[torch]' --no-build-isolation
```

Train the causal residual TCN with fill, competing-risk, and regression heads:

```bash
PYTHONPATH=src python scripts/train_aegis_flow_model.py \
  data/processed/aegis-flow-training.npz \
  --out labs/checkpoints/aegis-flow-competing-risk.pt
```

Defaults use 64 hidden channels, four dilated TCN blocks, 20% dropout, AdamW at 0.001, class-weighted outcome loss, gradient clipping, and early stopping. Splits are chronological with a five-hour purge before validation and test folds. The checkpoint records the dataset hash, feature schema, normalization, parameters, losses, and untouched test classification metrics.

Accuracy is not promotion evidence. Queue-aware net utility and calibration remain mandatory.

## Real-Time Paper Simulator

Run immediately in clearly marked shadow mode:

```bash
PYTHONPATH=src ./scripts/simulate_aegis_flow_live.py
```

Run one non-screen smoke iteration:

```bash
PYTHONPATH=src ./scripts/simulate_aegis_flow_live.py \
  --iterations 1 --no-screen \
  --state-json /private/tmp/aegis-flow-state.json
```

After a valid checkpoint exists, run trained-checkpoint mode:

```bash
PYTHONPATH=src ./scripts/simulate_aegis_flow_live.py \
  --checkpoint labs/checkpoints/aegis-flow-competing-risk.pt
```

The screen shows model mode, paper equity, active pending order or position, dynamic stop and target, ten-pair utility/probabilities, and closed trades. It uses public market data only, includes 10 bps fees per side, and never submits or cancels exchange orders.

## Promotion Boundary

The simulator's shadow mode is workflow testing only. A trained checkpoint remains research-only until it passes purged walk-forward evaluation, probability calibration, queue-aware replay, friction stress, daily block-bootstrap confidence intervals, pair-concentration limits, and a sustained prospective paper campaign.
