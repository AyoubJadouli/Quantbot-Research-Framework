# Request For GPT-5.5 Pro: Refine The Existing All4One Strategy

You are helping refine an existing Binance Spot research/paper-trading strategy. Do not replace the strategy with a completely different idea. The goal is to improve the current All4One family using the included code, summaries, and compact validation artifacts.

Important safety scope:

- This is research and paper validation only.
- Do not add live Binance mainnet order submission.
- Do not request credentials.
- Strategies must remain paper/backtest research artifacts.

## What To Optimize

Refine the existing All4One strategy to get the best possible models and policy, without shifting to an unrelated strategy.

Current strongest full-window latest-3-month validation pocket:

- Strategy: ZEC+TAO All4One DL cascade with dynamic stop tightening and 4h symbol momentum filter.
- Return: `+3220.56 bps`
- Hold comparison: `+2305.76 bps`
- Fills: `94`
- Wins / losses: `62 / 32`
- Win rate: `65.96%`
- Weakness: validation-tuned, symbol-concentrated, long inactive gaps.

Current hard rolling-24h references:

- Max-return hard-24h profile: `+1744.08 bps`, `162` fills, `62.35%` win rate.
- Max-win-rate hard-24h avoid profile: `+1249.78 bps`, `160` fills, `73.13%` win rate.

First EV policy experiment:

- Best first-pass EV profile: `+1530.46 bps`, `74` fills, `58.11%` win rate.
- Survived +10 bps slippage stress at `+262.06 bps`.
- Did not beat the existing hard-24h max-return profile yet.

## What The Included Bundle Contains

- Self-contained full experiment report.
- Current strategy memory and latest EV notes.
- Core scripts:
  - `test_all4one_ev_policy.py`
  - `optimize_all4one_daily_fallback.py`
  - `test_all4one_dl_cascade.py`
  - candidate-quality and avoid-trade trainers
  - dynamic-stop and anti-loss trainers
  - multi-pair LSTM trainer
  - core All4One feature/model helper
- Compact result artifacts:
  - summary JSONs
  - frontier CSVs
  - executed trade CSVs
  - sampled candidate/prediction CSVs

Large raw candle files and full prediction CSVs are intentionally excluded to keep the bundle under 10 MB.

## Please Focus On These Questions

1. How should the current All4One cascade be refined without changing the base idea?
2. How should the EV policy be calibrated so it beats the current threshold/fallback policies?
3. Which model outputs should be trained next?
4. How should the candidate queue/backfill selector be improved?
5. How can we increase trades without repeating the failed high-frequency overtrading result?
6. How should primary and fallback lanes be separated?
7. How should dynamic target, stop, and hold time be modeled?
8. How should the loss/anti-loss targets be reformulated?
9. Which validation gates are mandatory before promotion?
10. Which exact code changes or experiments should be run next?

## Constraints

Do not simply recommend:

- Lowering thresholds to force more trades.
- Chasing win rate alone.
- Promoting the April 1 calendar cut.
- Trusting 5 bps or 20 bps tiny-target profiles without execution stress.
- Replacing the whole strategy with unrelated approaches.

Prefer refinements such as:

- Calibrated expected-PnL model.
- Downside quantile targets.
- Target-before-stop probability calibration.
- Bad-timeout and recovery-after-drawdown targets.
- Symbol-specific calibration.
- Regime features that explain the April-June improvement without using calendar date directly.
- EV-ranked candidate queue/backfill.
- Primary/fallback lane separation.
- Walk-forward, symbol-holdout, and cost-stress validation.

## Desired Output

Please produce:

1. A brutally honest diagnosis of why the current strongest profiles work and fail.
2. A ranked list of the next 10 experiments, from highest expected value to lowest.
3. Exact target definitions for the next model(s).
4. Suggested changes to `scripts/test_all4one_ev_policy.py`.
5. Suggested changes to training scripts, if any.
6. A promotion checklist with concrete metrics.
7. Any likely overfitting risks in the current artifacts.

