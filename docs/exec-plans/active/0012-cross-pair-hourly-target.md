# ExecPlan 0012 Cross Pair Hourly Target

Objective: research a non-ML, cross-pair, high-volume spot strategy that scans mechanically pre-screened USDT pairs hourly and requires a 30 bps gross target within 60 minutes.

Scope:
- current Binance top-volume USDT symbol list with mechanical halal pre-screen;
- staged one-year 1m replay preparation command with disk guard;
- cross-pair hourly candidate builder;
- target/stop simulator with 30 bps gross target and 20 bps round-trip fee;
- validation tuning over the latest 3-month period.

Non-goals:
- no live trading;
- no mainnet order path;
- no margin, futures, shorting, lending, or derivatives;
- no claim that mechanical pre-screening is a fatwa;
- no claim that validation optimization proves future profitability.

Evidence:
- Literature direction: crypto momentum/liquidity and intraday trading papers support testing liquid cross-sectional momentum, but transaction costs are a major obstacle.
- Added `quantbot data prepare-halal-top-replays`.
- Added `quantbot research cross-pair-target`.
- Generated top-50 mechanically pre-screened current high-volume USDT list at `labs/results/cross_pair_target/halal_top_symbols.json`.
- Full top-50 one-year 1m download was not completed because available disk was about `7.5 GiB`, while compressed replay estimate was about `7.0 GiB` before derived data, and the paginated public API download did not complete a first symbol promptly.
- Ran available cross-pair validation over existing long-history BTC/USDT and SOL/USDT replays for `2026-03-21T20:47:00+00:00` to `2026-06-21T04:17:00+00:00`.
- Best unconstrained validation result: `2` fills, `2` wins, `0` losses, `+20 bps` net total, `+10 bps` average net per trade; too sparse for daily trading.
- Best result with at least `5` fills: `-60 bps`; best result with at least `30` fills: `-380.626062 bps`; daily-like frequency remains unprofitable in this available sample.
- Added compact candle preparation with Binance public monthly archive support via `quantbot data prepare-halal-top-candles`.
- Downloaded a top-10 mechanically pre-screened 100-day 1m candle set at `data/klines/public_100d_top_halal` with manifest `labs/results/cross_pair_target/halal_top10_candles_100d.json`.
- Top-10 100-day symbols: `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `REUSDT`, `TAOUSDT`, `ZECUSDT`, `WLDUSDT`, `XRPUSDT`, `BNBUSDT`, `BICOUSDT`.
- Ran `quantbot research cross-pair-target --candle-dir data/klines/public_100d_top_halal --out labs/results/cross_pair_target_top10_100d --test-months 3 --target-gross-bps 30 --roundtrip-fee-bps 20 --max-hold-minutes 60`.
- Top-10 100-day validation split: `2026-03-22T09:05:00+00:00` to `2026-06-21T16:35:00+00:00`, `19794` hourly candidate rows across `10` symbols.
- Top-10 100-day best grid result: `31` fills, `4` wins, `27` losses, win rate `12.9032%`, `-635 bps` net, average `-20.483871 bps` per fill.
- Top-10 100-day equal-weight hold comparison: `+3658.233116 bps`; strategy underperformed equal-weight hold by `-4293.233116 bps`.
- Top-10 100-day grid had `0` positive-return trials out of `864` under the required `30 bps` gross target and `20 bps` round-trip fee assumption.
- Added `labs/notebooks/cross_pair_volume_perturbation_strategy.ipynb` for a different research-only cross-pair approach: select one pair per day from the prior day's abnormal quote-volume move plus price perturbation, then allow hourly entries only when intraday momentum and current volume shock agree.
- Volume/perturbation notebook default candidate: `30` fills, `24` wins, `6` losses, `80%` win rate, `+156.291077 bps` net, average `+5.209703 bps` per fill over the same top-10 validation window. This is in-sample and overfit-prone; it requires walk-forward validation before any confidence claim.
- Generated graph artifact at `labs/results/cross_pair_volume_perturbation/rotation_trade_dots.png` with green win dots and red loss dots, plus `summary.json` and `rotation_trades.csv`.
- Added reusable fixed-parameter runner `quantbot research volume-perturbation`.
- Downloaded compact one-year 1m candles for the current mechanically pre-screened top-10 set at `data/klines/public_1y_top_halal`, manifest `labs/results/cross_pair_target/halal_top10_candles_1y.json`. Current 1y symbols were `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `REUSDT`, `TAOUSDT`, `WLDUSDT`, `ZECUSDT`, `XRPUSDT`, `BNBUSDT`, `NEARUSDT`.
- Ran the fixed notebook strategy without retuning over `2025-06-21T20:22:00+00:00` to `2026-06-21T20:21:00+00:00`.
- One-year fixed-parameter result: `86` fills, `65` wins, `21` losses, win rate `75.5814%`, `-176.279704 bps` net, average `-2.049764 bps` per fill.
- One-year equal-weight hold comparison: `+9457.221712 bps`; fixed strategy underperformed equal-weight hold by `-9633.501417 bps`.
- One-year outcome attribution: targets `63` fills for `+1890 bps`; stops `9` fills for `-1530 bps`; timeouts `14` fills for `-536.279704 bps`.
- Academic checks used for the next tuning pass:
  - Begušić and Kostanjčar, "Momentum and liquidity in cryptocurrencies" (`https://arxiv.org/abs/1904.00890`): liquid-winner momentum motivates cross-pair liquidity/volume plus momentum ranking.
  - Petukhina, Reule, and Härdle, "Rise of the Machines? Intraday High-Frequency Trading Patterns of Cryptocurrencies" (`https://arxiv.org/abs/2009.04200`): intraday return/volume patterns motivate hour-level filters.
  - Gerhold, Guasoni, Muhle-Karbe, and Schachermayer, "Transaction Costs, Trading Volume, and the Liquidity Premium" (`https://arxiv.org/abs/1108.1167`): transaction costs and turnover must be explicitly penalized.
  - Chen, Zhou, and Wang, "Profitability of simple stationary technical trading rules with high-frequency data of Chinese Index Futures" (`https://arxiv.org/abs/1710.07470`), and Zhu, Jiang, Li, and Zhou, "Profitability of simple technical trading rules of Chinese stock exchange indexes" (`https://arxiv.org/abs/1504.04254`): warn that technical-rule profits often disappear after costs and data-snooping checks.
- Added `quantbot research volume-perturbation-optimize`, which precomputes hourly target/stop outcomes, sweeps `32000` candidates, and scores return, win rate, max drawdown, worst fold return, and positive-fold consistency over `4` time folds.
- One-year optimized in-sample selected result: `75` fills, `63` wins, `12` losses, `84%` win rate, `+679.189198 bps` net, average `+9.055856 bps` per fill, max drawdown `-420 bps`.
- Optimized fold returns: `+93.432485`, `+112.114184`, `+199.045364`, `+274.597165` bps; all `4/4` folds positive.
- Optimized selected parameters: volume weight `1.0`, perturbation weight `3.0`, min rotation score `3.0`, target `50 bps`, stop `150 bps`, min 15-minute momentum `80 bps`, min current volume z-score `1.5`.
- Optimized selected result still underperformed equal-weight hold by `-8778.032514 bps`; this is an in-sample optimizer result and needs a separate unseen out-of-sample period before confidence.
