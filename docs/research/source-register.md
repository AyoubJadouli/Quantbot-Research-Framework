# Source Register

Access date: 2026-06-20.

| Source | Date/venue | Claim supported | URL |
|---|---|---|---|
| Binance Spot account endpoints | Official docs, current page | Account info includes commission rates; account/symbol commission endpoint returns standard, special, tax and BNB discount fields. | https://developers.binance.com/docs/binance-spot-api-docs/rest-api/account-endpoints |
| Binance Spot trading fee page | Official Binance fee page, current page | Regular user spot fee shown as 0.100% maker / 0.100% taker, with VIP tiers and BNB discount display. | https://www.binance.com/en/fee/trading |
| Binance Spot filters | Official docs, current page | PRICE_FILTER, LOT_SIZE, MIN_NOTIONAL, NOTIONAL, and other filters constrain valid order price/quantity/notional. | https://developers.binance.com/docs/binance-spot-api-docs/filters |
| Binance Spot trading endpoints | Official docs, current page | Spot order types, order-list behavior, cancel/replace semantics, and self-trade prevention parameters. | https://developers.binance.com/docs/binance-spot-api-docs/rest-api/trading-endpoints |
| Binance Spot errors | Official docs, current page | `-1006` and `-1007` leave execution status unknown and require reconciliation. | https://developers.binance.com/docs/binance-spot-api-docs/errors |
| Binance market data endpoints | Official docs, current page | Historical klines, aggregate trades, recent trades, order-book snapshots, book ticker are available. | https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints |
| Binance WebSocket streams | Official docs, current page | Connections are limited to 24h; ping/pong lifecycle; diff-depth sequence handling and gap invalidation. | https://developers.binance.com/docs/binance-spot-api-docs/web-socket-streams |
| DeepLOB | Zhang, Zohren, Roberts, arXiv 2018 | Deep LOB models can predict short-horizon mid-price moves in equities, but this is not direct spot-crypto profitability evidence. | https://arxiv.org/abs/1808.03668 |
| Short-term predictability in order-book markets | Lucchese, Pakkanen, Veraart, arXiv 2022 | High-frequency predictability can exist in LOB returns, but representation and validation matter. | https://arxiv.org/abs/2211.13777 |
| Probability of Backtest Overfitting | Bailey et al., SSRN/AMS-related work | Many trials can select false strategies; PBO-style accounting is necessary. | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253 |
| Deflated Sharpe Ratio | Bailey and Lopez de Prado, 2014 | Sharpe must be corrected for multiple testing, non-normality, and selection. | https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551 |
| Purged / embargoed validation | Lopez de Prado, financial ML method | Label horizons that overlap validation folds leak information without purging/embargo. | https://en.wikipedia.org/wiki/Purged_cross-validation |
| ML Bitcoin trading under transaction costs | Bysik and Slepaczuk, arXiv 2026 | Naive sign strategies can fail after 10 bps costs; cost-aware filters reduce turnover. | https://arxiv.org/abs/2606.00060 |
| Agentic Trading survey | Xia et al., arXiv 2026 | LLM trading-agent literature has weak comparability, sparse transaction-cost reporting, and poor reproducibility. | https://arxiv.org/abs/2605.19337 |
| AAOIFI Sharia standards page | Official AAOIFI page | AAOIFI maintains Sharia standards; relevant principles must be applied by qualified authorities. | https://aaoifi.com/shariaa-standards/?lang=en |
| CryptoHalal paper | Al-Khalifa, arXiv 2022 | Crypto halal/haram classification is a research problem with differing criteria; not a universal fatwa. | https://arxiv.org/abs/2211.06305 |
