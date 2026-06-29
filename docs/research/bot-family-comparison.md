# Bot Family Comparison

Scores: 1 poor, 5 strong for P0 suitability under single-account Binance Spot, conservative friction, and halal-policy constraints.

| Family | Edge source | Latency | Fee sensitivity | Data need | Adverse selection | Operational complexity | Halal concerns | Evidence quality | P0 suitability | Reason |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| Candle intraday momentum | Trend continuation | 2 | 4 | OHLCV | 3 | 2 | overtrading/speculation | 2 | 3 | Testable but weak after costs unless selective |
| Candle mean reversion | Short reversal | 2 | 5 | OHLCV | 4 | 2 | overtrading/speculation | 2 | 2 | Often high turnover and cost-fragile |
| Volatility breakout with abstention | Regime-filtered moves | 2 | 3 | OHLCV + spread | 3 | 2 | lower if funded spot and not gambling-like | 3 | 4 | Transparent, low-ish turnover, falsifiable |
| Cross-sectional spot rotation | Relative strength | 1 | 3 | Multi-asset OHLCV | 2 | 3 | asset screening complexity | 3 | 3 | Needs universe screening and capital |
| Maker-first microstructure selection | Spread capture + selection | 5 | 5 | L2, fills | 5 | 5 | spoof/wash risk if misused | 3 | 2 | Retail queue uncertainty too high for P0 |
| Passive market making | Bid/ask spread | 5 | 5 | L2, inventory, latency | 5 | 5 | inventory and manipulation concerns | 3 | 1 | Poor single-account retail fit |
| Order-flow imbalance prediction | LOB imbalance | 4 | 5 | Prospective L2 | 5 | 4 | overtrading | 4 | 2 | Research-only until L2 collected |
| Fill-probability-aware execution | Avoid bad passive fills | 4 | 4 | Orders/fills/L2 | 4 | 4 | execution only can be acceptable | 3 | 2 | P1/P2 after L2 collection |
| Triangular arbitrage | Price inconsistency | 5 | 5 | Multi-pair low-latency | 4 | 5 | high churn/speculation | 2 | 1 | Retail latency and fees dominate |
| Supervised meta-labeling | Filter rules by net edge | 2 | 3 | Features + labels | 3 | 3 | depends on base strategy | 3 | 4 | Good P0 baseline if abstention-heavy |
| Deep LOB models | High-dimensional L2 predictability | 5 | 5 | Massive L2 | 5 | 5 | overtrading | 3 | 1 | P1/P2 research scaffold only |
| RL market making | Inventory-aware quoting | 5 | 5 | Simulator + L2 + fills | 5 | 5 | strategy-family concern | 2 | 1 | Not P0 suitable |
| LLM-directed trading | Text reasoning | 1 | 3 | News/context | 4 | 4 | authority/safety concerns | 1 | 1 | Too dangerous on hot path |
| No-trade/cash | Capital preservation | 5 | 5 | none | 5 | 1 | safest | 5 | 5 | Mandatory benchmark |

Conclusion: P0 chooses a selective volatility-breakout baseline plus cost-aware meta-labeling. Micro-scalping, market making, triangular arbitrage, deep LOB, RL, and LLM-directed trading are rejected for P0.
