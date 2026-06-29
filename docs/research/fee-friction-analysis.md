# Fee and Friction Analysis

Binance's public fee page showed regular-user Spot fees of 0.100% maker and 0.100% taker at access time. Account and symbol-specific rates can also be queried from Spot account endpoints, but P0 defaults to a conservative research floor instead of allowing discounts to silently flip a strategy from no-go to go.

A two-sided round trip at 10 bps per side costs about 20 bps before spread, slippage, latency, missed fills, adverse selection, rounding, taxes, and safety margin. For a strategy taking both entry and exit as taker, an estimated gross edge below 30-60 bps is usually not defensible under conservative assumptions. Passive orders may reduce explicit fees or spread crossing but introduce missed fills, queue uncertainty, and adverse selection.

Observable costs:
- actual commission asset and amount after fill;
- bid/ask spread from book ticker or L2;
- fill price versus decision mid;
- rejection and timeout rates;
- realized slippage in paper/testnet/live.

Modeled costs:
- queue position;
- missed-fill opportunity cost;
- post-fill adverse selection;
- stale-data and reconnect effects;
- taxes and jurisdictional reporting impact.

Fee drag dominates as turnover increases. A system trading every few seconds must overcome thousands of bps of annualized fee/spread drag before any risk-adjusted return is plausible. The P0 strategy is intentionally abstention-heavy and uses edge-vs-friction gates.
