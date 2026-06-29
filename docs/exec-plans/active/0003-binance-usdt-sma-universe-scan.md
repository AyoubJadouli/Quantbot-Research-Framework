# ExecPlan 0003 Binance USDT SMA Universe Scan

Objective: create a public-data research process that scans the current top Binance USDT spot pairs, computes SMA and liquidity features, ranks candidates, and exports a halal-review candidate list.

Scope:
- fetch public Binance market data only from `data-api.binance.vision`;
- select current top USDT spot pairs by 24h quote volume;
- gather daily klines for each pair and compute SMA/momentum/liquidity scores;
- apply mechanical pre-screen exclusions for obvious non-candidates such as fiat/stable bases, leveraged token suffixes, or staking/yield wrappers;
- export JSON/CSV artifacts for research review;
- add CLI command and focused tests.

Non-goals:
- no signed Binance account endpoint;
- no live trading or order-submission path;
- no automated fatwa or final halal certification;
- no LLM-directed trading.

Safety constraints:
- output statuses are `needs_scholar_review` or `excluded_pre_screen`, never `approved`;
- missing data fails closed by lowering/omitting ranking, not by inventing results;
- scanner is research-only and public-data-only.

Implementation milestones:
- [x] public universe scanner module;
- [x] CLI command;
- [x] tests and docs;
- [x] run live public-data scan and record evidence.

Evidence:
- `src/quantbot/adapters/binance_public/universe_scan.py` fetches only `https://data-api.binance.vision`, selects top spot `USDT` pairs by 24h quote volume, computes 20/50 SMA, 7d momentum, 30d realized volatility, liquidity, score, and pre-screen status.
- `quantbot research scan-universe --top 100 --out labs/results/universe_scan --preview 20` completed on 2026-06-21 local time and wrote:
  - `labs/results/universe_scan/summary.json`
  - `labs/results/universe_scan/sma_universe_scan.json`
  - `labs/results/universe_scan/sma_universe_scan.csv`
  - `labs/results/universe_scan/halal_review_candidates.json`
- Latest public-data scan summary: `row_count=96`, `candidate_count=89`, source `https://data-api.binance.vision`, generated at `2026-06-20T23:59:26.856878+00:00`.
- Pre-screen verification: `USD1USDT`, `RLUSDUSDT`, `USDCUSDT`, `FDUSDUSDT`, and `币安人生USDT` are excluded from `halal_review_candidates.json`.
- Focused scanner tests: `.venv/bin/python -m pytest -o addopts='' tests/unit/test_universe_scan.py -q` -> `3 passed`.
- Full tests: `make PYTHON=.venv/bin/python test` -> `31 passed`.
- Architecture check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` -> `architecture_check=PASS`.
- Security check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` -> `secret_scan=PASS`; pip-audit found no known vulnerabilities, with the existing local-package audit skip for `halal-spot-quantbot`.
