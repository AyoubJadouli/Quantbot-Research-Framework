# ExecPlan 0005 Local Portfolio Valuation

Objective: show configured user holdings in the CLI and web UI with estimated USDT, USD, and local-currency value, defaulting to Moroccan dirham.

Scope:
- add a local holdings YAML file format;
- value holdings with public Binance price data only;
- convert USD-equivalent value to configured local currency;
- expose portfolio valuation in CLI and local UI;
- keep account balance fetching out of scope.

Non-goals:
- no private exchange account balance endpoint;
- no signed exchange request;
- no order, transfer, withdrawal, or trading path;
- no automated asset approval.

Safety constraints:
- quantities are user-entered local config values;
- prices are public-data estimates;
- local portfolio files are ignored by git;
- missing public prices are displayed as `missing_public_price` and excluded from totals.

Implementation milestones:
- [x] local portfolio config;
- [x] valuation module;
- [x] CLI and UI integration;
- [x] tests and docs;
- [x] verification evidence.

Evidence:
- Added `config/portfolio.example.yaml` and created ignored `config/portfolio.local.yaml` for user-entered balances. `.gitignore` excludes `config/portfolio.local.yaml`.
- Added `src/quantbot/portfolio/valuation.py`:
  - reads local holdings;
  - prices assets through public Binance data at `https://data-api.binance.vision`;
  - treats USD-like stable assets as 1 USDT;
  - converts USD-equivalent totals to configured local currency, default `MAD`;
  - uses `https://open.er-api.com/v6/latest/USD` for live FX and falls back to configured rate when needed;
  - marks missing prices as `missing_public_price`.
- Added CLI commands:
  - `quantbot portfolio init`
  - `quantbot portfolio value --portfolio config/portfolio.local.yaml`
  - `quantbot portfolio value --fallback-fx`
- Added web UI portfolio totals and holdings table in `src/quantbot/ui/templates/dashboard.html`.
- Added API endpoint `/api/portfolio`.
- README updated with portfolio workflow.
- Focused tests: `.venv/bin/python -m pytest -o addopts='' tests/unit/test_portfolio_valuation.py tests/e2e/test_cli_ui.py -q` -> `4 passed`.
- Full tests: `make PYTHON=.venv/bin/python test` -> `33 passed`.
- Architecture check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` -> `architecture_check=PASS`.
- Security check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` -> `secret_scan=PASS`; pip-audit found no known vulnerabilities, with the existing local-package audit skip for `halal-spot-quantbot`.
- CLI fallback smoke: `.venv/bin/quantbot portfolio value --fallback-fx` -> displayed USDT/USD/MAD totals from `config/portfolio.example.yaml` or local config.
- Live public-data smoke with in-memory sample holdings returned `total_usdt=16.4276`, `total_mad=152.92240924`, `usd_to_mad_rate=9.308871`, `fx_source=open.er-api.com`, and public-price statuses.
- HTTP smoke after UI restart:
  - `curl 'http://127.0.0.1:8000/api/portfolio?live_fx=false'` returned MAD portfolio JSON.
  - dashboard HTML contains `Portfolio Valuation`, `Total USDT`, and `MAD value`.
