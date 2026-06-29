# Changelog

## 0.1.0 - 2026-06-20

- Added offline-first Binance Spot research and paper-trading MVP with no mainnet order path.
- Added research feasibility docs, source register, bot-family comparison, fee/friction analysis, Sharia position docs, and technical policy mapping.
- Added ports-and-adapters domain/application/adapters/interfaces structure.
- Added deterministic synthetic generator, replay validation, feature/label/dataset build, transparent baseline, tabular ML baseline, backtest, paper simulation, risk gates, Sharia gates, SQLite ledger, CLI, FastAPI local UI, reporting, monitoring, and shadow-only supervisor.
- Added tests for default-deny behavior, inventory ownership, risk/compliance fail-closed checks, order-book gaps, deterministic replay, architecture boundary, CLI/UI smoke, fault simulation, and offline vertical slice.
- Recorded quality evidence: `make test` PASS with 23 tests and 75% coverage; `make demo` PASS; build and wheel install PASS; Docker/Ruff/Mypy/Bandit/import-linter/pip-audit NOT_RUN where unavailable.
