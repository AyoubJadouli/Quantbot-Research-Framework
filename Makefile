PYTHON ?= python

.PHONY: bootstrap format lint typecheck test security architecture-check build ci demo backtest simulation report docker-build clean

bootstrap:
	$(PYTHON) -m pip install -e . --no-build-isolation || true

format:
	@if command -v ruff >/dev/null 2>&1; then ruff format .; else echo "NOT_RUN: ruff not installed"; fi

lint:
	@if command -v ruff >/dev/null 2>&1; then ruff check .; else echo "NOT_RUN: ruff not installed"; fi

typecheck:
	@if command -v mypy >/dev/null 2>&1; then mypy src tests; else echo "NOT_RUN: mypy not installed"; fi

test:
	PYTHONPATH=src $(PYTHON) -m pytest

security:
	@if command -v bandit >/dev/null 2>&1; then bandit -q -r src; else echo "NOT_RUN: bandit not installed"; fi
	$(PYTHON) scripts/secret_scan.py .
	@if command -v pip-audit >/dev/null 2>&1; then pip-audit; else echo "NOT_RUN: pip-audit not installed"; fi

architecture-check:
	$(PYTHON) scripts/architecture_check.py
	@if command -v lint-imports >/dev/null 2>&1; then lint-imports; else echo "NOT_RUN: import-linter not installed"; fi

build:
	mkdir -p dist
	$(PYTHON) setup.py sdist bdist_wheel

ci: lint typecheck architecture-check test security build

demo:
	PYTHONPATH=src $(PYTHON) scripts/generate_demo.py

backtest:
	PYTHONPATH=src $(PYTHON) -m quantbot.cli.main backtest run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/backtest

simulation:
	PYTHONPATH=src $(PYTHON) -m quantbot.cli.main simulation run --config config/research.example.yaml --events data/replays/demo_events.jsonl.gz --out labs/results/simulation

report:
	PYTHONPATH=src $(PYTHON) -m quantbot.cli.main report build --config config/research.example.yaml --results labs/results/backtest --out labs/results/report

docker-build:
	@if command -v docker >/dev/null 2>&1; then docker build -t quantbot-p0 .; else echo "NOT_RUN: docker not installed"; fi

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
