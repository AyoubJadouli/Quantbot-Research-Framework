# Testing Evidence

Executed on 2026-06-20 in the local sandbox.

| Check | Result | Evidence |
|---|---|---|
| Unit/integration/e2e/fault/architecture tests | PASS | `make test`: 23 passed, 75% coverage. |
| Offline demo | PASS | `make demo`: generated synthetic replay, dataset, baseline model, evaluation, rules and ML backtests, simulation, report, supervisor shadow JSON. |
| Architecture check | PASS / partial | Custom architecture script PASS; import-linter NOT_RUN because unavailable. |
| Security check | PASS / partial | Secret scanner PASS; Bandit and pip-audit NOT_RUN because unavailable. |
| Build | PASS | `make build`: wheel and sdist created. |
| Wheel install | PASS | `pip install --force-reinstall --no-deps dist/halal_spot_quantbot-0.1.0-py3-none-any.whl`; `quantbot --help` succeeded. |
| Docker build | NOT_RUN | Docker command unavailable in sandbox. |
| Ruff format/lint | NOT_RUN | Ruff unavailable. |
| Strict MyPy | NOT_RUN | Mypy unavailable. |

Warnings: pytest reported two `ResourceWarning` messages for SQLite connection cleanup. They did not affect test outcomes but should be addressed in a P1 cleanup task.
