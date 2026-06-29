# ExecPlan 0022: Research And Live Paper Dashboard

Status: implemented; awaiting review

Date: 2026-06-28

## Goal

Extend the existing local FastAPI dashboard so it can visualize local candle/training data, inspect the latest One4All validation artifact, run selectable research backtests over local data, and start/stop/watch the current paper live-test process.

## Safety Constraints

- UI remains research/paper-only and must not introduce a Binance mainnet order path.
- Live control may start only `scripts/live_test_15m.py` with `config/live-test-15m.yaml`; no arbitrary command execution.
- All live-test state is local JSON in `labs/results/ui_live_test`; no credentials or broker-native requests.
- Backtests read local candle data and write no exchange orders.

## Checklist

- [x] Add live-test JSON state output to `scripts/live_test_15m.py`.
- [x] Add UI service helpers for training charts, model metrics, selectable monthly rotation backtest, and managed paper live-test subprocess state.
- [x] Add API routes for the new research/live dashboard functions.
- [x] Update dashboard HTML/CSS/JS with data chart, model metrics, backtest controls, and live-test controls.
- [x] Revise the first viewport so the new research workbench is visible before legacy dashboard summaries.
- [x] Collapse secondary/reference material so active research controls are not buried in one overloaded page.
- [x] Add a GET-compatible backtest JSON route for direct browser opening.
- [x] Redesign the workbench after user review: left status rail, compact summary strip, side-by-side model charts, explicit-run backtest, readable live metrics, and collapsed archive sections.
- [x] Reduce browser/API pressure by removing automatic backtest execution on page load, avoiding API fetches on resize, increasing live polling to 10s, adding request timeouts, and caching validation prediction reads.
- [x] Replace the single scrolling workbench with app-style view navigation so only Overview, Model Lab, Backtest, Paper Live, or Reference is visible at once.
- [x] Show the applied backtest config/run number and clear stale results whenever inputs change, so repeated runs cannot look unchanged.
- [x] Run compile and targeted UI tests.
- [x] Update experience memory with the UI implementation and safety notes.

## Results

- New service: `src/quantbot/ui/research_dashboard.py`
- Updated routes: `/api/research/model-summary`, `/api/research/training-data`, `/api/research/validation-predictions`, `/api/research/backtest`, `/api/live-test/status`, `/api/live-test/start`, `/api/live-test/stop`.
- Updated dashboard: `src/quantbot/ui/templates/dashboard.html` and `src/quantbot/ui/static/dashboard.css`.
- Follow-up visual fix: renamed the page to `Quantbot Research Workbench`, added top links to Model Lab/Backtest/Paper Live, added a workbench status band, and moved the old run summary below the new controls as `Legacy Run Summary`.
- Runtime fallback: live-test status now degrades cleanly when `ps` process inspection is blocked by the managed shell, returning `process_inspection_available: false` instead of a 500.
- Redesign pass: `src/quantbot/ui/templates/dashboard.html` and `src/quantbot/ui/static/dashboard.css` now present a quieter dashboard-style workbench, with explicit loading/error state in the browser and no hidden auto-backtest request.
- App-shell pass: the UI now uses a left navigation rail and hash-addressable views (`Overview`, `Model Lab`, `Backtest`, `Paper Live`, `Reference`) instead of stacking all sections in one scrolling page.
- Backtest clarity pass: the Backtest view now displays the exact applied period, formation days, fee bps, window count, and run number; changing any input clears the old chart/rows until the user runs again.
- API responsiveness check after warmup: live status about 0.02s, training data about 0.27s, validation predictions about 0.35s, and the six-month guarded rotation backtest about 0.86s.
- Visual check screenshot: `labs/results/ui_live_test/workbench-redesign-20260628.png`.
- Live-state path: `labs/results/ui_live_test/live_state.json`.
- Verification:
  - `.venv/bin/python -m py_compile scripts/live_test_15m.py src/quantbot/ui/research_dashboard.py src/quantbot/ui/routes.py src/quantbot/ui/app.py`
  - `.venv/bin/python -m py_compile src/quantbot/ui/research_dashboard.py src/quantbot/ui/routes.py src/quantbot/ui/app.py`
  - `.venv/bin/python -m pytest tests/e2e/test_cli_ui.py`
  - `.venv/bin/python scripts/live_test_15m.py --config config/live-test-15m.yaml --iterations 1 --refresh-seconds 0 --state-json labs/results/ui_live_test/smoke_live_state.json --no-screen`
  - `curl http://127.0.0.1:8000/api/research/model-summary`
  - `curl http://127.0.0.1:8000/api/live-test/status`
  - `chromium --headless --disable-gpu --virtual-time-budget=6000 --screenshot=labs/results/ui_live_test/workbench-redesign-20260628.png --window-size=1440,1100 http://127.0.0.1:8000/`
- Running local server for the latest verification: `.venv/bin/quantbot ui serve --config config/base.example.yaml --host 127.0.0.1 --port 8000`. In this managed shell, detached `screen`/`nohup` launches may be blocked.

## Acceptance Criteria

- Dashboard loads without external frontend build tooling.
- `/api/research/training-data`, `/api/research/model-summary`, `/api/research/backtest`, and `/api/live-test/status` return JSON.
- User can start and stop the paper live-test process from the UI and watch latest state when it is running.
- Backtest period selection works from the browser and returns equity/trade rows.
- Documentation states the UI is paper/research-only.
