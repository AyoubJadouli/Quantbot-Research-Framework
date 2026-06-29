# Research And Live Paper Dashboard

Status: active

Last updated: 2026-06-28

## Compact Summary

Extended the existing FastAPI dashboard into a local research control panel for the latest One4All/guarded-rotation workflow. The UI now shows candle/training data, One4All validation metrics, validation prediction traces, selectable monthly rotation backtests, and start/stop/status controls for the paper live-test process. It remains paper/research-only and does not introduce a Binance mainnet order path.

Follow-up UI pass: the first shipped version still looked like the old dashboard because the legacy title, run summary, and metrics band were still the first viewport. The page was revised into a visible `Quantbot Research Workbench`: workbench title, direct links to Model Lab/Backtest/Paper Live, a three-card strategy/status band, and the legacy run summary moved below the new research controls.

Second UI/API pass: the workbench was still visually noisy and the browser made expensive calls on first load. The page was redesigned around a sticky header, left status rail, compact research summary strip, side-by-side model charts, focused backtest/live panels, and a collapsed archive for legacy dashboard data. The browser no longer auto-runs the rotation backtest on page load and no longer refetches model data on every resize.

## Key Results

| Run | Period | Return | Hold | Fills | Wins/Losses | Notes |
|---|---:|---:|---:|---:|---:|---|
| UI backtest smoke | `2026-01-01` to `2026-06-23` | +2111.94 bps compounded | n/a | 2 monthly paper trades | 1 / 1 | Local 60d guarded rotation API smoke; research-only |
| Live-state smoke | 1 public-data iteration on 2026-06-28 | 0.00 bps | n/a | 0 | 0 / 0 | Market guard returned no-trade; state JSON wrote successfully |

## Evidence

- Dashboard service helpers: `src/quantbot/ui/research_dashboard.py`
- API routes: `src/quantbot/ui/routes.py`
- Dashboard page: `src/quantbot/ui/templates/dashboard.html`
- Dashboard styles: `src/quantbot/ui/static/dashboard.css`
- Live-state writer: `scripts/live_test_15m.py`
- UI tests: `tests/e2e/test_cli_ui.py`
- Active URL during implementation: `http://127.0.0.1:8000`
- Live state path: `labs/results/ui_live_test/live_state.json`
- Redesign screenshot: `labs/results/ui_live_test/workbench-redesign-20260628.png`

## Parameters And Assumptions

- Backtest reads local `data/klines/public_2y_top_halal_5m`.
- Default UI backtest uses 60-day formation, 20 bps roundtrip fees, and 100 USDT starting cash.
- Live-test start endpoint runs only `.venv/bin/python scripts/live_test_15m.py --config config/live-test-15m.yaml --state-json labs/results/ui_live_test/live_state.json --no-screen`.
- UI live controls are process controls for paper testing only; they do not send broker-native orders.
- If a separate terminal `scripts/live_test_15m.py` process is already running, the UI reports it as external and refuses to start a duplicate. It does not stop external processes.
- The UI now loads model/training and live state on first paint, but backtests run only from explicit user action.
- Live-state polling is 10 seconds instead of 5 seconds.

## What Worked

- Existing FastAPI/Jinja dashboard accepted a lightweight extension without new frontend tooling.
- Canvas charts render from JSON APIs without external JavaScript dependencies.
- The live tester can now write a compact JSON state for web polling.
- External live-test detection prevents accidental duplicate paper live loops from the UI.
- Targeted UI tests and endpoint smoke checks passed.
- User-facing layout matters for research velocity: placing new model/backtest/live controls after legacy summary made the implementation look unchanged even though the APIs existed.
- Side-by-side model charts make the first viewport more operational and keep backtest/live controls visible sooner.
- Cached API checks after warmup returned roughly: live status 0.02s, training data 0.27s, validation predictions 0.35s, and six-month backtest 0.86s.

## What Failed

- `nohup` did not persist the dashboard server in this managed environment, so the local server was started with `screen`.
- A stopped UI-launched live-test process briefly remained as a zombie PID; status detection was updated to treat `Z` process state as stopped and clear the stale pid file.
- The first version of the live status could show the zombie PID as running until the dashboard was restarted with the corrected code.
- The first visual revision preserved too much of the old dashboard shell above the fold, so the new workflow was easy to miss.
- In this managed shell, the dashboard process can serve normally in a foreground tool session, but detached `screen`/`nohup` launches can be blocked or killed. The live status route also cannot always call `ps`; it now returns `process_inspection_available: false` instead of failing.
- The second visual pass showed that six metric cards inside the narrow live panel wrapped badly. The live panel now uses a three-column metric grid and normalizes internal status identifiers into readable text.

## Decision

Keep the dashboard as the local research/paper control surface. It is useful for observing training artifacts, quick rotation backtests, and paper live-state monitoring, but it is not a trading console.

Keep the research workflow as the first viewport. Legacy operational summaries should remain available, but not dominate the page when the active task is model/backtest/live paper research.

Keep expensive API operations behind explicit controls. Initial page load should show current state and charts, not silently launch a backtest.

## Next Action

- Add persisted backtest result artifacts from UI runs if repeated comparisons become important.
- Add a browser screenshot regression check if the dashboard layout grows further.
- Add a read-only bridge to detect separately running terminal live-test processes without trying to control them.
- If the UI must persist outside an active Codex/tool session, add a small approved local launcher for this environment rather than relying on `screen`.

Follow-up density/API pass: the workbench still put too much reference material on the same page, and the visible Backtest `API` link opened a POST-only route, producing `{"detail":"Method Not Allowed"}`. The dashboard now keeps active Model Lab, Rotation Backtest, and Paper Live controls visible while collapsing Legacy Run Summary, Universe Candidates, Portfolio Valuation, Ledger, Artifacts, and Manual Panic by default. `/api/research/backtest` also accepts GET with the same safe default/query parameters as the browser form, while POST remains the interactive run path.

Third UI pass: the user clarified that collapsing sections was still not a real web app because every workspace remained stacked in one scrolling page. The dashboard was converted into an app shell with a side navigation rail, hash-addressable views, hidden inactive workspaces, disabled body scrolling, and separate internal panes for Overview, Model Lab, Backtest, Paper Live, and Reference. Safety behavior remains unchanged: research and paper controls only.

Backtest clarity pass: direct POST probes showed the API does change results for different dates and formation windows, but the UI did not make the applied configuration visible and kept old results on screen while inputs were edited. The Backtest view now clears stale results on input changes and shows the exact applied run config plus run number/window count after each run. A targeted test asserts that changing formation days changes the returned summary.
