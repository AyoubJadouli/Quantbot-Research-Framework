# ExecPlan 0006 Public Datasets, Training, and Real-Time Paper Simulation

Objective: download public BTCUSDT, ETHUSDT, and SOLUSDT datasets, train a combined public-data baseline model, and run a bounded SOLUSDT real-time paper simulation.

Scope:
- fetch public Binance kline data only from `data-api.binance.vision`;
- convert public klines into replay events compatible with the existing event model;
- build per-symbol datasets and a combined training CSV;
- train the existing tabular meta-label baseline on the combined dataset;
- run a SOLUSDT real-time paper simulation loop using public market data only;
- expose the workflow through CLI commands.

Non-goals:
- no signed exchange endpoint;
- no account balance fetch;
- no order submission;
- no live trading;
- no automated halal approval.

Safety constraints:
- generated outputs are research artifacts only;
- real-time loop is bounded by iteration count and paper-only;
- missing or insufficient data fails closed;
- no private credentials are used.

Implementation milestones:
- [x] public kline replay downloader;
- [x] public dataset build workflow;
- [x] combined public model training command;
- [x] bounded real-time SOLUSDT paper simulation command;
- [x] tests and docs;
- [x] download/train/run evidence.

Evidence:
- Added `src/quantbot/adapters/binance_public/klines.py` to convert public Binance klines into replay events.
- Added `src/quantbot/research/public_workflow.py` for public replay download, dataset build, combined model training, and bounded real-time paper simulation.
- Added CLI commands:
  - `quantbot data download-public`
  - `quantbot dataset build-public`
  - `quantbot train public-baseline`
  - `quantbot paper realtime-public`
- README command list updated with the public-data workflow.
- Dashboard artifact inventory now tracks:
  - `data/datasets/public/manifest.json`
  - `data/datasets/public/combined_public_dataset.csv`
  - `labs/checkpoints/public_baseline/model.joblib`
  - `labs/checkpoints/public_SOLUSDT/model.joblib`
  - `labs/results/realtime_public_sol_asset_model/summary.json`
- Downloaded public 1m replay files:
  - `data/replays/public/BTCUSDT_1m.jsonl.gz`
  - `data/replays/public/ETHUSDT_1m.jsonl.gz`
  - `data/replays/public/SOLUSDT_1m.jsonl.gz`
- Built public datasets:
  - `data/datasets/public/BTCUSDT/dataset.csv`
  - `data/datasets/public/ETHUSDT/dataset.csv`
  - `data/datasets/public/SOLUSDT/dataset.csv`
  - `data/datasets/public/combined_public_dataset.csv`
  - `data/datasets/public/manifest.json`
- Public dataset manifest: `rows=3000`, symbols `BTCUSDT`, `ETHUSDT`, `SOLUSDT`.
- Trained models:
  - combined public model: `labs/checkpoints/public_baseline/model.joblib`
  - BTC model: `labs/checkpoints/public_BTCUSDT/model.joblib`
  - ETH model: `labs/checkpoints/public_ETHUSDT/model.joblib`
  - SOL model: `labs/checkpoints/public_SOLUSDT/model.joblib`
- Model metrics:
  - combined: `auc=0.6531300322061191`, `brier=0.0823095310991252`, `f1=0.11320754716981132`, `rows=900`
  - BTC: `auc=0.4412751677852349`, `brier=0.007092463942420678`, `f1=0.0`, `rows=300`
  - ETH: `auc=0.6917808219178082`, `brier=0.026092797381607108`, `f1=0.0`, `rows=300`
  - SOL: `auc=0.5236707089552238`, `brier=0.11966166454714638`, `f1=0.0`, `rows=300`
- Ran bounded SOLUSDT real-time public paper simulation with the SOL-specific model:
  - command: `quantbot paper realtime-public --symbol SOLUSDT --model labs/checkpoints/public_SOLUSDT/model.joblib --out labs/results/realtime_public_sol_asset_model --interval 1m --iterations 3 --poll-seconds 2 --history-limit 180`
  - summary: `paper_only=true`, `mode=ml`, `iterations=3`, `orders=0`, `fills=0`, `total_return_bps=0.0`, `latest_replay=labs/results/realtime_public_sol_asset_model/SOLUSDT_1m_latest.jsonl.gz`.
- Focused tests: `.venv/bin/python -m pytest -o addopts='' tests/unit/test_public_market_workflow.py tests/e2e/test_cli_ui.py -q` -> `4 passed`.
- Full tests: `make PYTHON=.venv/bin/python test` -> `35 passed`.
- Architecture check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` -> `architecture_check=PASS`.
- Security check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` -> `secret_scan=PASS`; pip-audit found no known vulnerabilities, with the existing local-package audit skip for `halal-spot-quantbot`.
- UI restarted at `http://127.0.0.1:8000`; `/api/artifacts` shows the public dataset/model and SOL real-time summary artifacts as present.
- Added paginated public kline download support for lookback windows larger than one Binance page.
- Ran SOLUSDT 2-day public-data ML backtest:
  - downloaded replay: `quantbot data download-public --symbols SOLUSDT --interval 1m --limit 2880 --lookback-days 2 --out data/replays/public_2d`
  - replay validation: `event_count=8640`, `duplicate_event_ids=0`, `sequence_gaps=0`, `first_sequence=1`, `last_sequence=8640`
  - backtest command: `quantbot backtest run --config config/research.example.yaml --events data/replays/public_2d/SOLUSDT_1m.jsonl.gz --out labs/results/backtest_sol_2d --model labs/checkpoints/public_SOLUSDT/model.joblib`
  - summary: `mode=ml`, `abstentions=2880`, `decisions=2880`, `orders=0`, `fills=0`, `total_return_bps=0.0`, `max_drawdown_bps=0.0`, `buy_hold_return_bps=676.9096970575439`
  - report command: `quantbot report build --config config/research.example.yaml --results labs/results/backtest_sol_2d --out labs/results/report_sol_2d`
  - report artifacts: `labs/results/report_sol_2d/report.html`, `labs/results/report_sol_2d/equity.html`, `labs/results/report_sol_2d/equity.png`, `labs/results/report_sol_2d/summary.json`
- Post-2-day verification:
  - focused tests: `.venv/bin/python -m pytest -o addopts='' tests/unit/test_public_market_workflow.py tests/e2e/test_cli_ui.py -q` -> `5 passed`
  - full tests: `make PYTHON=.venv/bin/python test` -> `36 passed`
  - architecture check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python architecture-check` -> `architecture_check=PASS`
  - security check: `PATH=.venv/bin:$PATH make PYTHON=.venv/bin/python security` -> `secret_scan=PASS`; pip-audit found no known vulnerabilities.
- Added paper-only public research screening/configs:
  - `config/asset-screening.public-research.example.yaml`
  - `config/research-sol.example.yaml`
  - `config/research-sol-exploratory.example.yaml`
- Added reusable parameter sweep command:
  - `quantbot research sweep-backtest --config config/research-sol.example.yaml --events data/replays/public_2d/SOLUSDT_1m.jsonl.gz --model labs/checkpoints/public_SOLUSDT/model.joblib --out labs/results/sweep_sol_2d`
  - artifacts: `labs/results/sweep_sol_2d/sweep_results.csv`, `labs/results/sweep_sol_2d/sweep_results.json`, `labs/results/sweep_sol_2d/summary.json`
  - best sweep candidate: `hold_winner_exploratory_ml`, `orders=1`, `fills=1`, `total_return_bps=32.88156320000013`, `max_drawdown_bps=14.014072603533156`
- Ran final exploratory SOLUSDT 2-day backtest:
  - command: `quantbot backtest run --config config/research-sol-exploratory.example.yaml --events data/replays/public_2d/SOLUSDT_1m.jsonl.gz --out labs/results/backtest_sol_2d_exploratory --model labs/checkpoints/public_SOLUSDT/model.joblib`
  - summary: `mode=ml`, `abstentions=2876`, `decisions=2886`, `orders=1`, `fills=1`, `total_return_bps=32.88156320000013`, `max_drawdown_bps=14.014072603533156`, `buy_hold_return_bps=676.9096970575439`
  - order note: the filled paper buy had `expected_net_edge_bps=-29.303087403970672` because the exploratory config intentionally lowered the research-only edge gate to `-40`; this is overfit-prone and not deployable.
  - report artifacts: `labs/results/report_sol_2d_exploratory/report.html`, `labs/results/report_sol_2d_exploratory/equity.html`, `labs/results/report_sol_2d_exploratory/equity.png`
- UI restarted at `http://127.0.0.1:8000`; `/api/artifacts` shows `backtest_sol_2d_exploratory_summary`, `report_sol_2d_exploratory_html`, and `sweep_sol_2d_summary`.
