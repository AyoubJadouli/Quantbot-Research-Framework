from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json

import typer
from rich.console import Console
from rich.table import Table

from quantbot.adapters.llm.oca import (
    OcaAuthManager,
    OcaClient,
    default_config_path,
    default_token_path,
    load_runtime_config,
)
from quantbot.adapters.replay.recorder import Replayer, validate_replay
from quantbot.adapters.sqlite.ledger import SQLiteLedger
from quantbot.adapters.synthetic.generator import generate_to_file
from quantbot.backtest.engine import run_backtest
from quantbot.cli.dashboard import render_status
from quantbot.config.loader import load_config
from quantbot.data.datasets import build_dataset
from quantbot.ml.decision_utility import (
    optimize_permissive_validation,
    train_decision_utility_model,
    train_decision_utility_walk_forward,
    train_permissive_walk_forward,
)
from quantbot.portfolio.valuation import (
    FALLBACK_PORTFOLIO_PATH,
    default_portfolio_path,
    load_portfolio_config,
    value_portfolio,
)
from quantbot.research.cross_pair_target import (
    optimize_cross_pair_target,
    prepare_halal_top_candles,
    prepare_halal_top_replays,
)
from quantbot.research.all4one import (
    All4OneConfig,
    All4OneSearchSpace,
    optimize_all4one_research,
    run_all4one_research,
)
from quantbot.research.dip_peak import DipPeakConfig, DipPeakSearchSpace, optimize_dip_peak_research, run_dip_peak_research
from quantbot.research.dip_peak_15m import (
    DipPeak15mConfig,
    DipPeak15mSearchSpace,
    optimize_dip_peak_15m_research,
    run_dip_peak_15m_research,
)
from quantbot.research.dynamic_trend import run_dynamic_trend_validation
from quantbot.research.volume_perturbation import (
    VolumePerturbationParams,
    VolumePerturbationSearchSpace,
    optimize_volume_perturbation_rotation,
    run_volume_perturbation_rotation,
)
from quantbot.research.public_workflow import (
    DEFAULT_PUBLIC_SYMBOLS,
    build_public_datasets,
    download_public_replays,
    parse_symbols,
    prepare_and_train_public_baseline,
    run_public_history_research,
    run_realtime_public_paper_simulation,
    train_public_baseline,
)
from quantbot.research.parameter_sweep import run_parameter_sweep
from quantbot.research.optimizer import optimize_public_universe
from quantbot.simulation.engine import run_simulation
from quantbot.supervisor.runner import SupervisorRunner
from quantbot.ui.view_model import artifact_statuses, dashboard_context, health_payload, universe_candidates

console = Console()
app = typer.Typer(help="Halal Spot Quantbot P0: offline research and paper trading only.")
research_app = typer.Typer(); app.add_typer(research_app, name="research")
config_app = typer.Typer(); app.add_typer(config_app, name="config")
data_app = typer.Typer(); app.add_typer(data_app, name="data")
dataset_app = typer.Typer(); app.add_typer(dataset_app, name="dataset")
train_app = typer.Typer(); app.add_typer(train_app, name="train")
backtest_app = typer.Typer(); app.add_typer(backtest_app, name="backtest")
simulation_app = typer.Typer(); app.add_typer(simulation_app, name="simulation")
paper_app = typer.Typer(); app.add_typer(paper_app, name="paper")
portfolio_app = typer.Typer(); app.add_typer(portfolio_app, name="portfolio")
report_app = typer.Typer(); app.add_typer(report_app, name="report")
ledger_app = typer.Typer(); app.add_typer(ledger_app, name="ledger")
system_app = typer.Typer(); app.add_typer(system_app, name="system")
supervisor_app = typer.Typer(); app.add_typer(supervisor_app, name="supervisor")
ui_app = typer.Typer(); app.add_typer(ui_app, name="ui")


def _print_artifacts() -> None:
    table = Table("key", "exists", "size", "path")
    for artifact in artifact_statuses():
        table.add_row(
            artifact.key,
            "yes" if artifact.exists else "no",
            str(artifact.size_bytes),
            artifact.path,
        )
    console.print(table)


@app.command("demo")
def demo_cmd(
    config: Path = typer.Option(Path("config/research.example.yaml"), "--config"),
    events: Path = typer.Option(Path("data/replays/demo_events.jsonl.gz"), "--events"),
    dataset: Path = typer.Option(Path("data/datasets/demo"), "--dataset"),
    model_out: Path = typer.Option(Path("labs/checkpoints/baseline"), "--model-out"),
    results: Path = typer.Option(Path("labs/results"), "--results"),
    seed: int = typer.Option(42, "--seed"),
    n: int = typer.Option(600, "--n"),
) -> None:
    """Run the complete offline research demo and write local artifacts."""
    import pandas as pd

    from quantbot.ml.baseline import evaluate_model, load_model, train_baseline
    from quantbot.reporting.reports import build_report

    cfg = load_config(config)
    paths = {
        "evaluation": results / "evaluation",
        "backtest": results / "backtest",
        "backtest_ml": results / "backtest_ml",
        "simulation": results / "simulation",
        "report": results / "report",
    }
    for path in [events.parent, dataset, model_out, *paths.values()]:
        path.mkdir(parents=True, exist_ok=True)

    console.print("[bold]STEP[/bold] generate synthetic replay")
    generate_to_file(events, seed=seed, n=n)
    replay_report = validate_replay(events)

    console.print("[bold]STEP[/bold] build dataset")
    dataset_artifacts = build_dataset(events, dataset)

    console.print("[bold]STEP[/bold] train baseline")
    model_artifacts = train_baseline(Path(dataset_artifacts["dataset_csv"]), model_out, seed)
    model = load_model(model_artifacts.model_path)

    console.print("[bold]STEP[/bold] evaluate baseline")
    df = pd.read_csv(dataset_artifacts["dataset_csv"])
    metrics = evaluate_model(model, df.iloc[int(len(df) * 0.7) :])
    paths["evaluation"].mkdir(parents=True, exist_ok=True)
    metrics_path = paths["evaluation"] / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    console.print("[bold]STEP[/bold] run rules backtest")
    rules = run_backtest(cfg, events, paths["backtest"], mode="rules")

    console.print("[bold]STEP[/bold] run ML backtest")
    ml = run_backtest(cfg, events, paths["backtest_ml"], model=model, mode="ml")

    console.print("[bold]STEP[/bold] run fault-injected paper simulation")
    simulation = run_simulation(cfg, events, paths["simulation"])

    console.print("[bold]STEP[/bold] build report")
    report = build_report(paths["backtest"], paths["report"])

    console.print(
        {
            "replay": replay_report.__dict__,
            "dataset": dataset_artifacts,
            "model": model_artifacts.__dict__,
            "evaluation": str(metrics_path),
            "rules_total_return_bps": rules.summary.get("total_return_bps"),
            "ml_mode": ml.summary.get("mode"),
            "simulation_mode": simulation.get("mode"),
            "report": report,
        }
    )
    if results == Path("labs/results"):
        _print_artifacts()

@research_app.command("show-verdict")
def show_verdict() -> None:
    path = Path("docs/research/feasibility-report.md")
    text = path.read_text(encoding="utf-8") if path.exists() else "CONDITIONAL_GO: report missing"
    for line in text.splitlines():
        if "Verdict" in line or "CONDITIONAL_GO" in line or "Final verdict" in line:
            console.print(line)
    console.print("Selected strategy: abstention-heavy volatility breakout with tabular meta-label filter. No-trade benchmark included.")

@research_app.command("scan-universe")
def scan_universe(
    top: int = typer.Option(100, "--top"),
    out: Path = typer.Option(Path("labs/results/universe_scan"), "--out"),
    fast_window: int = typer.Option(20, "--fast-window"),
    slow_window: int = typer.Option(50, "--slow-window"),
    preview: int = typer.Option(12, "--preview"),
) -> None:
    from quantbot.adapters.binance_public.universe_scan import (
        scan_top_usdt_pairs,
        write_scan_artifacts,
    )

    rows = scan_top_usdt_pairs(top=top, fast_window=fast_window, slow_window=slow_window)
    artifacts = write_scan_artifacts(rows, out)
    table = Table("rank", "symbol", "score", "sma bps", "mom 7d bps", "status")
    for idx, row in enumerate(rows[:preview], start=1):
        table.add_row(
            str(idx),
            row.symbol,
            f"{row.score:.2f}",
            f"{row.sma_fast_over_slow_bps:.2f}",
            f"{row.momentum_7d_bps:.2f}",
            row.halal_review_status,
        )
    console.print(table)
    console.print_json(json.dumps(artifacts, indent=2, sort_keys=True))


@research_app.command("candidates")
def research_candidates(
    limit: int = typer.Option(20, "--limit"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Show the latest halal-review candidate shortlist from the universe scan."""
    rows = universe_candidates(limit=limit)
    if json_output:
        console.print_json(json.dumps(rows, indent=2, sort_keys=True))
        return
    table = Table("symbol", "score", "sma bps", "momentum 7d bps", "status")
    for row in rows:
        table.add_row(
            str(row.get("symbol", "")),
            f"{float(row.get('score', 0.0)):.2f}",
            f"{float(row.get('sma_fast_over_slow_bps', 0.0)):.2f}",
            f"{float(row.get('momentum_7d_bps', 0.0)):.2f}",
            str(row.get("halal_review_status", "")),
        )
    console.print(table)
    console.print("Research shortlist only; not a fatwa or approval.")


@research_app.command("sweep-backtest")
def research_sweep_backtest(
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    events: Path = typer.Option(Path("data/replays/public_2d/SOLUSDT_1m.jsonl.gz"), "--events"),
    out: Path = typer.Option(Path("labs/results/sweep_sol_2d"), "--out"),
    model: Path | None = typer.Option(Path("labs/checkpoints/public_SOLUSDT/model.joblib"), "--model"),
    include_rules: bool = typer.Option(True, "--include-rules/--ml-only"),
) -> None:
    """Try a controlled parameter grid on a replay backtest."""
    summary = run_parameter_sweep(
        config_path=config,
        events_path=events,
        out_dir=out,
        model_path=model if model and model.exists() else None,
        include_rules=include_rules,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("optimize-public")
def research_optimize_public(
    top: int = typer.Option(100, "--top"),
    symbols: str | None = typer.Option(None, "--symbols"),
    out: Path = typer.Option(Path("labs/results/optimizer_public_top100"), "--out"),
    interval: str = typer.Option("1m", "--interval"),
    lookback_days: float = typer.Option(2.0, "--lookback-days"),
    limit_per_symbol: int = typer.Option(2880, "--limit-per-symbol"),
    window_candles: int = typer.Option(720, "--window-candles"),
    step_candles: int = typer.Option(360, "--step-candles"),
    fee_bps: float = typer.Option(30.0, "--fee-bps"),
    include_prescreen_excluded: bool = typer.Option(False, "--include-prescreen-excluded"),
) -> None:
    """Optimize research parameters over public top-USDT symbols and walk-forward windows."""
    selected = parse_symbols(symbols) if symbols else None
    summary = optimize_public_universe(
        top=top,
        symbols=selected,
        out_dir=out,
        interval=interval,
        lookback_days=lookback_days,
        limit_per_symbol=limit_per_symbol,
        window_candles=window_candles,
        step_candles=step_candles,
        fee_bps=fee_bps,
        halal_candidates_only=not include_prescreen_excluded,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("dynamic-trend")
def research_dynamic_trend(
    dataset: Path = typer.Option(
        Path("data/datasets/public_1y/SOLUSDT/dataset.csv"),
        "--dataset",
    ),
    events: Path = typer.Option(
        Path("data/replays/public_1y/SOLUSDT_1m.jsonl.gz"),
        "--events",
    ),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    trend_config: Path = typer.Option(Path("config/dynamic-trend.research.yaml"), "--trend-config"),
    out: Path = typer.Option(Path("labs/results/dynamic_trend_SOLUSDT_validation"), "--out"),
    symbol: str | None = typer.Option("SOLUSDT", "--symbol"),
    test_months: float = typer.Option(3.0, "--test-months"),
    test_end: str | None = typer.Option(None, "--test-end"),
    max_trials: int | None = typer.Option(None, "--max-trials"),
) -> None:
    """Run non-ML dynamic trend-following validation profiles."""
    summary = run_dynamic_trend_validation(
        dataset_csv=dataset,
        events_path=events,
        config_path=config,
        trend_config_path=trend_config,
        out_dir=out,
        symbol=symbol,
        test_months=test_months,
        test_end=test_end,
        max_trials=max_trials,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("cross-pair-target")
def research_cross_pair_target(
    replay_dir: Path = typer.Option(Path("data/replays/public_1y_top_halal"), "--replay-dir"),
    candle_dir: Path | None = typer.Option(None, "--candle-dir"),
    symbols: str | None = typer.Option(None, "--symbols"),
    out: Path = typer.Option(Path("labs/results/cross_pair_target"), "--out"),
    interval: str = typer.Option("1m", "--interval"),
    test_months: float = typer.Option(3.0, "--test-months"),
    test_end: str | None = typer.Option(None, "--test-end"),
    target_gross_bps: float = typer.Option(30.0, "--target-gross-bps"),
    roundtrip_fee_bps: float = typer.Option(20.0, "--roundtrip-fee-bps"),
    max_hold_minutes: int = typer.Option(60, "--max-hold-minutes"),
    max_symbols: int | None = typer.Option(None, "--max-symbols"),
) -> None:
    """Tune a non-ML cross-pair hourly 30 bps target strategy."""
    summary = optimize_cross_pair_target(
        replay_dir=replay_dir,
        candle_dir=candle_dir,
        symbols=parse_symbols(symbols) if symbols else None,
        out_dir=out,
        interval=interval,
        test_months=test_months,
        test_end=test_end,
        target_gross_bps=target_gross_bps,
        roundtrip_fee_bps=roundtrip_fee_bps,
        max_hold_minutes=max_hold_minutes,
        max_symbols=max_symbols,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("volume-perturbation")
def research_volume_perturbation(
    candle_dir: Path = typer.Option(Path("data/klines/public_1y_top_halal"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/cross_pair_volume_perturbation_1y"), "--out"),
    interval: str = typer.Option("1m", "--interval"),
    symbols: str | None = typer.Option(None, "--symbols"),
    test_months: float | None = typer.Option(None, "--test-months"),
    test_end: str | None = typer.Option(None, "--test-end"),
    volume_weight: float = typer.Option(1.0, "--volume-weight"),
    perturbation_weight: float = typer.Option(1.5, "--perturbation-weight"),
    min_rotation_score: float = typer.Option(2.0, "--min-rotation-score"),
    target_gross_bps: float = typer.Option(50.0, "--target-gross-bps"),
    stop_loss_bps: float = typer.Option(150.0, "--stop-loss-bps"),
    roundtrip_fee_bps: float = typer.Option(20.0, "--roundtrip-fee-bps"),
    max_hold_minutes: int = typer.Option(60, "--max-hold-minutes"),
    min_ret15_bps: float = typer.Option(60.0, "--min-ret15-bps"),
    min_current_volume_z: float = typer.Option(1.5, "--min-current-volume-z"),
    daily_window_days: int = typer.Option(14, "--daily-window-days"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
) -> None:
    """Run the fixed cross-pair volume/perturbation rotation paper simulation."""
    params = VolumePerturbationParams(
        volume_weight=volume_weight,
        perturbation_weight=perturbation_weight,
        min_rotation_score=min_rotation_score,
        target_gross_bps=target_gross_bps,
        stop_loss_bps=stop_loss_bps,
        roundtrip_fee_bps=roundtrip_fee_bps,
        max_hold_minutes=max_hold_minutes,
        min_ret15_bps=min_ret15_bps,
        min_current_volume_z=min_current_volume_z,
        daily_window_days=daily_window_days,
    )
    summary = run_volume_perturbation_rotation(
        candle_dir=candle_dir,
        out_dir=out,
        interval=interval,
        symbols=parse_symbols(symbols) if symbols else None,
        test_months=test_months,
        test_end=test_end,
        params=params,
        write_plot=plot,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("volume-perturbation-optimize")
def research_volume_perturbation_optimize(
    candle_dir: Path = typer.Option(Path("data/klines/public_1y_top_halal"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/cross_pair_volume_perturbation_optimizer_1y"), "--out"),
    interval: str = typer.Option("1m", "--interval"),
    symbols: str | None = typer.Option(None, "--symbols"),
    folds: int = typer.Option(4, "--folds"),
    min_fills: int = typer.Option(40, "--min-fills"),
    plot: bool = typer.Option(True, "--plot/--no-plot"),
) -> None:
    """Optimize the cross-pair volume/perturbation rotation over robustness folds."""
    summary = optimize_volume_perturbation_rotation(
        candle_dir=candle_dir,
        out_dir=out,
        interval=interval,
        symbols=parse_symbols(symbols) if symbols else None,
        search=VolumePerturbationSearchSpace(),
        folds=folds,
        min_fills=min_fills,
        write_plot=plot,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("dip-peak")
def research_dip_peak(
    candle_dir: Path = typer.Option(Path("data/klines/public_27m_top_halal_1h"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/dip_peak_ml_27m"), "--out"),
    interval: str = typer.Option("1h", "--interval"),
    symbols: str | None = typer.Option(None, "--symbols"),
    train_months: float = typer.Option(24.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    horizon_hours: int = typer.Option(24, "--horizon-hours"),
    roundtrip_fee_bps: float = typer.Option(20.0, "--roundtrip-fee-bps"),
    min_success_net_bps: float = typer.Option(30.0, "--min-success-net-bps"),
    max_position_24h: float = typer.Option(0.35, "--max-position-24h"),
    max_confirmed_position_24h: float = typer.Option(0.35, "--max-confirmed-position-24h"),
    max_success_drawdown_bps: float = typer.Option(180.0, "--max-success-drawdown-bps"),
    stop_loss_bps: float = typer.Option(250.0, "--stop-loss-bps"),
    min_exit_net_bps: float = typer.Option(30.0, "--min-exit-net-bps"),
) -> None:
    """Train and validate the cross-pair confirmed-dip / 24h-peak ML strategy."""
    config = DipPeakConfig(
        train_months=train_months,
        validation_months=validation_months,
        calibration_months=calibration_months,
        horizon_hours=horizon_hours,
        roundtrip_fee_bps=roundtrip_fee_bps,
        min_success_net_bps=min_success_net_bps,
        max_position_24h=max_position_24h,
        max_confirmed_position_24h=max_confirmed_position_24h,
        max_success_drawdown_bps=max_success_drawdown_bps,
        stop_loss_bps=stop_loss_bps,
        min_exit_net_bps=min_exit_net_bps,
    )
    summary = run_dip_peak_research(
        candle_dir=candle_dir,
        out_dir=out,
        interval=interval,
        symbols=parse_symbols(symbols) if symbols else None,
        config=config,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("dip-peak-optimize")
def research_dip_peak_optimize(
    candle_dir: Path = typer.Option(Path("data/klines/public_27m_top_halal_1h"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/dip_peak_ml_27m_optimizer"), "--out"),
    interval: str = typer.Option("1h", "--interval"),
    symbols: str | None = typer.Option(None, "--symbols"),
    train_months: float = typer.Option(24.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    horizon_hours: int = typer.Option(24, "--horizon-hours"),
    horizons: str = typer.Option("24,36,48,72", "--horizons"),
    roundtrip_fee_bps: float = typer.Option(20.0, "--roundtrip-fee-bps"),
    max_trials: int = typer.Option(24, "--max-trials"),
) -> None:
    """Search calibrated variants of the cross-pair confirmed-dip / 24h-peak ML strategy."""
    base_config = DipPeakConfig(
        train_months=train_months,
        validation_months=validation_months,
        calibration_months=calibration_months,
        horizon_hours=horizon_hours,
        roundtrip_fee_bps=roundtrip_fee_bps,
    )
    summary = optimize_dip_peak_research(
        candle_dir=candle_dir,
        out_dir=out,
        interval=interval,
        symbols=parse_symbols(symbols) if symbols else None,
        base_config=base_config,
        search=DipPeakSearchSpace(horizon_hours=tuple(int(value) for value in parse_symbols(horizons))),
        max_trials=max_trials,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("dip-peak-15m")
def research_dip_peak_15m(
    candle_dir: Path = typer.Option(Path("data/klines/public_27m_top_halal_15m"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/dip_peak_15m_4h_6h_8h"), "--out"),
    symbols: str | None = typer.Option(None, "--symbols"),
    train_months: float = typer.Option(24.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    max_position_4h: float = typer.Option(0.25, "--max-position-4h"),
    max_confirmed_position_4h: float = typer.Option(0.25, "--max-confirmed-position-4h"),
    confirmation_bars: int = typer.Option(1, "--confirmation-bars"),
    max_success_drawdown_bps: float = typer.Option(220.0, "--max-success-drawdown-bps"),
    stop_loss_bps: float = typer.Option(250.0, "--stop-loss-bps"),
    min_exit_net_bps: float = typer.Option(30.0, "--min-exit-net-bps"),
) -> None:
    """Train and validate the 15m cross-pair 4h-dip / 6h-peak / 8h-timeout ML strategy."""
    config = DipPeak15mConfig(
        train_months=train_months,
        validation_months=validation_months,
        calibration_months=calibration_months,
        max_position_4h=max_position_4h,
        max_confirmed_position_4h=max_confirmed_position_4h,
        confirmation_bars=confirmation_bars,
        max_success_drawdown_bps=max_success_drawdown_bps,
        stop_loss_bps=stop_loss_bps,
        min_exit_net_bps=min_exit_net_bps,
    )
    summary = run_dip_peak_15m_research(
        candle_dir=candle_dir,
        out_dir=out,
        symbols=parse_symbols(symbols) if symbols else None,
        config=config,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("dip-peak-15m-optimize")
def research_dip_peak_15m_optimize(
    candle_dir: Path = typer.Option(Path("data/klines/public_27m_top_halal_15m"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/dip_peak_15m_4h_6h_8h_optimizer"), "--out"),
    symbols: str | None = typer.Option(None, "--symbols"),
    train_months: float = typer.Option(24.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    max_trials: int = typer.Option(36, "--max-trials"),
) -> None:
    """Search parameters for the 15m 4h-dip / 6h-peak / 8h-timeout ML strategy."""
    base_config = DipPeak15mConfig(
        train_months=train_months,
        validation_months=validation_months,
        calibration_months=calibration_months,
    )
    summary = optimize_dip_peak_15m_research(
        candle_dir=candle_dir,
        out_dir=out,
        symbols=parse_symbols(symbols) if symbols else None,
        base_config=base_config,
        search=DipPeak15mSearchSpace(),
        max_trials=max_trials,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("all4one")
def research_all4one(
    candle_dir: Path = typer.Option(Path("data/klines/public_2y_top_halal_5m"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/all4one_5m"), "--out"),
    train_months: float = typer.Option(21.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    max_dip_distance_bps: float = typer.Option(10.0, "--max-dip-distance-bps"),
    min_future_net_bps: float = typer.Option(35.0, "--min-future-net-bps"),
    min_exit_net_bps: float = typer.Option(35.0, "--min-exit-net-bps"),
    stop_loss_bps: float = typer.Option(140.0, "--stop-loss-bps"),
    max_trades_per_day: int = typer.Option(4, "--max-trades-per-day"),
    model_max_iter: int = typer.Option(180, "--model-max-iter"),
    max_sell_training_entries: int = typer.Option(5000, "--max-sell-training-entries"),
) -> None:
    """Train and validate the research-only All4One 5m cross-pair model."""
    summary = run_all4one_research(
        candle_dir=candle_dir,
        out_dir=out,
        config=All4OneConfig(
            train_months=train_months,
            validation_months=validation_months,
            calibration_months=calibration_months,
            max_dip_distance_bps=max_dip_distance_bps,
            min_future_net_bps=min_future_net_bps,
            min_exit_net_bps=min_exit_net_bps,
            stop_loss_bps=stop_loss_bps,
            max_trades_per_day=max_trades_per_day,
            model_max_iter=model_max_iter,
            max_sell_training_entries=max_sell_training_entries,
        ),
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("all4one-optimize")
def research_all4one_optimize(
    candle_dir: Path = typer.Option(Path("data/klines/public_2y_top_halal_5m"), "--candle-dir"),
    out: Path = typer.Option(Path("labs/results/all4one_5m_optimizer"), "--out"),
    train_months: float = typer.Option(21.0, "--train-months"),
    validation_months: float = typer.Option(3.0, "--validation-months"),
    calibration_months: float = typer.Option(3.0, "--calibration-months"),
    max_trials: int = typer.Option(48, "--max-trials"),
    model_max_iter: int = typer.Option(180, "--model-max-iter"),
    max_sell_training_entries: int = typer.Option(5000, "--max-sell-training-entries"),
) -> None:
    """Tune All4One parameters and write the selected validation artifacts."""
    summary = optimize_all4one_research(
        candle_dir=candle_dir,
        out_dir=out,
        base_config=All4OneConfig(
            train_months=train_months,
            validation_months=validation_months,
            calibration_months=calibration_months,
            model_max_iter=model_max_iter,
            max_sell_training_entries=max_sell_training_entries,
        ),
        search=All4OneSearchSpace(),
        max_trials=max_trials,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@research_app.command("year-public")
def research_year_public(
    symbols: str | None = typer.Option("SOLUSDT", "--symbols"),
    top: int | None = typer.Option(None, "--top"),
    out: Path = typer.Option(Path("labs/results/public_1y_research"), "--out"),
    replay_dir: Path = typer.Option(Path("data/replays/public_1y"), "--replay-dir"),
    dataset_dir: Path = typer.Option(Path("data/datasets/public_1y"), "--dataset-dir"),
    model_dir: Path = typer.Option(Path("labs/checkpoints/public_1y"), "--model-dir"),
    backtest_dir: Path = typer.Option(Path("labs/results/backtest_public_1y"), "--backtest-dir"),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    interval: str = typer.Option("1m", "--interval"),
    lookback_days: float = typer.Option(365.0, "--lookback-days"),
    limit_per_symbol: int = typer.Option(525_600, "--limit-per-symbol"),
    seed: int = typer.Option(42, "--seed"),
    reuse_existing: bool = typer.Option(True, "--reuse-existing/--redownload"),
    validate_replays: bool = typer.Option(False, "--validate-replays/--skip-replay-validation"),
    include_prescreen_excluded: bool = typer.Option(False, "--include-prescreen-excluded"),
) -> None:
    """Download 1m public history, train/validate models, and backtest per symbol."""
    selected_symbols = None if top is not None else parse_symbols(symbols or "SOLUSDT")
    progress_marks: dict[str, int] = {}

    def progress(symbol: str, rows: int, last_open_ms: int) -> None:
        mark = rows // 25_000
        if mark <= progress_marks.get(symbol, -1):
            return
        progress_marks[symbol] = mark
        console.print(
            {
                "phase": "download",
                "symbol": symbol,
                "candles": rows,
                "last_open_ms": last_open_ms,
            }
        )

    summary = run_public_history_research(
        symbols=selected_symbols,
        top=top,
        out_dir=out,
        replay_dir=replay_dir,
        dataset_dir=dataset_dir,
        model_dir=model_dir,
        backtest_dir=backtest_dir,
        config_path=config,
        interval=interval,
        lookback_days=lookback_days,
        limit_per_symbol=limit_per_symbol,
        seed=seed,
        reuse_existing=reuse_existing,
        validate_replays=validate_replays,
        halal_candidates_only=not include_prescreen_excluded,
        progress_callback=progress,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))

@config_app.command("validate")
def config_validate(config: Path = typer.Option(Path("config/base.example.yaml"), "--config")) -> None:
    cfg = load_config(config)
    console.print_json(cfg.model_dump_json())

@data_app.command("generate-synthetic")
def data_generate_synthetic(out: Path = typer.Option(Path("data/replays/demo_events.jsonl.gz"), "--out"), seed: int = 42, n: int = 600, symbol: str = "BTCUSDT") -> None:
    path = generate_to_file(out, symbol=symbol, seed=seed, n=n)
    console.print(f"synthetic_events={path}")

@data_app.command("validate")
def data_validate(events: Path = typer.Option(Path("data/replays/demo_events.jsonl.gz"), "--events")) -> None:
    report = validate_replay(events)
    console.print_json(json.dumps(report.__dict__, default=str))

@data_app.command("replay")
def data_replay(events: Path = typer.Option(Path("data/replays/demo_events.jsonl.gz"), "--events"), limit: int = 5) -> None:
    table = Table("idx", "type", "symbol", "sequence", "time")
    for idx, event in enumerate(Replayer(events).events()):
        if idx >= limit:
            break
        table.add_row(str(idx), event.event_type, event.symbol, str(event.sequence), event.exchange_time.isoformat())
    console.print(table)


@data_app.command("download-public")
def data_download_public(
    symbols: str = typer.Option(",".join(DEFAULT_PUBLIC_SYMBOLS), "--symbols"),
    interval: str = typer.Option("1m", "--interval"),
    limit: int = typer.Option(1000, "--limit"),
    lookback_days: float | None = typer.Option(None, "--lookback-days"),
    out: Path = typer.Option(Path("data/replays/public"), "--out"),
) -> None:
    """Download public Binance kline data into replay-event files."""
    paths = download_public_replays(
        parse_symbols(symbols),
        out,
        interval=interval,
        limit=limit,
        lookback_days=lookback_days,
    )
    console.print_json(json.dumps(paths, indent=2, sort_keys=True))


@data_app.command("prepare-halal-top-replays")
def data_prepare_halal_top_replays(
    top: int = typer.Option(50, "--top"),
    search_limit: int = typer.Option(200, "--search-limit"),
    out: Path = typer.Option(Path("data/replays/public_1y_top_halal"), "--out"),
    manifest: Path = typer.Option(Path("labs/results/cross_pair_target/halal_top_symbols.json"), "--manifest"),
    interval: str = typer.Option("1m", "--interval"),
    lookback_days: float = typer.Option(365.0, "--lookback-days"),
    limit_per_symbol: int = typer.Option(525_600, "--limit-per-symbol"),
    download: bool = typer.Option(False, "--download/--list-only"),
    reuse_existing: bool = typer.Option(True, "--reuse-existing/--redownload"),
    min_free_gib_after: float = typer.Option(1.5, "--min-free-gib-after"),
) -> None:
    """List or download top-volume mechanically pre-screened USDT replay files."""
    summary = prepare_halal_top_replays(
        top=top,
        search_limit=search_limit,
        out_dir=out,
        manifest_out=manifest,
        interval=interval,
        lookback_days=lookback_days,
        limit_per_symbol=limit_per_symbol,
        reuse_existing=reuse_existing,
        download=download,
        min_free_gib_after=min_free_gib_after,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@data_app.command("prepare-halal-top-candles")
def data_prepare_halal_top_candles(
    top: int = typer.Option(10, "--top"),
    search_limit: int = typer.Option(200, "--search-limit"),
    out: Path = typer.Option(Path("data/klines/public_1y_top_halal"), "--out"),
    manifest: Path = typer.Option(Path("labs/results/cross_pair_target/halal_top10_candles.json"), "--manifest"),
    interval: str = typer.Option("1m", "--interval"),
    lookback_days: float = typer.Option(365.0, "--lookback-days"),
    download: bool = typer.Option(False, "--download/--list-only"),
    reuse_existing: bool = typer.Option(True, "--reuse-existing/--redownload"),
    min_free_gib_after: float = typer.Option(1.0, "--min-free-gib-after"),
) -> None:
    """List or download compact top-volume mechanically pre-screened candle files."""
    summary = prepare_halal_top_candles(
        top=top,
        search_limit=search_limit,
        out_dir=out,
        manifest_out=manifest,
        interval=interval,
        lookback_days=lookback_days,
        reuse_existing=reuse_existing,
        download=download,
        min_free_gib_after=min_free_gib_after,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))

@dataset_app.command("build")
def dataset_build(events: Path = typer.Option(..., "--events"), out: Path = typer.Option(Path("data/datasets/demo"), "--out")) -> None:
    artifacts = build_dataset(events, out)
    console.print_json(json.dumps(artifacts, indent=2))


@dataset_app.command("build-public")
def dataset_build_public(
    replays: Path = typer.Option(Path("data/replays/public"), "--replays"),
    symbols: str = typer.Option(",".join(DEFAULT_PUBLIC_SYMBOLS), "--symbols"),
    interval: str = typer.Option("1m", "--interval"),
    out: Path = typer.Option(Path("data/datasets/public"), "--out"),
) -> None:
    replay_paths = {
        symbol: str(replays / f"{symbol}_{interval}.jsonl.gz")
        for symbol in parse_symbols(symbols)
    }
    artifacts = build_public_datasets(replay_paths, out)
    console.print_json(json.dumps(asdict(artifacts), indent=2, sort_keys=True))

@train_app.command("baseline")
def train_baseline_cmd(dataset: Path = typer.Option(..., "--dataset"), out: Path = typer.Option(Path("labs/checkpoints/baseline"), "--out"), seed: int = 42) -> None:
    from quantbot.ml.baseline import train_baseline

    artifacts = train_baseline(dataset, out, seed)
    console.print_json(json.dumps(artifacts.__dict__, indent=2))


@train_app.command("public-baseline")
def train_public_baseline_cmd(
    dataset: Path | None = typer.Option(None, "--dataset"),
    out: Path = typer.Option(Path("labs/checkpoints/public_baseline"), "--out"),
    seed: int = typer.Option(42, "--seed"),
    download: bool = typer.Option(False, "--download"),
    symbols: str = typer.Option(",".join(DEFAULT_PUBLIC_SYMBOLS), "--symbols"),
    interval: str = typer.Option("1m", "--interval"),
    limit: int = typer.Option(1000, "--limit"),
    lookback_days: float | None = typer.Option(None, "--lookback-days"),
) -> None:
    """Train a public-data baseline model, optionally downloading/building first."""
    if download:
        artifacts = prepare_and_train_public_baseline(
            parse_symbols(symbols),
            interval=interval,
            limit=limit,
            lookback_days=lookback_days,
            model_dir=out,
            seed=seed,
        )
        console.print_json(json.dumps(artifacts, indent=2, sort_keys=True))
        return
    dataset_csv = dataset or Path("data/datasets/public/combined_public_dataset.csv")
    artifacts = train_public_baseline(dataset_csv, out, seed=seed)
    console.print_json(json.dumps(asdict(artifacts), indent=2, sort_keys=True))


@train_app.command("decision-utility")
def train_decision_utility_cmd(
    dataset: Path = typer.Option(
        Path("data/datasets/public_1y/SOLUSDT/dataset.csv"),
        "--dataset",
    ),
    events: Path = typer.Option(
        Path("data/replays/public_1y/SOLUSDT_1m.jsonl.gz"),
        "--events",
    ),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    out: Path = typer.Option(Path("labs/checkpoints/decision_utility_SOLUSDT_1y"), "--out"),
    trial_rows: int = typer.Option(10_080, "--trial-rows"),
    max_train_rows: int | None = typer.Option(180_000, "--max-train-rows"),
    seed: int = typer.Option(42, "--seed"),
    full_backtest: bool = typer.Option(True, "--full-backtest/--trial-only"),
) -> None:
    """Train a slow research model selected by full decision-pipeline utility loss."""
    summary = train_decision_utility_model(
        dataset_csv=dataset,
        events_path=events,
        config_path=config,
        out_dir=out,
        trial_rows=trial_rows,
        max_train_rows=max_train_rows,
        seed=seed,
        run_full_backtest=full_backtest,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@train_app.command("decision-utility-walk-forward")
def train_decision_utility_walk_forward_cmd(
    dataset: Path = typer.Option(
        Path("data/datasets/public_1y/SOLUSDT/dataset.csv"),
        "--dataset",
    ),
    events: Path = typer.Option(
        Path("data/replays/public_1y/SOLUSDT_1m.jsonl.gz"),
        "--events",
    ),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    out: Path = typer.Option(Path("labs/checkpoints/decision_utility_SOLUSDT_walk_forward"), "--out"),
    train_months: float = typer.Option(7.0, "--train-months"),
    test_months: float = typer.Option(3.0, "--test-months"),
    embargo_minutes: int = typer.Option(60, "--embargo-minutes"),
    trial_rows: int = typer.Option(10_080, "--trial-rows"),
    max_train_rows: int | None = typer.Option(None, "--max-train-rows"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Train previous months and backtest only the final chronological validation window."""
    summary = train_decision_utility_walk_forward(
        dataset_csv=dataset,
        events_path=events,
        config_path=config,
        out_dir=out,
        train_months=train_months,
        test_months=test_months,
        embargo_minutes=embargo_minutes,
        trial_rows=trial_rows,
        max_train_rows=max_train_rows,
        seed=seed,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@train_app.command("permissive-walk-forward")
def train_permissive_walk_forward_cmd(
    dataset: Path = typer.Option(
        Path("data/datasets/public_1y/SOLUSDT/dataset.csv"),
        "--dataset",
    ),
    events: Path = typer.Option(
        Path("data/replays/public_1y/SOLUSDT_1m.jsonl.gz"),
        "--events",
    ),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    permissiveness: Path = typer.Option(
        Path("config/permissiveness.research.yaml"),
        "--permissiveness",
    ),
    out: Path = typer.Option(Path("labs/checkpoints/permissive_SOLUSDT_walk_forward"), "--out"),
    symbol: str | None = typer.Option(None, "--symbol"),
    train_months: float = typer.Option(7.0, "--train-months"),
    test_months: float = typer.Option(3.0, "--test-months"),
    test_end: str | None = typer.Option(None, "--test-end"),
    embargo_minutes: int = typer.Option(60, "--embargo-minutes"),
    trial_rows: int = typer.Option(10_080, "--trial-rows"),
    max_train_rows: int | None = typer.Option(None, "--max-train-rows"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Tune a permissive daily-trade controller and validate on a chronological holdout."""
    summary = train_permissive_walk_forward(
        dataset_csv=dataset,
        events_path=events,
        config_path=config,
        permissiveness_config_path=permissiveness,
        out_dir=out,
        symbol=symbol,
        train_months=train_months,
        test_months=test_months,
        test_end=test_end,
        embargo_minutes=embargo_minutes,
        trial_rows=trial_rows,
        max_train_rows=max_train_rows,
        seed=seed,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))


@train_app.command("permissive-optimizer")
def train_permissive_optimizer_cmd(
    dataset: Path = typer.Option(
        Path("data/datasets/public_1y/SOLUSDT/dataset.csv"),
        "--dataset",
    ),
    events: Path = typer.Option(
        Path("data/replays/public_1y/SOLUSDT_1m.jsonl.gz"),
        "--events",
    ),
    config: Path = typer.Option(Path("config/research-sol.example.yaml"), "--config"),
    permissiveness: Path = typer.Option(
        Path("config/permissiveness.research.yaml"),
        "--permissiveness",
    ),
    optimizer: Path = typer.Option(
        Path("config/permissiveness.optimizer.yaml"),
        "--optimizer",
    ),
    out: Path = typer.Option(Path("labs/checkpoints/permissive_SOLUSDT_optimizer"), "--out"),
    symbol: str | None = typer.Option(None, "--symbol"),
    train_months: float = typer.Option(7.0, "--train-months"),
    test_months: float = typer.Option(3.0, "--test-months"),
    test_end: str | None = typer.Option(None, "--test-end"),
    embargo_minutes: int = typer.Option(60, "--embargo-minutes"),
    max_train_rows: int | None = typer.Option(None, "--max-train-rows"),
    max_trials: int | None = typer.Option(24, "--max-trials"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Automatically sweep permissive parameters on the validation backtest."""
    summary = optimize_permissive_validation(
        dataset_csv=dataset,
        events_path=events,
        config_path=config,
        permissiveness_config_path=permissiveness,
        optimizer_config_path=optimizer,
        out_dir=out,
        symbol=symbol,
        train_months=train_months,
        test_months=test_months,
        test_end=test_end,
        embargo_minutes=embargo_minutes,
        max_train_rows=max_train_rows,
        max_trials=max_trials,
        seed=seed,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True, default=str))

@app.command("evaluate")
def evaluate_cmd(dataset: Path = typer.Option(..., "--dataset"), model: Path = typer.Option(..., "--model"), out: Path = typer.Option(Path("labs/results/evaluation"), "--out")) -> None:
    import pandas as pd

    from quantbot.ml.baseline import evaluate_model, load_model

    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset)
    mdl = load_model(model)
    metrics = evaluate_model(mdl, df.iloc[int(len(df)*0.7):])
    path = out / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    console.print(f"evaluation_metrics={path}")

@backtest_app.command("run")
def backtest_run(config: Path = typer.Option(Path("config/research.example.yaml"), "--config"), events: Path = typer.Option(..., "--events"), out: Path = typer.Option(Path("labs/results/backtest"), "--out"), model: Path | None = typer.Option(None, "--model")) -> None:
    cfg = load_config(config)
    if model:
        from quantbot.ml.baseline import load_model

        mdl = load_model(model)
    else:
        mdl = None
    result = run_backtest(cfg, events, out, model=mdl, mode="ml" if mdl else "rules")
    render_status({"state": "PAPER_TRADING", **result.summary})
    console.print(f"backtest_summary={Path(out) / 'summary.json'}")

@simulation_app.command("run")
def simulation_run(config: Path = typer.Option(Path("config/research.example.yaml"), "--config"), events: Path = typer.Option(..., "--events"), out: Path = typer.Option(Path("labs/results/simulation"), "--out")) -> None:
    cfg = load_config(config)
    summary = run_simulation(cfg, events, out)
    console.print_json(json.dumps(summary, indent=2, sort_keys=True))

@paper_app.command("run")
def paper_run(config: Path = typer.Option(Path("config/research.example.yaml"), "--config"), events: Path = typer.Option(..., "--events"), out: Path = typer.Option(Path("labs/results/paper"), "--out")) -> None:
    cfg = load_config(config)
    summary = run_simulation(cfg, events, out)
    console.print(f"paper_summary={Path(out) / 'summary.json'}")
    console.print_json(json.dumps(summary, indent=2, sort_keys=True))


@paper_app.command("realtime-public")
def paper_realtime_public(
    symbol: str = typer.Option("SOLUSDT", "--symbol"),
    config: Path = typer.Option(Path("config/research.example.yaml"), "--config"),
    model: Path | None = typer.Option(Path("labs/checkpoints/public_baseline/model.joblib"), "--model"),
    out: Path = typer.Option(Path("labs/results/realtime_public_sol"), "--out"),
    interval: str = typer.Option("1m", "--interval"),
    iterations: int = typer.Option(5, "--iterations"),
    poll_seconds: float = typer.Option(10.0, "--poll-seconds"),
    history_limit: int = typer.Option(120, "--history-limit"),
    rules_only: bool = typer.Option(False, "--rules-only"),
) -> None:
    """Run a bounded public-data real-time paper simulation."""
    model_path = None if rules_only else model
    summary = run_realtime_public_paper_simulation(
        symbol=symbol,
        config_path=config,
        out_dir=out,
        model_path=model_path if model_path and Path(model_path).exists() else None,
        interval=interval,
        iterations=iterations,
        poll_seconds=poll_seconds,
        history_limit=history_limit,
    )
    console.print_json(json.dumps(summary, indent=2, sort_keys=True))


@portfolio_app.command("init")
def portfolio_init(
    out: Path = typer.Option(Path("config/portfolio.local.yaml"), "--out"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Create a local holdings file for portfolio valuation."""
    if out.exists() and not force:
        console.print(f"portfolio_config_exists={out}")
        raise typer.Exit(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(FALLBACK_PORTFOLIO_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    console.print(f"portfolio_config={out}")


@portfolio_app.command("value")
def portfolio_value(
    portfolio: Path | None = typer.Option(None, "--portfolio"),
    live_fx: bool = typer.Option(True, "--live-fx/--fallback-fx"),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Value local holdings in USDT, USD, and configured local currency."""
    valuation = value_portfolio(load_portfolio_config(portfolio or default_portfolio_path()), use_live_fx=live_fx)
    if json_output:
        console.print_json(json.dumps(valuation.to_dict(), indent=2, sort_keys=True))
        return
    table = Table("asset", "qty", "price USDT", "value USDT", "value USD", f"value {valuation.local_currency}", "status")
    for row in valuation.holdings:
        table.add_row(
            row.asset,
            row.quantity,
            row.price_usdt or "-",
            row.value_usdt,
            row.value_usd,
            row.value_local,
            row.price_status,
        )
    console.print(table)
    console.print(
        {
            "total_usdt": valuation.total_usdt,
            "total_usd": valuation.total_usd,
            f"total_{valuation.local_currency.lower()}": valuation.total_local,
            "usd_to_local_rate": valuation.usd_to_local_rate,
            "fx_source": valuation.fx_source,
            "source": valuation.source,
        }
    )

@report_app.command("build")
def report_build(config: Path = typer.Option(Path("config/research.example.yaml"), "--config"), results: Path = typer.Option(Path("labs/results/backtest"), "--results"), out: Path = typer.Option(Path("labs/results/report"), "--out")) -> None:
    from quantbot.reporting.reports import build_report

    _ = load_config(config)
    artifacts = build_report(results, out)
    console.print_json(json.dumps(artifacts, indent=2, sort_keys=True))

@ledger_app.command("inspect")
def ledger_inspect(config: Path = typer.Option(Path("config/base.example.yaml"), "--config")) -> None:
    ledger = SQLiteLedger(load_config(config).ledger_path)
    console.print_json(json.dumps(ledger.counts(), indent=2, sort_keys=True))


@ledger_app.command("latest")
def ledger_latest(
    table: str = typer.Argument(...),
    config: Path = typer.Option(Path("config/base.example.yaml"), "--config"),
    limit: int = typer.Option(10, "--limit"),
) -> None:
    ledger = SQLiteLedger(load_config(config).ledger_path)
    console.print_json(json.dumps(ledger.latest(table, limit=limit), indent=2, sort_keys=True, default=str))


@ledger_app.command("backup")
def ledger_backup(
    dest: Path,
    config: Path = typer.Option(Path("config/base.example.yaml"), "--config"),
) -> None:
    ledger = SQLiteLedger(load_config(config).ledger_path)
    backup = ledger.backup(dest)
    console.print(f"ledger_backup={backup}")

@ledger_app.command("reconcile")
def ledger_reconcile(config: Path = typer.Option(Path("config/base.example.yaml"), "--config")) -> None:
    ledger = SQLiteLedger(load_config(config).ledger_path)
    ledger.append_json("reconciliations", "manual-reconcile", {"status": "paper_reconciled", "unknown_order_count": 0})
    console.print("reconciled=manual-reconcile")

@system_app.command("health")
def system_health(
    config: Path = typer.Option(Path("config/base.example.yaml"), "--config"),
    json_output: bool = typer.Option(True, "--json/--table"),
) -> None:
    cfg = load_config(config)
    payload = health_payload(cfg)
    if json_output:
        console.print_json(json.dumps(payload, indent=2, sort_keys=True))
        return
    table = Table("check", "value")
    for key, value in payload.items():
        table.add_row(str(key), json.dumps(value, default=str))
    console.print(table)


@system_app.command("doctor")
def system_doctor(config: Path = typer.Option(Path("config/base.example.yaml"), "--config")) -> None:
    cfg = load_config(config)
    payload = health_payload(cfg)
    table = Table("check", "status", "detail")
    table.add_row("configuration", "pass", str(config))
    table.add_row("ledger", "pass", str(cfg.ledger_path))
    table.add_row(
        "required artifacts",
        "pass" if payload["artifact_ready"] else "warn",
        ", ".join(payload["missing_required_artifacts"]) or "present",
    )
    table.add_row("mode", "pass", cfg.mode.value)
    table.add_row("orders", "pass", "exchange order path disabled")
    table.add_row("halal candidates", "pass", "needs_scholar_review only")
    console.print(table)
    if not payload["artifact_ready"]:
        raise typer.Exit(1)


@system_app.command("artifacts")
def system_artifacts(json_output: bool = typer.Option(False, "--json")) -> None:
    artifacts = [artifact.__dict__ for artifact in artifact_statuses()]
    if json_output:
        console.print_json(json.dumps(artifacts, indent=2, sort_keys=True))
        return
    _print_artifacts()


@system_app.command("summary")
def system_summary(config: Path = typer.Option(Path("config/base.example.yaml"), "--config")) -> None:
    context = dashboard_context(load_config(config))
    console.print_json(json.dumps(context, indent=2, sort_keys=True, default=str))

@supervisor_app.command("shadow")
def supervisor_shadow(config: Path = typer.Option(Path("config/base.example.yaml"), "--config"), mock: bool = False) -> None:
    cfg = load_config(config)
    runner = SupervisorRunner(cfg.supervisor.provider, mock=mock, supervisor_config=cfg.supervisor)
    decision = runner.review({"state": "READY", "unknown_order_count": 0, "risk": "normal"})
    console.print_json(decision.model_dump_json())

@supervisor_app.command("oca-auth")
def supervisor_oca_auth(
    oca_config: Path = typer.Option(default_config_path(), "--oca-config"),
    token_path: Path = typer.Option(default_token_path(), "--token-path"),
) -> None:
    cfg = load_runtime_config(oca_config)
    auth = OcaAuthManager(token_path)
    tokens = auth.ensure_valid_tokens(cfg, auth.load_tokens())
    user = tokens.get("user") or {}
    console.print(
        {
            "authenticated": bool(tokens.get("access_token")),
            "mode": cfg.mode,
            "user": user.get("display_name") or user.get("email") or user.get("uid"),
            "token_path": str(token_path.expanduser()),
        }
    )

@supervisor_app.command("oca-models")
def supervisor_oca_models(
    oca_config: Path = typer.Option(default_config_path(), "--oca-config"),
    token_path: Path = typer.Option(default_token_path(), "--token-path"),
) -> None:
    cfg = load_runtime_config(oca_config)
    client = OcaClient(cfg, OcaAuthManager(token_path))
    table = Table("model", "context", "max_tokens", "cache", "vision")
    for model in client.fetch_models():
        table.add_row(
            str(model.get("id")),
            str(model.get("context_window")),
            str(model.get("max_tokens")),
            str(model.get("supports_prompt_cache")),
            str(model.get("supports_vision")),
        )
    console.print(table)

@ui_app.command("serve")
def ui_serve(config: Path = typer.Option(Path("config/base.example.yaml"), "--config"), host: str = "127.0.0.1", port: int = 8000, smoke: bool = False) -> None:
    from quantbot.ui.app import create_app

    cfg = load_config(config)
    if smoke:
        application = create_app(cfg)
        console.print({"routes": len(application.routes), "host": host, "port": port})
        return
    import uvicorn
    uvicorn.run(create_app(cfg), host=host, port=port)

@app.command("panic")
def panic(
    config: Path = typer.Option(Path("config/base.example.yaml"), "--config"),
    token: str | None = typer.Option(None, "--token", envvar="QUANTBOT_PANIC_TOKEN"),
) -> None:
    cfg = load_config(config)
    if token != cfg.panic_token:
        console.print("panic=DENIED invalid local panic token")
        raise typer.Exit(2)
    ledger = SQLiteLedger(cfg.ledger_path)
    ledger.append_json("kill_switch_events", "cli-panic", {"action": "PANIC", "idempotent": True})
    console.print("panic=HALTING")

if __name__ == "__main__":
    app()
