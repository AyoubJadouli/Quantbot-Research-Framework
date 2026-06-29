from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbot.adapters.sqlite.ledger import SQLiteLedger, TABLES
from quantbot.config.schema import AppConfig
from quantbot.portfolio.valuation import load_and_value_portfolio


RESULTS_ROOT = Path("labs/results")
ARTIFACTS: dict[str, Path] = {
    "backtest_summary": RESULTS_ROOT / "backtest/summary.json",
    "backtest_equity": RESULTS_ROOT / "backtest/equity.csv",
    "simulation_summary": RESULTS_ROOT / "simulation/summary.json",
    "evaluation_metrics": RESULTS_ROOT / "evaluation/metrics.json",
    "report_html": RESULTS_ROOT / "report/report.html",
    "report_summary": RESULTS_ROOT / "report/summary.json",
    "universe_summary": RESULTS_ROOT / "universe_scan/summary.json",
    "universe_candidates": RESULTS_ROOT / "universe_scan/halal_review_candidates.json",
    "universe_csv": RESULTS_ROOT / "universe_scan/sma_universe_scan.csv",
    "coverage": RESULTS_ROOT / "coverage.json",
    "public_dataset_manifest": Path("data/datasets/public/manifest.json"),
    "public_combined_dataset": Path("data/datasets/public/combined_public_dataset.csv"),
    "public_combined_model": Path("labs/checkpoints/public_baseline/model.joblib"),
    "public_sol_model": Path("labs/checkpoints/public_SOLUSDT/model.joblib"),
    "realtime_sol_summary": RESULTS_ROOT / "realtime_public_sol_asset_model/summary.json",
    "backtest_sol_2d_summary": RESULTS_ROOT / "backtest_sol_2d/summary.json",
    "backtest_sol_2d_equity": RESULTS_ROOT / "backtest_sol_2d/equity.csv",
    "report_sol_2d_html": RESULTS_ROOT / "report_sol_2d/report.html",
    "backtest_sol_2d_exploratory_summary": RESULTS_ROOT / "backtest_sol_2d_exploratory/summary.json",
    "report_sol_2d_exploratory_html": RESULTS_ROOT / "report_sol_2d_exploratory/report.html",
    "sweep_sol_2d_summary": RESULTS_ROOT / "sweep_sol_2d/summary.json",
    "optimizer_top100_summary": RESULTS_ROOT / "optimizer_public_top100/summary.json",
    "optimizer_top100_model": RESULTS_ROOT / "optimizer_public_top100/optimizer_model.json",
    "optimizer_top100_candidates": RESULTS_ROOT / "optimizer_public_top100/optimizer_candidates.csv",
    "public_1y_summary": RESULTS_ROOT / "public_1y_research/summary.json",
    "public_1y_ranked": RESULTS_ROOT / "public_1y_research/ranked_symbols.csv",
    "public_1y_sol_model": Path("labs/checkpoints/public_1y/SOLUSDT/model.joblib"),
    "public_1y_sol_backtest": RESULTS_ROOT / "backtest_public_1y/SOLUSDT/summary.json",
    "decision_utility_summary": Path("labs/checkpoints/decision_utility_SOLUSDT_1y/summary.json"),
    "decision_utility_model": Path("labs/checkpoints/decision_utility_SOLUSDT_1y/model.joblib"),
    "decision_utility_trials": Path("labs/checkpoints/decision_utility_SOLUSDT_1y/candidate_trials.csv"),
    "decision_utility_full_backtest": Path(
        "labs/checkpoints/decision_utility_SOLUSDT_1y/full_backtest/summary.json"
    ),
    "decision_utility_walk_forward_summary": Path(
        "labs/checkpoints/decision_utility_SOLUSDT_walk_forward/summary.json"
    ),
    "decision_utility_walk_forward_model": Path(
        "labs/checkpoints/decision_utility_SOLUSDT_walk_forward/model.joblib"
    ),
    "decision_utility_walk_forward_test": Path(
        "labs/checkpoints/decision_utility_SOLUSDT_walk_forward/test_backtest/summary.json"
    ),
    "permissive_walk_forward_summary": Path("labs/checkpoints/permissive_SOLUSDT_walk_forward/summary.json"),
    "permissive_walk_forward_model": Path("labs/checkpoints/permissive_SOLUSDT_walk_forward/model.joblib"),
    "permissive_walk_forward_test": Path(
        "labs/checkpoints/permissive_SOLUSDT_walk_forward/test_backtest/summary.json"
    ),
    "permissive_sol_aggressive_summary": Path(
        "labs/checkpoints/permissive_SOLUSDT_aggressive_walk_forward/summary.json"
    ),
    "permissive_btc_aggressive_summary": Path(
        "labs/checkpoints/permissive_BTCUSDT_aggressive_walk_forward/summary.json"
    ),
    "permissive_btc_mild_summary": Path("labs/checkpoints/permissive_BTCUSDT_walk_forward/summary.json"),
    "permissive_sol_prev_period_summary": Path(
        "labs/checkpoints/permissive_SOLUSDT_aggressive_prev_period/summary.json"
    ),
    "permissive_sol_optimizer_summary": Path("labs/checkpoints/permissive_SOLUSDT_optimizer/summary.json"),
    "permissive_sol_optimizer_trials": Path("labs/checkpoints/permissive_SOLUSDT_optimizer/optimizer_trials.csv"),
    "permissive_sol_optimizer_profile": Path("labs/checkpoints/permissive_SOLUSDT_optimizer/selected_profile.yaml"),
    "dynamic_trend_sol_summary": Path("labs/results/dynamic_trend_SOLUSDT_validation/summary.json"),
    "dynamic_trend_sol_trials": Path("labs/results/dynamic_trend_SOLUSDT_validation/dynamic_trend_trials.csv"),
    "cross_pair_target_summary": Path("labs/results/cross_pair_target_available/summary.json"),
    "cross_pair_target_trials": Path("labs/results/cross_pair_target_available/cross_pair_target_trials.csv"),
    "cross_pair_target_trades": Path("labs/results/cross_pair_target_available/selected_trades.json"),
    "cross_pair_top50_manifest": Path("labs/results/cross_pair_target/halal_top_symbols.json"),
    "cross_pair_top10_100d_summary": Path("labs/results/cross_pair_target_top10_100d/summary.json"),
    "cross_pair_top10_100d_trials": Path("labs/results/cross_pair_target_top10_100d/cross_pair_target_trials.csv"),
    "cross_pair_top10_100d_trades": Path("labs/results/cross_pair_target_top10_100d/selected_trades.json"),
    "cross_pair_top10_100d_manifest": Path("labs/results/cross_pair_target/halal_top10_candles_100d.json"),
    "cross_pair_volume_perturbation_notebook": Path("labs/notebooks/cross_pair_volume_perturbation_strategy.ipynb"),
    "cross_pair_volume_perturbation_summary": Path("labs/results/cross_pair_volume_perturbation/summary.json"),
    "cross_pair_volume_perturbation_trades": Path("labs/results/cross_pair_volume_perturbation/rotation_trades.csv"),
    "cross_pair_volume_perturbation_plot": Path("labs/results/cross_pair_volume_perturbation/rotation_trade_dots.png"),
    "cross_pair_volume_perturbation_1y_summary": Path("labs/results/cross_pair_volume_perturbation_1y/summary.json"),
    "cross_pair_volume_perturbation_1y_trades": Path("labs/results/cross_pair_volume_perturbation_1y/rotation_trades.csv"),
    "cross_pair_volume_perturbation_1y_plot": Path("labs/results/cross_pair_volume_perturbation_1y/rotation_trade_dots.png"),
    "cross_pair_volume_perturbation_optimizer_1y_summary": Path(
        "labs/results/cross_pair_volume_perturbation_optimizer_1y/summary.json"
    ),
    "cross_pair_volume_perturbation_optimizer_1y_trials": Path(
        "labs/results/cross_pair_volume_perturbation_optimizer_1y/optimizer_trials.csv"
    ),
    "cross_pair_volume_perturbation_optimizer_1y_trades": Path(
        "labs/results/cross_pair_volume_perturbation_optimizer_1y/selected_trades.csv"
    ),
    "cross_pair_volume_perturbation_optimizer_1y_plot": Path(
        "labs/results/cross_pair_volume_perturbation_optimizer_1y/selected_trade_dots.png"
    ),
    "cross_pair_top10_1y_manifest": Path("labs/results/cross_pair_target/halal_top10_candles_1y.json"),
    "dip_peak_15m_summary": Path("labs/results/dip_peak_15m_4h_6h_8h/summary.json"),
    "dip_peak_15m_predictions": Path("labs/results/dip_peak_15m_4h_6h_8h/validation_predictions.csv"),
    "dip_peak_15m_trades": Path("labs/results/dip_peak_15m_4h_6h_8h/validation_trades.csv"),
    "dip_peak_15m_plot": Path("labs/results/dip_peak_15m_4h_6h_8h/validation_trade_dots.svg"),
    "dip_peak_15m_optimizer_summary": Path("labs/results/dip_peak_15m_4h_6h_8h_optimizer/summary.json"),
    "dip_peak_15m_optimizer_trials": Path(
        "labs/results/dip_peak_15m_4h_6h_8h_optimizer/optimizer_trials.csv"
    ),
    "dip_peak_15m_optimizer_trades": Path(
        "labs/results/dip_peak_15m_4h_6h_8h_optimizer/selected/validation_trades.csv"
    ),
    "dip_peak_15m_optimizer_plot": Path(
        "labs/results/dip_peak_15m_4h_6h_8h_optimizer/selected/validation_trade_dots.svg"
    ),
    "dip_peak_15m_top10_27m_manifest": Path(
        "labs/results/dip_peak_15m_4h_6h_8h/halal_top10_candles_27m_15m.json"
    ),
    "all4one_summary": Path("labs/results/all4one_5m/summary.json"),
    "all4one_predictions": Path("labs/results/all4one_5m/validation_predictions.csv"),
    "all4one_trades": Path("labs/results/all4one_5m/validation_trades.csv"),
    "all4one_plot": Path("labs/results/all4one_5m/validation_close_dots.svg"),
    "all4one_random_15d_plot": Path("labs/results/all4one_5m/validation_random_15d_close_dots.svg"),
    "all4one_optimizer_summary": Path("labs/results/all4one_5m_optimizer/summary.json"),
    "all4one_optimizer_trials": Path("labs/results/all4one_5m_optimizer/optimizer_trials.csv"),
    "all4one_optimizer_trades": Path("labs/results/all4one_5m_optimizer/selected/validation_trades.csv"),
    "all4one_optimizer_plot": Path("labs/results/all4one_5m_optimizer/selected/validation_close_dots.svg"),
    "all4one_optimizer_random_15d_plot": Path(
        "labs/results/all4one_5m_optimizer/selected/validation_random_15d_close_dots.svg"
    ),
    "all4one_random_finetune_summary": Path("labs/results/all4one_5m_random_finetune/summary.json"),
    "all4one_random_finetune_trials": Path("labs/results/all4one_5m_random_finetune/random_finetune_trials.csv"),
    "all4one_random_finetune_trades": Path("labs/results/all4one_5m_random_finetune/validation_trades.csv"),
    "all4one_random_finetune_plot": Path("labs/results/all4one_5m_random_finetune/validation_close_dots.svg"),
    "all4one_local_refine_summary": Path("labs/results/all4one_5m_local_refine/summary.json"),
    "all4one_local_refine_trials": Path("labs/results/all4one_5m_local_refine/local_refine_trials.csv"),
    "all4one_local_refine_trades": Path("labs/results/all4one_5m_local_refine/validation_trades.csv"),
    "all4one_local_refine_plot": Path("labs/results/all4one_5m_local_refine/validation_close_dots.svg"),
    "all4one_indicators_summary": Path("labs/results/all4one_5m_indicators/summary.json"),
    "all4one_indicators_trades": Path("labs/results/all4one_5m_indicators/validation_trades.csv"),
    "all4one_indicators_plot": Path("labs/results/all4one_5m_indicators/validation_close_dots.svg"),
    "all4one_indicators_frozen_exec_summary": Path(
        "labs/results/all4one_5m_indicators_frozen_exec/summary.json"
    ),
    "all4one_indicators_refine_summary": Path("labs/results/all4one_5m_indicators_refine/summary.json"),
    "all4one_indicators_refine_trials": Path("labs/results/all4one_5m_indicators_refine/indicator_refine_trials.csv"),
    "all4one_indicators_refine_trades": Path("labs/results/all4one_5m_indicators_refine/validation_trades.csv"),
    "all4one_indicators_refine_plot": Path("labs/results/all4one_5m_indicators_refine/validation_close_dots.svg"),
    "all4one_historical_minloss_summary": Path("labs/results/all4one_5m_historical_minloss/summary.json"),
    "all4one_historical_minloss_trials": Path(
        "labs/results/all4one_5m_historical_minloss/historical_minloss_trials.csv"
    ),
    "all4one_historical_minloss_trades": Path("labs/results/all4one_5m_historical_minloss/validation_trades.csv"),
    "all4one_historical_minloss_plot": Path("labs/results/all4one_5m_historical_minloss/validation_close_dots.svg"),
    "all4one_buy_precision_summary": Path("labs/results/all4one_5m_buy_precision/summary.json"),
    "all4one_buy_precision_label_trials": Path(
        "labs/results/all4one_5m_buy_precision/buy_precision_label_trials.csv"
    ),
    "all4one_buy_precision_full_trials": Path(
        "labs/results/all4one_5m_buy_precision/buy_precision_full_trials.csv"
    ),
    "all4one_buy_precision_trades": Path(
        "labs/results/all4one_5m_buy_precision/selected/validation_trades.csv"
    ),
    "all4one_turn_offsets_summary": Path("labs/results/all4one_5m_turn_offsets/summary.json"),
    "all4one_turn_offsets_trials": Path("labs/results/all4one_5m_turn_offsets/turn_offset_trials.csv"),
    "all4one_turn_offsets_trades": Path(
        "labs/results/all4one_5m_turn_offsets/selected/validation_trades.csv"
    ),
    "all4one_turn_offsets_total_summary": Path(
        "labs/results/all4one_5m_turn_offsets/total_period/summary.json"
    ),
    "all4one_turn_offsets_total_trades": Path(
        "labs/results/all4one_5m_turn_offsets/total_period/total_period_trades.csv"
    ),
    "all4one_turn_offsets_winloss_summary": Path(
        "labs/results/all4one_5m_turn_offsets_winloss/summary.json"
    ),
    "all4one_turn_offsets_winloss_trials": Path(
        "labs/results/all4one_5m_turn_offsets_winloss/turn_offset_winloss_trials.csv"
    ),
    "all4one_turn_offsets_winloss_trades": Path(
        "labs/results/all4one_5m_turn_offsets_winloss/selected/validation_trades.csv"
    ),
    "all4one_turn_offsets_winloss_total_summary": Path(
        "labs/results/all4one_5m_turn_offsets_winloss/total_period/summary.json"
    ),
    "all4one_turn_offsets_winloss_total_trades": Path(
        "labs/results/all4one_5m_turn_offsets_winloss/total_period/total_period_trades.csv"
    ),
    "all4one_walkforward_frozen_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frozen_champion/summary.json"
    ),
    "all4one_walkforward_frozen_folds": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frozen_champion/fold_summary.csv"
    ),
    "all4one_walkforward_frozen_trades": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frozen_champion/all_trades.csv"
    ),
    "all4one_sl_acceptance_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/summary.json"
    ),
    "all4one_sl_acceptance_candidates": Path(
        "labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/candidate_trades.csv"
    ),
    "all4one_sl_acceptance_results": Path(
        "labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/sl_acceptance_fold_results.csv"
    ),
    "all4one_sl_acceptance_trades": Path(
        "labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_v1/accepted_trades.csv"
    ),
    "all4one_sl_acceptance_hgb_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/sl_acceptance_hgb_v1/summary.json"
    ),
    "all4one_tcn_acceptance_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/summary.json"
    ),
    "all4one_tcn_acceptance_results": Path(
        "labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/tcn_acceptance_fold_results.csv"
    ),
    "all4one_tcn_acceptance_candidates": Path(
        "labs/results/all4one_walkforward_sl_supervisor/tcn_acceptance_lookback12/sequence_candidate_trades.csv"
    ),
    "all4one_turn_focus_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frozen_turn_focus/summary.json"
    ),
    "all4one_cnn_lstm_turn_focus_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_v1/summary.json"
    ),
    "all4one_cnn_lstm_turn_focus_results": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_v1/cnn_lstm_fold_results.csv"
    ),
    "all4one_cnn_lstm_turn_focus_best_45m_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/summary.json"
    ),
    "all4one_cnn_lstm_turn_focus_sweep": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_lookback_sweep.csv"
    ),
    "all4one_cnn_lstm_turn_focus_sweep_json": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_lookback_sweep.json"
    ),
    "all4one_cnn_lstm_turn_focus_45m_parameter_sweep": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_45m_parameter_sweep.csv"
    ),
    "all4one_cnn_lstm_45m_pipeline_notebook": Path(
        "labs/notebooks/all4one_cnn_lstm_45m_research_pipeline.ipynb"
    ),
    "all4one_cnn_lstm_45m_visual_notebook": Path(
        "labs/notebooks/all4one_cnn_lstm_45m_visual_audit.ipynb"
    ),
    "all4one_cnn_lstm_45m_visual_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_lstm_turn_focus_l09/notebook_visuals/all10_pairs_fold3_trade_dots.png"
    ),
    "all4one_cnn_failure_best_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/summary.json"
    ),
    "all4one_cnn_failure_best_trades": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/accepted_trades.csv"
    ),
    "all4one_cnn_failure_frontier": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_threshold_frontier.csv"
    ),
    "all4one_two_stage_failure_experiment_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/two_stage_failure_experiment_summary.csv"
    ),
    "all4one_cnn_failure_best_fold2_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold2_trade_dots.png"
    ),
    "all4one_cnn_failure_best_fold3_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_validation_best_min60/plots/all10_pairs_fold3_trade_dots.png"
    ),
    "all4one_high_winrate_frontier": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_frontier.csv"
    ),
    "all4one_high_winrate_model_benchmark_frontier": Path(
        "labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_benchmark/high_winrate_frontier_by_model.csv"
    ),
    "all4one_high_winrate_86_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_86/summary.json"
    ),
    "all4one_high_winrate_86_fold3_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/high_winrate_model_86/plots/all10_pairs_fold3_trade_dots.png"
    ),
    "all4one_high_winrate_practical_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/summary.json"
    ),
    "all4one_high_winrate_practical_fold2_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold2_trade_dots.png"
    ),
    "all4one_high_winrate_practical_fold3_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/cnn_failure_high_winrate_70/plots/all10_pairs_fold3_trade_dots.png"
    ),
    "all4one_frequent_timestamp_summary": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/summary.json"
    ),
    "all4one_frequent_timestamp_trials": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/top_trials.csv"
    ),
    "all4one_frequent_timestamp_trades": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/selected_trades.csv"
    ),
    "all4one_frequent_timestamp_fold1_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/plots/all10_pairs_fold1_trade_dots.png"
    ),
    "all4one_frequent_timestamp_fold2_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/plots/all10_pairs_fold2_trade_dots.png"
    ),
    "all4one_frequent_timestamp_fold3_plot": Path(
        "labs/results/all4one_walkforward_sl_supervisor/frequent_timestamp_strategy_min480_strict_lite/plots/all10_pairs_fold3_trade_dots.png"
    ),
    "backtested_strategy_period_visualizer_notebook": Path(
        "labs/notebooks/backtested_strategy_period_visualizer.ipynb"
    ),
    "backtested_strategy_period_summary": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/period_summary.csv"
    ),
    "backtested_strategy_symbol_breakdown": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/symbol_breakdown.csv"
    ),
    "backtested_strategy_fold2_trade_dots": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/fold2_validation_trade_dots.png"
    ),
    "backtested_strategy_fold3_trade_dots": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/fold3_validation_trade_dots.png"
    ),
    "backtested_strategy_fold2_equity": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/fold2_validation_equity.png"
    ),
    "backtested_strategy_fold3_equity": Path(
        "labs/results/strategy_period_visuals/cnn_failure_high_winrate_70/fold3_validation_equity.png"
    ),
    "strategy_results_conclusion": Path("docs/research/strategy-results-conclusion.md"),
    "all4one_top10_2y_manifest": Path("labs/results/all4one_5m/halal_top10_candles_2y_5m.json"),
}


@dataclass(frozen=True)
class ArtifactStatus:
    key: str
    path: str
    exists: bool
    size_bytes: int
    updated_at: str | None


def read_json(path: str | Path, default: Any) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def artifact_statuses() -> list[ArtifactStatus]:
    rows: list[ArtifactStatus] = []
    for key, path in ARTIFACTS.items():
        if path.exists():
            stat = path.stat()
            updated_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            rows.append(
                ArtifactStatus(
                    key=key,
                    path=str(path),
                    exists=True,
                    size_bytes=stat.st_size,
                    updated_at=updated_at,
                )
            )
        else:
            rows.append(
                ArtifactStatus(
                    key=key,
                    path=str(path),
                    exists=False,
                    size_bytes=0,
                    updated_at=None,
                )
            )
    return rows


def universe_candidates(limit: int = 25) -> list[dict[str, Any]]:
    raw = read_json(ARTIFACTS["universe_candidates"], [])
    if not isinstance(raw, list):
        return []
    rows = [row for row in raw if isinstance(row, dict)]
    return rows[: max(limit, 0)]


def _latest_ledger(config: AppConfig, table: str, limit: int = 10) -> list[dict[str, Any]]:
    if table not in TABLES:
        return []
    ledger = SQLiteLedger(config.ledger_path)
    return ledger.latest(table, limit=limit)


def ledger_counts(config: AppConfig) -> dict[str, int]:
    return SQLiteLedger(config.ledger_path).counts()


def dashboard_context(config: AppConfig) -> dict[str, Any]:
    counts = ledger_counts(config)
    backtest = read_json(ARTIFACTS["backtest_summary"], {})
    simulation = read_json(ARTIFACTS["simulation_summary"], {})
    evaluation = read_json(ARTIFACTS["evaluation_metrics"], {})
    universe = read_json(ARTIFACTS["universe_summary"], {})
    report = read_json(ARTIFACTS["report_summary"], {})
    artifacts = artifact_statuses()
    candidates = universe_candidates(limit=20)
    try:
        portfolio = load_and_value_portfolio().to_dict()
    except (OSError, ValueError):
        portfolio = {
            "total_usdt": "0",
            "total_usd": "0",
            "total_local": "0",
            "local_currency": "MAD",
            "usd_to_local_rate": "0",
            "fx_source": "unavailable",
            "holdings": [],
            "note": "Portfolio config unavailable.",
        }
    safety_state = "READY"
    if counts.get("kill_switch_events", 0) > 0:
        safety_state = "HALTING"
    return {
        "app": {
            "mode": config.mode.value,
            "fidelity": config.fidelity,
            "symbol": config.symbol,
            "policy_mode": config.sharia.policy_mode,
            "supervisor_provider": config.supervisor.provider,
            "ledger_path": str(config.ledger_path),
        },
        "safety": {
            "state": safety_state,
            "default_action": "NO_TRADE",
            "exchange_orders": "disabled",
            "candidate_status": "needs_scholar_review",
        },
        "backtest": backtest,
        "simulation": simulation,
        "evaluation": evaluation,
        "universe": universe,
        "report": report,
        "ledger_counts": counts,
        "recent_kill_switch_events": _latest_ledger(config, "kill_switch_events", limit=5),
        "artifacts": [artifact.__dict__ for artifact in artifacts],
        "candidates": candidates,
        "portfolio": portfolio,
    }


def health_payload(config: AppConfig) -> dict[str, Any]:
    context = dashboard_context(config)
    missing_required = [
        item["key"]
        for item in context["artifacts"]
        if item["key"] in {"backtest_summary", "simulation_summary", "universe_summary"}
        and not item["exists"]
    ]
    return {
        "live": True,
        "ready": True,
        "artifact_ready": not missing_required,
        "state": context["safety"]["state"],
        "mode": config.mode.value,
        "fidelity": config.fidelity,
        "missing_required_artifacts": missing_required,
        "ledger_counts": context["ledger_counts"],
    }
