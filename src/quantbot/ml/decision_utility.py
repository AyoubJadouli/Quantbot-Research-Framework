from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from quantbot.adapters.replay.recorder import read_events, write_events
from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.config.schema import AppConfig, CostConfig, MLConfig, RiskConfig, StrategyConfig
from quantbot.data.features import ENHANCED_FEATURE_COLUMNS, add_enhanced_indicators, feature_schema_hash


@dataclass(frozen=True)
class DecisionModelCandidate:
    name: str
    estimator: str
    threshold: float
    params: dict[str, Any]


class DecisionUtilityModel:
    def __init__(self, estimator: Any, feature_columns: list[str]) -> None:
        self.estimator = estimator
        self.feature_columns = feature_columns

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        if set(self.feature_columns).issubset(frame.columns):
            enriched = frame
        else:
            enriched = add_enhanced_indicators(frame)
        missing = [column for column in self.feature_columns if column not in enriched.columns]
        if missing:
            raise ValueError(f"feature schema mismatch missing={missing}")
        features = enriched[self.feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return np.asarray(self.estimator.predict_proba(features)[:, 1])


@dataclass(frozen=True)
class PermissivenessPolicy:
    target_min_daily_fills: int = 2
    default_threshold: float = 0.55
    min_threshold: float = 0.20
    max_threshold: float = 0.95
    threshold_buffer: float = 0.02
    underfill_penalty: float = 8.0
    loss_penalty_multiplier: float = 4.0
    drawdown_penalty_multiplier: float = 1.0
    turnover_penalty_multiplier: float = 0.003


class PermissiveDecisionUtilityModel:
    def __init__(self, base_model: DecisionUtilityModel, policy: PermissivenessPolicy) -> None:
        self.base_model = base_model
        self.policy = policy
        self.feature_columns = base_model.feature_columns

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        return self.base_model.predict_frame(frame)

    def threshold_frame(self, frame: pd.DataFrame, probabilities: np.ndarray | None = None) -> np.ndarray:
        probs = np.asarray(probabilities if probabilities is not None else self.predict_frame(frame))
        if len(probs) == 0:
            return probs
        thresholds = np.full(len(probs), self.policy.default_threshold, dtype=float)
        timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
        for _, indexes in pd.Series(range(len(probs)), index=timestamps.dt.date).groupby(level=0):
            idx = indexes.to_numpy(dtype=int)
            day_probs = probs[idx]
            if len(day_probs) == 0:
                continue
            target = max(1, min(self.policy.target_min_daily_fills, len(day_probs)))
            kth = np.sort(day_probs)[-target]
            threshold = min(self.policy.default_threshold, float(kth) - self.policy.threshold_buffer)
            threshold = max(self.policy.min_threshold, min(self.policy.max_threshold, threshold))
            thresholds[idx] = threshold
        return thresholds


def default_decision_candidates() -> list[DecisionModelCandidate]:
    return [
        DecisionModelCandidate(
            "hgb_depth3_t55",
            "hist_gradient_boosting",
            0.55,
            {"max_iter": 80, "learning_rate": 0.06, "max_leaf_nodes": 31, "l2_regularization": 0.01},
        ),
        DecisionModelCandidate(
            "hgb_depth3_t65",
            "hist_gradient_boosting",
            0.65,
            {"max_iter": 80, "learning_rate": 0.06, "max_leaf_nodes": 31, "l2_regularization": 0.01},
        ),
        DecisionModelCandidate(
            "hgb_depth3_t75",
            "hist_gradient_boosting",
            0.75,
            {"max_iter": 80, "learning_rate": 0.06, "max_leaf_nodes": 31, "l2_regularization": 0.01},
        ),
        DecisionModelCandidate(
            "hgb_depth3_t95",
            "hist_gradient_boosting",
            0.95,
            {"max_iter": 80, "learning_rate": 0.06, "max_leaf_nodes": 31, "l2_regularization": 0.01},
        ),
        DecisionModelCandidate(
            "logistic_t55",
            "logistic",
            0.55,
            {"max_iter": 1000},
        ),
    ]


def decision_pipeline_loss(summary: dict[str, Any]) -> float:
    """Lower is better; penalizes losses and risk from the actual paper pipeline."""
    total_return = float(summary.get("total_return_bps", 0.0))
    drawdown = float(summary.get("max_drawdown_bps", 0.0))
    turnover = float(summary.get("turnover_quote", 0.0))
    unknown = int(summary.get("unknown_status_count", 0))
    rejected = int(summary.get("rejected_order_count", 0))
    fills = int(summary.get("fills", 0))
    loss_penalty = max(0.0, -total_return) * 3.0
    return (
        -total_return
        + 1.0 * drawdown
        + loss_penalty
        + 0.005 * turnover
        + 1000.0 * unknown
        + 250.0 * rejected
    )


def _daily_underfill(result, target_min_daily_fills: int) -> dict[str, Any]:
    if not result.equity:
        return {"days": 0, "underfill_total": 0, "daily_orders": {}}
    equity_dates = pd.to_datetime(
        [row["timestamp"] for row in result.equity],
        utc=True,
        errors="coerce",
    ).date
    order_dates = pd.to_datetime(
        [row["timestamp"] for row in result.orders],
        utc=True,
        errors="coerce",
    ).date
    daily_orders = {str(day): 0 for day in sorted(set(equity_dates))}
    for day in order_dates:
        if pd.isna(day):
            continue
        daily_orders[str(day)] = daily_orders.get(str(day), 0) + 1
    underfill = sum(max(0, target_min_daily_fills - count) for count in daily_orders.values())
    return {"days": len(daily_orders), "underfill_total": int(underfill), "daily_orders": daily_orders}


def permissive_pipeline_loss(summary: dict[str, Any], result, policy: PermissivenessPolicy) -> float:
    total_return = float(summary.get("total_return_bps", 0.0))
    drawdown = float(summary.get("max_drawdown_bps", 0.0))
    turnover = float(summary.get("turnover_quote", 0.0))
    unknown = int(summary.get("unknown_status_count", 0))
    rejected = int(summary.get("rejected_order_count", 0))
    daily = _daily_underfill(result, policy.target_min_daily_fills)
    loss_penalty = max(0.0, -total_return) * policy.loss_penalty_multiplier
    return (
        -total_return
        + policy.drawdown_penalty_multiplier * drawdown
        + loss_penalty
        + policy.turnover_penalty_multiplier * turnover
        + policy.underfill_penalty * float(daily["underfill_total"])
        + 1000.0 * unknown
        + 250.0 * rejected
    )


def _candidate_is_better(
    *,
    loss: float,
    candidate: DecisionModelCandidate,
    summary: dict[str, Any],
    best: tuple[float, DecisionModelCandidate, DecisionUtilityModel, dict[str, Any]] | None,
) -> bool:
    if best is None:
        return True
    best_loss, best_candidate, _, best_summary = best
    if loss < best_loss - 1e-9:
        return True
    if abs(loss - best_loss) > 1e-9:
        return False
    fills = int(summary.get("fills", 0))
    best_fills = int(best_summary.get("fills", 0))
    if fills != best_fills:
        return fills < best_fills
    turnover = float(summary.get("turnover_quote", 0.0))
    best_turnover = float(best_summary.get("turnover_quote", 0.0))
    if abs(turnover - best_turnover) > 1e-9:
        return turnover < best_turnover
    return candidate.threshold > best_candidate.threshold


def _dataset_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _frame_hash(frame: pd.DataFrame) -> str:
    values = pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    return sha256(values).hexdigest()


def load_permissiveness_config(path: str | Path) -> tuple[PermissivenessPolicy, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("permissiveness config must be a mapping")
    policy_raw = raw.get("permissiveness", {})
    if not isinstance(policy_raw, dict):
        raise ValueError("permissiveness section must be a mapping")
    return PermissivenessPolicy(**policy_raw), raw


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _default_optimizer_profiles() -> list[dict[str, Any]]:
    return [
        {
            "name": "controlled_two_daily",
            "permissiveness": {
                "target_min_daily_fills": 2,
                "default_threshold": 0.45,
                "min_threshold": 0.12,
                "max_threshold": 0.95,
                "threshold_buffer": 0.03,
                "underfill_penalty": 8.0,
                "loss_penalty_multiplier": 6.0,
                "drawdown_penalty_multiplier": 1.0,
                "turnover_penalty_multiplier": 0.002,
            },
            "strategy": {
                "momentum_threshold_bps": "0.5",
                "exit_momentum_bps": "-30",
                "max_relative_spread_bps": "100",
                "min_dollar_volume": "10",
                "max_volatility_bps": "1000",
                "order_notional": "5",
            },
            "risk": {
                "min_expected_net_edge_bps": "-45",
                "max_order_notional": "5",
                "max_position_value": "75",
                "max_turnover_quote": "16000",
                "experiment_order_budget": 1200,
            },
        },
        {
            "name": "fast_exit_two_daily",
            "permissiveness": {
                "target_min_daily_fills": 2,
                "default_threshold": 0.35,
                "min_threshold": 0.05,
                "max_threshold": 0.90,
                "threshold_buffer": 0.05,
                "underfill_penalty": 12.0,
                "loss_penalty_multiplier": 7.0,
                "drawdown_penalty_multiplier": 1.25,
                "turnover_penalty_multiplier": 0.001,
            },
            "strategy": {
                "momentum_threshold_bps": "0.1",
                "exit_momentum_bps": "5",
                "max_relative_spread_bps": "150",
                "min_dollar_volume": "1",
                "max_volatility_bps": "1500",
                "order_notional": "5",
            },
            "risk": {
                "min_expected_net_edge_bps": "-100",
                "max_order_notional": "5",
                "max_position_value": "75",
                "max_turnover_quote": "25000",
                "experiment_order_budget": 2000,
                "max_consecutive_losses": 1000,
            },
        },
        {
            "name": "tight_cost_three_daily",
            "permissiveness": {
                "target_min_daily_fills": 3,
                "default_threshold": 0.50,
                "min_threshold": 0.18,
                "max_threshold": 0.95,
                "threshold_buffer": 0.02,
                "underfill_penalty": 10.0,
                "loss_penalty_multiplier": 7.0,
                "drawdown_penalty_multiplier": 1.5,
                "turnover_penalty_multiplier": 0.003,
            },
            "strategy": {
                "momentum_threshold_bps": "1.0",
                "exit_momentum_bps": "-10",
                "max_relative_spread_bps": "80",
                "min_dollar_volume": "25",
                "max_volatility_bps": "800",
                "order_notional": "5",
            },
            "risk": {
                "min_expected_net_edge_bps": "-30",
                "max_order_notional": "5",
                "max_position_value": "50",
                "max_turnover_quote": "12000",
                "experiment_order_budget": 1000,
            },
        },
        {
            "name": "trend_follow_two_daily",
            "permissiveness": {
                "target_min_daily_fills": 2,
                "default_threshold": 0.60,
                "min_threshold": 0.20,
                "max_threshold": 0.98,
                "threshold_buffer": 0.01,
                "underfill_penalty": 7.0,
                "loss_penalty_multiplier": 6.0,
                "drawdown_penalty_multiplier": 1.0,
                "turnover_penalty_multiplier": 0.002,
            },
            "strategy": {
                "momentum_threshold_bps": "4.0",
                "exit_momentum_bps": "-5",
                "max_relative_spread_bps": "100",
                "min_dollar_volume": "25",
                "max_volatility_bps": "1200",
                "order_notional": "10",
            },
            "risk": {
                "min_expected_net_edge_bps": "-20",
                "max_order_notional": "10",
                "max_position_value": "100",
                "max_turnover_quote": "15000",
                "experiment_order_budget": 1000,
            },
        },
    ]


def load_permissive_optimizer_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {"profiles": _default_optimizer_profiles()}
    target = Path(path)
    if not target.exists():
        return {"profiles": _default_optimizer_profiles()}
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("optimizer config must be a mapping")
    if "profiles" not in raw:
        raw["profiles"] = _default_optimizer_profiles()
    if not isinstance(raw["profiles"], list):
        raise ValueError("optimizer profiles must be a list")
    return raw


def _profile_name(profile: dict[str, Any], index: int) -> str:
    raw = str(profile.get("name") or f"profile_{index}")
    safe = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in raw)
    return safe[:64] or f"profile_{index}"


def _profile_payload(profile: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in profile.items() if key not in {"name", "description"}}


def permissive_validation_loss(summary: dict[str, Any], result, policy: PermissivenessPolicy) -> float:
    """Validation objective for permissive search; lower is better."""
    return permissive_pipeline_loss(summary, result, policy)


def _merge_model(model_cls, current, overrides: dict[str, Any]):
    payload = current.model_dump()
    payload.update(overrides)
    return model_cls.model_validate(payload)


def _apply_research_overrides(
    config: AppConfig,
    raw: dict[str, Any],
    *,
    symbol: str | None = None,
) -> AppConfig:
    updates: dict[str, Any] = {}
    if symbol:
        symbol = symbol.upper()
        updates["symbol"] = symbol
        updates["base_asset"] = symbol.removesuffix("USDT")
        updates["quote_asset"] = "USDT"
    if isinstance(raw.get("strategy"), dict):
        updates["strategy"] = _merge_model(StrategyConfig, config.strategy, raw["strategy"])
    if isinstance(raw.get("risk"), dict):
        updates["risk"] = _merge_model(RiskConfig, config.risk, raw["risk"])
    if isinstance(raw.get("cost"), dict):
        updates["cost"] = _merge_model(CostConfig, config.cost, raw["cost"])
    if isinstance(raw.get("ml"), dict):
        updates["ml"] = _merge_model(MLConfig, config.ml, raw["ml"])
    return config.model_copy(update=updates)


def _load_training_frame(dataset_csv: str | Path, max_train_rows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(dataset_csv)
    if "meta_label" not in df.columns:
        raise ValueError("dataset missing meta_label")
    df = add_enhanced_indicators(df)
    split = max(10, int(len(df) * 0.7))
    train = df.iloc[:split].copy()
    if max_train_rows is not None and len(train) > max_train_rows:
        train = train.iloc[-max_train_rows:].copy()
    return train


def _make_estimator(candidate: DecisionModelCandidate, seed: int) -> Any:
    params = dict(candidate.params)
    if candidate.estimator == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=seed, **params)
    if candidate.estimator == "logistic":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(random_state=seed, class_weight="balanced", **params),
                ),
            ]
        )
    raise ValueError(f"unsupported estimator={candidate.estimator}")


def _fit_candidate(candidate: DecisionModelCandidate, train: pd.DataFrame, seed: int) -> DecisionUtilityModel:
    y = train["meta_label"].astype(int)
    fit_train = train.copy()
    if y.nunique() < 2:
        fit_train.loc[fit_train.index[::2], "meta_label"] = 1
        y = fit_train["meta_label"].astype(int)
    x = fit_train[ENHANCED_FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    estimator = _make_estimator(candidate, seed)
    if candidate.estimator == "hist_gradient_boosting":
        weights = compute_sample_weight(class_weight="balanced", y=y)
        estimator.fit(x, y, sample_weight=weights)
    else:
        estimator.fit(x, y)
    return DecisionUtilityModel(estimator, ENHANCED_FEATURE_COLUMNS)


def _tail_replay(events_path: str | Path, out_path: str | Path, candle_rows: int) -> Path:
    events = read_events(events_path)
    selected = events[-max(candle_rows, 1) * 3 :]
    return write_events(out_path, selected)


def _slice_replay(
    events_path: str | Path,
    out_path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Path:
    events = [
        event
        for event in read_events(events_path)
        if start.to_pydatetime() <= event.exchange_time < end.to_pydatetime()
    ]
    if not events:
        raise ValueError(f"empty replay slice start={start} end={end}")
    return write_events(out_path, events)


def _tail_replay_before(
    events_path: str | Path,
    out_path: str | Path,
    end: pd.Timestamp,
    candle_rows: int,
) -> Path:
    events = [
        event
        for event in read_events(events_path)
        if event.exchange_time < end.to_pydatetime()
    ]
    selected = events[-max(candle_rows, 1) * 3 :]
    if not selected:
        raise ValueError(f"empty tail replay before end={end}")
    return write_events(out_path, selected)


def _config_with_threshold(config_path: str | Path, threshold: float):
    cfg = load_config(config_path)
    return cfg.model_copy(update={"ml": cfg.ml.model_copy(update={"abstention_probability": threshold})})


def train_decision_utility_model(
    *,
    dataset_csv: str | Path,
    events_path: str | Path,
    config_path: str | Path,
    out_dir: str | Path = Path("labs/checkpoints/decision_utility"),
    trial_rows: int = 10_080,
    max_train_rows: int | None = 180_000,
    seed: int = 42,
    run_full_backtest: bool = True,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trial_replay = _tail_replay(events_path, out / "trial_tail_replay.jsonl.gz", trial_rows)
    train = _load_training_frame(dataset_csv, max_train_rows=max_train_rows)
    candidate_rows: list[dict[str, Any]] = []
    best: tuple[float, DecisionModelCandidate, DecisionUtilityModel, dict[str, Any]] | None = None
    for candidate in default_decision_candidates():
        model = _fit_candidate(candidate, train, seed)
        candidate_dir = out / "trial_backtests" / candidate.name
        cfg = _config_with_threshold(config_path, candidate.threshold)
        result = run_backtest(cfg, trial_replay, candidate_dir, model=model, mode="ml", include_detail_json=False)
        loss = decision_pipeline_loss(result.summary)
        row = {
            "candidate": candidate.name,
            "estimator": candidate.estimator,
            "threshold": candidate.threshold,
            "loss": loss,
            **{f"trial_{key}": value for key, value in result.summary.items()},
        }
        candidate_rows.append(row)
        if _candidate_is_better(loss=loss, candidate=candidate, summary=result.summary, best=best):
            best = (loss, candidate, model, result.summary)
    if best is None:
        raise ValueError("no decision utility candidates were trained")
    best_loss, best_candidate, best_model, best_trial_summary = best
    model_path = out / "model.joblib"
    joblib.dump(best_model, model_path)
    full_summary: dict[str, Any] | None = None
    if run_full_backtest:
        full_cfg = _config_with_threshold(config_path, best_candidate.threshold)
        full_result = run_backtest(
            full_cfg,
            events_path,
            out / "full_backtest",
            model=best_model,
            mode="ml",
            include_detail_json=False,
        )
        full_summary = full_result.summary
    pd.DataFrame(candidate_rows).to_csv(out / "candidate_trials.csv", index=False)
    metadata = {
        "model_type": "decision_utility_enhanced_indicator_model",
        "feature_columns": ENHANCED_FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "dataset_hash": _dataset_hash(Path(dataset_csv)),
        "dataset_csv": str(dataset_csv),
        "events_path": str(events_path),
        "target": "meta_label_expected_tradeable_net_edge",
        "decision_loss": "loss = -return + drawdown/loss/turnover/status penalties from paper pipeline; no-trade may beat losing trades",
        "selected_candidate": asdict(best_candidate),
        "selected_trial_loss": best_loss,
        "trial_rows": trial_rows,
        "max_train_rows": max_train_rows,
        "random_seed": seed,
        "limitations": "Research-only, overfit-prone, and not evidence of future profitability.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "model_path": str(model_path),
        "metadata_path": str(out / "metadata.json"),
        "candidate_trials_csv": str(out / "candidate_trials.csv"),
        "selected_candidate": best_candidate.name,
        "selected_threshold": best_candidate.threshold,
        "selected_trial_loss": best_loss,
        "selected_trial_summary": best_trial_summary,
        "full_backtest_summary": full_summary,
        "note": "Research-only decision-pipeline optimizer; not a perfect model or live trading evidence.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def train_decision_utility_walk_forward(
    *,
    dataset_csv: str | Path,
    events_path: str | Path,
    config_path: str | Path,
    out_dir: str | Path = Path("labs/checkpoints/decision_utility_SOLUSDT_walk_forward"),
    train_months: float = 7.0,
    test_months: float = 3.0,
    embargo_minutes: int = 60,
    trial_rows: int = 10_080,
    max_train_rows: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Train on the previous window and backtest only the final out-of-sample window."""
    out = Path(out_dir)
    split_dir = out / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_csv)
    if "timestamp" not in df:
        raise ValueError("dataset missing timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    last_ts = df["timestamp"].max()
    test_start = last_ts - pd.Timedelta(days=30.4375 * test_months)
    train_start = test_start - pd.Timedelta(days=30.4375 * train_months)
    train_end = test_start - pd.Timedelta(minutes=embargo_minutes)
    train_df = df[(df["timestamp"] >= train_start) & (df["timestamp"] < train_end)].copy()
    test_df = df[df["timestamp"] >= test_start].copy()
    if len(train_df) < 1_000:
        raise ValueError(f"not enough train rows: {len(train_df)}")
    if len(test_df) < 1_000:
        raise ValueError(f"not enough test rows: {len(test_df)}")
    if max_train_rows is not None and len(train_df) > max_train_rows:
        train_df = train_df.iloc[-max_train_rows:].copy()
    test_replay = _slice_replay(events_path, split_dir / "test_replay.jsonl.gz", test_start, last_ts + pd.Timedelta(minutes=1))
    trial_replay = _tail_replay_before(events_path, split_dir / "inner_trial_replay.jsonl.gz", train_end, trial_rows)

    train = add_enhanced_indicators(train_df)
    candidate_rows: list[dict[str, Any]] = []
    trained_candidates: list[tuple[DecisionModelCandidate, DecisionUtilityModel]] = []
    best: tuple[float, DecisionModelCandidate, DecisionUtilityModel, dict[str, Any]] | None = None
    for candidate in default_decision_candidates():
        model = _fit_candidate(candidate, train, seed)
        trained_candidates.append((candidate, model))
        candidate_dir = out / "inner_trial_backtests" / candidate.name
        cfg = _config_with_threshold(config_path, candidate.threshold)
        result = run_backtest(cfg, trial_replay, candidate_dir, model=model, mode="ml", include_detail_json=False)
        loss = decision_pipeline_loss(result.summary)
        row = {
            "candidate": candidate.name,
            "estimator": candidate.estimator,
            "threshold": candidate.threshold,
            "loss": loss,
            **{f"inner_{key}": value for key, value in result.summary.items()},
        }
        candidate_rows.append(row)
        if _candidate_is_better(loss=loss, candidate=candidate, summary=result.summary, best=best):
            best = (loss, candidate, model, result.summary)
    if best is None:
        raise ValueError("no walk-forward candidates were trained")
    best_loss, best_candidate, best_model, inner_summary = best
    model_path = out / "model.joblib"
    joblib.dump(best_model, model_path)
    test_cfg = _config_with_threshold(config_path, best_candidate.threshold)
    test_result = run_backtest(test_cfg, test_replay, out / "test_backtest", model=best_model, mode="ml", include_detail_json=False)
    test_candidate_rows: list[dict[str, Any]] = []
    for candidate, model in trained_candidates:
        cfg = _config_with_threshold(config_path, candidate.threshold)
        result = run_backtest(
            cfg,
            test_replay,
            out / "test_candidate_backtests" / candidate.name,
            model=model,
            mode="ml",
            include_detail_json=False,
        )
        test_candidate_rows.append(
            {
                "candidate": candidate.name,
                "estimator": candidate.estimator,
                "threshold": candidate.threshold,
                "diagnostic_loss": decision_pipeline_loss(result.summary),
                **{f"test_{key}": value for key, value in result.summary.items()},
            }
        )
    pd.DataFrame(candidate_rows).to_csv(out / "candidate_trials.csv", index=False)
    pd.DataFrame(test_candidate_rows).to_csv(out / "test_candidate_results.csv", index=False)
    split_summary = {
        "train_start": train_start.isoformat(),
        "train_end": train_end.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": last_ts.isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_months": train_months,
        "test_months": test_months,
        "embargo_minutes": embargo_minutes,
    }
    metadata = {
        "model_type": "decision_utility_walk_forward_enhanced_indicator_model",
        "feature_columns": ENHANCED_FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "source_dataset_hash": _dataset_hash(Path(dataset_csv)),
        "train_dataset_hash": _frame_hash(train_df),
        "test_dataset_hash": _frame_hash(test_df),
        "target": "meta_label_expected_tradeable_net_edge",
        "selected_candidate": asdict(best_candidate),
        "selected_inner_loss": best_loss,
        "split": split_summary,
        "random_seed": seed,
        "limitations": "Single walk-forward split; research-only and not deployable evidence.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "model_path": str(model_path),
        "metadata_path": str(out / "metadata.json"),
        "candidate_trials_csv": str(out / "candidate_trials.csv"),
        "test_candidate_results_csv": str(out / "test_candidate_results.csv"),
        "selected_candidate": best_candidate.name,
        "selected_threshold": best_candidate.threshold,
        "selected_inner_loss": best_loss,
        "selected_inner_summary": inner_summary,
        "test_backtest_summary": test_result.summary,
        "split": split_summary,
        "note": "Walk-forward research split: train previous window, final backtest on last test window only.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def train_permissive_walk_forward(
    *,
    dataset_csv: str | Path,
    events_path: str | Path,
    config_path: str | Path,
    permissiveness_config_path: str | Path,
    out_dir: str | Path = Path("labs/checkpoints/permissive_SOLUSDT_walk_forward"),
    symbol: str | None = None,
    train_months: float = 7.0,
    test_months: float = 3.0,
    test_end: str | None = None,
    embargo_minutes: int = 60,
    trial_rows: int = 10_080,
    max_train_rows: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Tune a permissive threshold controller on an inner window and validate out-of-sample."""
    policy, raw_policy = load_permissiveness_config(permissiveness_config_path)
    out = Path(out_dir)
    split_dir = out / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(dataset_csv)
    if "timestamp" not in df:
        raise ValueError("dataset missing timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    last_ts = pd.Timestamp(test_end) if test_end else df["timestamp"].max()
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    df = df[df["timestamp"] <= last_ts].copy()
    test_start = last_ts - pd.Timedelta(days=30.4375 * test_months)
    train_start = test_start - pd.Timedelta(days=30.4375 * train_months)
    train_end = test_start - pd.Timedelta(minutes=embargo_minutes)
    train_df = df[(df["timestamp"] >= train_start) & (df["timestamp"] < train_end)].copy()
    test_df = df[df["timestamp"] >= test_start].copy()
    if len(train_df) < 1_000:
        raise ValueError(f"not enough train rows: {len(train_df)}")
    if len(test_df) < 1_000:
        raise ValueError(f"not enough test rows: {len(test_df)}")
    if max_train_rows is not None and len(train_df) > max_train_rows:
        train_df = train_df.iloc[-max_train_rows:].copy()
    test_replay = _slice_replay(events_path, split_dir / "test_replay.jsonl.gz", test_start, last_ts + pd.Timedelta(minutes=1))
    trial_replay = _tail_replay_before(events_path, split_dir / "inner_trial_replay.jsonl.gz", train_end, trial_rows)

    base_config = _apply_research_overrides(load_config(config_path), raw_policy, symbol=symbol)
    train = add_enhanced_indicators(train_df)
    candidate_rows: list[dict[str, Any]] = []
    trained_candidates: list[tuple[DecisionModelCandidate, PermissiveDecisionUtilityModel]] = []
    best: tuple[float, DecisionModelCandidate, PermissiveDecisionUtilityModel, dict[str, Any]] | None = None
    for candidate in default_decision_candidates():
        base_model = _fit_candidate(candidate, train, seed)
        candidate_policy = PermissivenessPolicy(
            **{
                **asdict(policy),
                "default_threshold": candidate.threshold,
                "max_threshold": max(policy.max_threshold, candidate.threshold),
            }
        )
        model = PermissiveDecisionUtilityModel(base_model, candidate_policy)
        trained_candidates.append((candidate, model))
        candidate_dir = out / "inner_trial_backtests" / candidate.name
        cfg = base_config.model_copy(
            update={"ml": base_config.ml.model_copy(update={"abstention_probability": candidate.threshold})}
        )
        result = run_backtest(cfg, trial_replay, candidate_dir, model=model, mode="ml", include_detail_json=False)
        loss = permissive_pipeline_loss(result.summary, result, candidate_policy)
        daily = _daily_underfill(result, candidate_policy.target_min_daily_fills)
        row = {
            "candidate": candidate.name,
            "estimator": candidate.estimator,
            "threshold": candidate.threshold,
            "loss": loss,
            "underfill_total": daily["underfill_total"],
            "days": daily["days"],
            **{f"inner_{key}": value for key, value in result.summary.items()},
        }
        candidate_rows.append(row)
        if _candidate_is_better(loss=loss, candidate=candidate, summary=result.summary, best=best):
            best = (loss, candidate, model, result.summary)
    if best is None:
        raise ValueError("no permissive candidates were trained")
    best_loss, best_candidate, best_model, inner_summary = best
    model_path = out / "model.joblib"
    joblib.dump(best_model, model_path)
    selected_cfg = base_config.model_copy(
        update={"ml": base_config.ml.model_copy(update={"abstention_probability": best_candidate.threshold})}
    )
    selected_result = run_backtest(
        selected_cfg,
        test_replay,
        out / "test_backtest",
        model=best_model,
        mode="ml",
        include_detail_json=False,
    )
    test_candidate_rows: list[dict[str, Any]] = []
    for candidate, model in trained_candidates:
        cfg = base_config.model_copy(
            update={"ml": base_config.ml.model_copy(update={"abstention_probability": candidate.threshold})}
        )
        result = run_backtest(
            cfg,
            test_replay,
            out / "test_candidate_backtests" / candidate.name,
            model=model,
            mode="ml",
            include_detail_json=False,
        )
        candidate_policy = model.policy
        daily = _daily_underfill(result, candidate_policy.target_min_daily_fills)
        test_candidate_rows.append(
            {
                "candidate": candidate.name,
                "estimator": candidate.estimator,
                "threshold": candidate.threshold,
                "diagnostic_loss": permissive_pipeline_loss(result.summary, result, candidate_policy),
                "underfill_total": daily["underfill_total"],
                "days": daily["days"],
                **{f"test_{key}": value for key, value in result.summary.items()},
            }
        )
    pd.DataFrame(candidate_rows).to_csv(out / "candidate_trials.csv", index=False)
    pd.DataFrame(test_candidate_rows).to_csv(out / "test_candidate_results.csv", index=False)
    split_summary = {
        "train_start": train_start.isoformat(),
        "train_end": train_end.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": last_ts.isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_months": train_months,
        "test_months": test_months,
        "embargo_minutes": embargo_minutes,
    }
    metadata = {
        "model_type": "permissive_threshold_controller_walk_forward",
        "feature_columns": ENHANCED_FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "source_dataset_hash": _dataset_hash(Path(dataset_csv)),
        "train_dataset_hash": _frame_hash(train_df),
        "test_dataset_hash": _frame_hash(test_df),
        "permissiveness_config": str(permissiveness_config_path),
        "policy": asdict(policy),
        "selected_candidate": asdict(best_candidate),
        "selected_inner_loss": best_loss,
        "split": split_summary,
        "random_seed": seed,
        "limitations": "Research-only permissive tuning; may intentionally increase losing trades.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    selected_daily = _daily_underfill(selected_result, policy.target_min_daily_fills)
    summary = {
        "model_path": str(model_path),
        "metadata_path": str(out / "metadata.json"),
        "candidate_trials_csv": str(out / "candidate_trials.csv"),
        "test_candidate_results_csv": str(out / "test_candidate_results.csv"),
        "selected_candidate": best_candidate.name,
        "selected_threshold": best_candidate.threshold,
        "selected_inner_loss": best_loss,
        "selected_inner_summary": inner_summary,
        "test_backtest_summary": selected_result.summary,
        "test_daily_trade_stats": selected_daily,
        "split": split_summary,
        "note": "Permissive research split: targets more daily trades but remains paper-only.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def optimize_permissive_validation(
    *,
    dataset_csv: str | Path,
    events_path: str | Path,
    config_path: str | Path,
    permissiveness_config_path: str | Path,
    optimizer_config_path: str | Path | None = Path("config/permissiveness.optimizer.yaml"),
    out_dir: str | Path = Path("labs/checkpoints/permissive_SOLUSDT_optimizer"),
    symbol: str | None = None,
    train_months: float = 7.0,
    test_months: float = 3.0,
    test_end: str | None = None,
    embargo_minutes: int = 60,
    max_train_rows: int | None = None,
    max_trials: int | None = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Search permissive validation parameters automatically.

    This intentionally optimizes on the validation window, so the output is
    overfit-prone research evidence and must not be promoted to live trading.
    """
    base_policy, base_raw = load_permissiveness_config(permissiveness_config_path)
    search_raw = load_permissive_optimizer_config(optimizer_config_path)
    profiles = [profile for profile in search_raw.get("profiles", []) if isinstance(profile, dict)]
    if not profiles:
        raise ValueError("optimizer requires at least one search profile")

    out = Path(out_dir)
    split_dir = out / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_csv)
    if "timestamp" not in df:
        raise ValueError("dataset missing timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    last_ts = pd.Timestamp(test_end) if test_end else df["timestamp"].max()
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")
    df = df[df["timestamp"] <= last_ts].copy()
    test_start = last_ts - pd.Timedelta(days=30.4375 * test_months)
    train_start = test_start - pd.Timedelta(days=30.4375 * train_months)
    train_end = test_start - pd.Timedelta(minutes=embargo_minutes)
    train_df = df[(df["timestamp"] >= train_start) & (df["timestamp"] < train_end)].copy()
    test_df = df[df["timestamp"] >= test_start].copy()
    if len(train_df) < 1_000:
        raise ValueError(f"not enough train rows: {len(train_df)}")
    if len(test_df) < 1_000:
        raise ValueError(f"not enough test rows: {len(test_df)}")
    if max_train_rows is not None and len(train_df) > max_train_rows:
        train_df = train_df.iloc[-max_train_rows:].copy()

    test_replay = _slice_replay(
        events_path,
        split_dir / "validation_replay.jsonl.gz",
        test_start,
        last_ts + pd.Timedelta(minutes=1),
    )

    train = add_enhanced_indicators(train_df)
    candidates = default_decision_candidates()
    trained_candidates = [(candidate, _fit_candidate(candidate, train, seed)) for candidate in candidates]
    base_config = load_config(config_path)

    trial_specs: list[tuple[int, dict[str, Any], DecisionModelCandidate, DecisionUtilityModel]] = []
    for candidate, base_model in trained_candidates:
        for profile_index, profile in enumerate(profiles):
            trial_specs.append((profile_index, profile, candidate, base_model))
    if max_trials is not None:
        trial_specs = trial_specs[: max(1, max_trials)]

    rows: list[dict[str, Any]] = []
    best: tuple[float, float, dict[str, Any], PermissiveDecisionUtilityModel, dict[str, Any]] | None = None
    for trial_index, (profile_index, profile, candidate, base_model) in enumerate(trial_specs, start=1):
        profile_name = _profile_name(profile, profile_index)
        merged_raw = _deep_merge(base_raw, _profile_payload(profile))
        policy_raw = merged_raw.get("permissiveness", {})
        if not isinstance(policy_raw, dict):
            raise ValueError(f"optimizer profile {profile_name} permissiveness must be a mapping")
        policy_payload = {**asdict(base_policy), **policy_raw}
        policy_payload["max_threshold"] = max(
            float(policy_payload.get("max_threshold", 0.95)),
            float(policy_payload.get("default_threshold", candidate.threshold)),
        )
        policy = PermissivenessPolicy(**policy_payload)
        model = PermissiveDecisionUtilityModel(base_model, policy)
        trial_config = _apply_research_overrides(base_config, merged_raw, symbol=symbol)
        trial_config = trial_config.model_copy(
            update={
                "ml": trial_config.ml.model_copy(
                    update={"abstention_probability": policy.default_threshold}
                )
            }
        )
        trial_dir = out / "validation_trials" / f"{trial_index:03d}_{profile_name}_{candidate.name}"
        result = run_backtest(
            trial_config,
            test_replay,
            trial_dir,
            model=model,
            mode="ml",
            include_detail_json=False,
            include_csv=False,
        )
        daily = _daily_underfill(result, policy.target_min_daily_fills)
        loss = permissive_validation_loss(result.summary, result, policy)
        validation_score = -loss
        row = {
            "trial": trial_index,
            "profile": profile_name,
            "candidate": candidate.name,
            "estimator": candidate.estimator,
            "objective_loss": loss,
            "validation_score": validation_score,
            "target_min_daily_fills": policy.target_min_daily_fills,
            "default_threshold": policy.default_threshold,
            "min_threshold": policy.min_threshold,
            "threshold_buffer": policy.threshold_buffer,
            "underfill_total": daily["underfill_total"],
            "days": daily["days"],
            **{f"validation_{key}": value for key, value in result.summary.items()},
        }
        rows.append(row)
        pd.DataFrame(rows).sort_values(
            ["objective_loss", "validation_total_return_bps"],
            ascending=[True, False],
        ).to_csv(out / "optimizer_trials.partial.csv", index=False)
        total_return = float(result.summary.get("total_return_bps", 0.0))
        if best is None or loss < best[0] - 1e-9 or (
            abs(loss - best[0]) <= 1e-9 and total_return > best[1]
        ):
            best = (loss, total_return, row, model, merged_raw)

    if best is None:
        raise ValueError("optimizer did not run any trials")

    _, _, best_row, best_model, best_profile = best
    model_path = out / "model.joblib"
    profile_path = out / "selected_profile.yaml"
    joblib.dump(best_model, model_path)
    profile_path.write_text(yaml.safe_dump(best_profile, sort_keys=True), encoding="utf-8")
    trials_path = out / "optimizer_trials.csv"
    pd.DataFrame(rows).sort_values(
        ["objective_loss", "validation_total_return_bps"],
        ascending=[True, False],
    ).to_csv(
        trials_path,
        index=False,
    )
    split_summary = {
        "train_start": train_start.isoformat(),
        "train_end": train_end.isoformat(),
        "test_start": test_start.isoformat(),
        "test_end": last_ts.isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_months": train_months,
        "test_months": test_months,
        "embargo_minutes": embargo_minutes,
    }
    metadata = {
        "model_type": "permissive_validation_optimizer",
        "feature_columns": ENHANCED_FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "source_dataset_hash": _dataset_hash(Path(dataset_csv)),
        "train_dataset_hash": _frame_hash(train_df),
        "validation_dataset_hash": _frame_hash(test_df),
        "permissiveness_config": str(permissiveness_config_path),
        "optimizer_config": str(optimizer_config_path) if optimizer_config_path else None,
        "candidate_count": len(candidates),
        "profile_count": len(profiles),
        "trial_count": len(rows),
        "max_trials": max_trials,
        "split": split_summary,
        "random_seed": seed,
        "limitations": (
            "Optimized directly on the validation window; research-only, overfit-prone, "
            "and not evidence of future profitability."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    summary = {
        "model_path": str(model_path),
        "metadata_path": str(out / "metadata.json"),
        "selected_profile_path": str(profile_path),
        "optimizer_trials_csv": str(trials_path),
        "selected": best_row,
        "best_by_return": max(rows, key=lambda row: float(row["validation_total_return_bps"])),
        "best_by_fills": max(rows, key=lambda row: int(row["validation_fills"])),
        "split": split_summary,
        "note": "Validation optimizer is research-only and intentionally overfit-prone.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary
