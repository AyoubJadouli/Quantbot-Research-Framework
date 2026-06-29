from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quantbot.adapters.replay.recorder import validate_replay
from quantbot.adapters.synthetic.generator import generate_to_file
from quantbot.backtest.engine import run_backtest
from quantbot.config.loader import load_config
from quantbot.data.datasets import build_dataset
from quantbot.ml.baseline import evaluate_model, load_model, train_baseline
from quantbot.reporting.reports import build_report
from quantbot.simulation.engine import run_simulation
from quantbot.supervisor.runner import SupervisorRunner


def main() -> None:
    paths = {
        "events": ROOT / "data/replays/demo_events.jsonl.gz",
        "dataset": ROOT / "data/datasets/demo",
        "model": ROOT / "labs/checkpoints/baseline",
        "evaluation": ROOT / "labs/results/evaluation",
        "backtest": ROOT / "labs/results/backtest",
        "backtest_ml": ROOT / "labs/results/backtest_ml",
        "simulation": ROOT / "labs/results/simulation",
        "report": ROOT / "labs/results/report",
    }
    for p in paths.values():
        (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)

    print("STEP generate_synthetic", flush=True)
    generate_to_file(paths["events"], seed=42, n=600)
    replay_report = validate_replay(paths["events"])
    print("replay_report=" + json.dumps(replay_report.__dict__, sort_keys=True), flush=True)

    print("STEP dataset", flush=True)
    dataset_artifacts = build_dataset(paths["events"], paths["dataset"])
    print("dataset_artifacts=" + json.dumps(dataset_artifacts, sort_keys=True), flush=True)

    print("STEP train", flush=True)
    model_artifacts = train_baseline(Path(dataset_artifacts["dataset_csv"]), paths["model"])
    print("model_artifacts=" + json.dumps(model_artifacts.__dict__, sort_keys=True), flush=True)

    print("STEP evaluate", flush=True)
    import pandas as pd

    df = pd.read_csv(dataset_artifacts["dataset_csv"])
    model = load_model(model_artifacts.model_path)
    metrics = evaluate_model(model, df.iloc[int(len(df) * 0.7) :])
    paths["evaluation"].mkdir(parents=True, exist_ok=True)
    (paths["evaluation"] / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print("evaluation_metrics=" + str(paths["evaluation"] / "metrics.json"), flush=True)

    cfg = load_config(ROOT / "config/research.example.yaml")
    print("STEP backtest_rules", flush=True)
    rules = run_backtest(cfg, paths["events"], paths["backtest"], mode="rules")
    print("rules_summary=" + json.dumps(rules.summary, sort_keys=True), flush=True)

    print("STEP backtest_ml", flush=True)
    ml = run_backtest(cfg, paths["events"], paths["backtest_ml"], model=model, mode="ml")
    print("ml_summary=" + json.dumps(ml.summary, sort_keys=True), flush=True)

    print("STEP simulation", flush=True)
    sim = run_simulation(cfg, paths["events"], paths["simulation"])
    print("simulation_summary=" + json.dumps(sim, sort_keys=True), flush=True)

    print("STEP report", flush=True)
    report = build_report(paths["backtest"], paths["report"])
    print("report_artifacts=" + json.dumps(report, sort_keys=True), flush=True)

    print("STEP supervisor_shadow", flush=True)
    supervisor_decision = SupervisorRunner("disabled", mock=True).review({"state": "READY", "unknown_order_count": 0})
    (paths["report"] / "supervisor_shadow.json").write_text(supervisor_decision.model_dump_json(indent=2), encoding="utf-8")
    print("supervisor_shadow=" + supervisor_decision.model_dump_json(), flush=True)

    print("ARTIFACT_PATHS=" + json.dumps({k: str(v) for k, v in paths.items()}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
