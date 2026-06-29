from __future__ import annotations
from pathlib import Path
from quantbot.adapters.synthetic.generator import generate_to_file
from quantbot.data.datasets import build_dataset
from quantbot.ml.baseline import train_baseline, evaluate_model, load_model
import pandas as pd
import json

def run_research_pipeline(out_root: str | Path, seed: int = 42, n: int = 600) -> dict[str, str]:
    root = Path(out_root)
    events = generate_to_file(root / 'demo_events.jsonl.gz', seed=seed, n=n)
    ds = build_dataset(events, root / 'dataset')
    art = train_baseline(ds['dataset_csv'], root / 'model', seed=seed)
    model = load_model(art.model_path)
    df = pd.read_csv(ds['dataset_csv'])
    metrics = evaluate_model(model, df.iloc[int(len(df)*0.7):])
    metrics_path = root / 'evaluation_metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding='utf-8')
    return {'events': str(events), **ds, 'model': art.model_path, 'evaluation': str(metrics_path)}
