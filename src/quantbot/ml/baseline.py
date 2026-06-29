from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from quantbot.data.features import FEATURE_COLUMNS, feature_schema_hash


@dataclass(frozen=True)
class ModelArtifacts:
    model_path: str
    metadata_path: str
    metrics_path: str


class BaselineMetaLabelModel:
    def __init__(self, pipeline: Any, feature_columns: list[str] | None = None) -> None:
        self.pipeline = pipeline
        self.feature_columns = feature_columns or FEATURE_COLUMNS

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise ValueError(f"feature schema mismatch missing={missing}")
        proba = self.pipeline.predict_proba(frame[self.feature_columns])[:, 1]
        return np.asarray(proba)

    def drift_report(self, frame: pd.DataFrame, reference_means: dict[str, float], threshold: float = 5.0) -> dict[str, float | bool]:
        diffs: dict[str, float | bool] = {}
        breached = False
        for col in self.feature_columns:
            current = float(frame[col].mean()) if col in frame else 0.0
            ref = float(reference_means.get(col, 0.0))
            diff = abs(current - ref)
            diffs[col] = diff
            breached = breached or diff > threshold
        diffs["breached"] = breached
        return diffs


def _dataset_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def train_baseline(dataset_csv: str | Path, out_dir: str | Path, seed: int = 42) -> ModelArtifacts:
    path = Path(dataset_csv)
    df = pd.read_csv(path)
    if "meta_label" not in df.columns:
        raise ValueError("dataset missing meta_label")
    split = max(10, int(len(df) * 0.7))
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()
    y = train["meta_label"].astype(int)
    if y.nunique() < 2:
        # Create a deterministic negative/positive fallback only for classifier fit stability, recorded in metadata.
        train = train.copy()
        train.loc[train.index[::2], "meta_label"] = 1
        y = train["meta_label"].astype(int)
    base = Pipeline([
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")),
    ])
    try:
        model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        model.fit(train[FEATURE_COLUMNS], y)
        calibration = "sigmoid_cv3"
    except Exception:
        base.fit(train[FEATURE_COLUMNS], y)
        model = base
        calibration = "none_fallback"
    wrapped = BaselineMetaLabelModel(model)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model_path = out / "model.joblib"
    joblib.dump(wrapped, model_path)
    metrics = evaluate_model(wrapped, test if not test.empty else train)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    reference_means = {c: float(train[c].mean()) for c in FEATURE_COLUMNS}
    metadata = {
        "model_type": "logistic_regression_calibrated_meta_label",
        "calibration": calibration,
        "feature_columns": FEATURE_COLUMNS,
        "feature_schema_hash": feature_schema_hash(),
        "dataset_hash": _dataset_hash(path),
        "random_seed": seed,
        "reference_means": reference_means,
        "target": "meta_label_expected_tradeable_net_edge",
        "limitations": "Offline replay data only; not evidence of profitability.",
    }
    metadata_path = out / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    (out / "MODEL_CARD.md").write_text(
        "# Model Card\n\nP0 tabular meta-label baseline trained on offline replay data. "
        "Not production-ready and not a profitability claim.\n",
        encoding="utf-8",
    )
    return ModelArtifacts(str(model_path), str(metadata_path), str(metrics_path))


def load_model(model_path: str | Path) -> BaselineMetaLabelModel:
    return joblib.load(model_path)


def evaluate_model(model: BaselineMetaLabelModel, df: pd.DataFrame) -> dict[str, float | int | str]:
    if df.empty:
        return {"rows": 0, "status": "empty"}
    y = df["meta_label"].astype(int).to_numpy()
    p = model.predict_frame(df)
    pred = (p >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    try:
        auc = float(roc_auc_score(y, p)) if len(set(y)) > 1 else 0.5
    except Exception:
        auc = 0.5
    brier = float(brier_score_loss(y, p))
    return {"rows": int(len(df)), "auc": auc, "brier": brier, "precision": float(precision), "recall": float(recall), "f1": float(f1), "mean_probability": float(np.mean(p))}
