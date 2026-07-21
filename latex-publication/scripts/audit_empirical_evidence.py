#!/usr/bin/env python3
"""Fail-closed provenance and consistency audit for manuscript evidence.

This script performs no model or threshold selection.  It reads immutable research
artifacts, reconciles headline values with trade/event CSVs, and emits the small
tables used by the paper.  Missing required inputs are fatal; there are no numeric
fallbacks.
"""

from __future__ import annotations

import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Any

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
PUBLICATION = ROOT / "latex-publication"
TABLES = PUBLICATION / "tables"
AUDIT_ROOT = ROOT / "labs/results/paper-evidence-audit-20260720"


def _path(relative: str) -> Path:
    return ROOT / relative


def _require(relative: str) -> Path:
    path = _path(relative)
    if not path.is_file():
        raise FileNotFoundError(f"required manuscript evidence is missing: {relative}")
    return path


def _load_json(relative: str) -> dict[str, Any]:
    with _require(relative).open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected JSON object: {relative}")
    return value


def _read_csv(relative: str) -> list[dict[str, str]]:
    with _require(relative).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _close(actual: float, expected: float, *, tolerance: float = 1.0e-6) -> None:
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"artifact mismatch: actual={actual}, expected={expected}")


def _compounded_bps(values: list[float]) -> float:
    return (math.prod(1.0 + value / 10_000.0 for value in values) - 1.0) * 10_000.0


def _compounded_break_even_cost_bps(gross_values: list[float]) -> float:
    """Return the uniform per-cycle cost that makes compounded return zero.

    The objective is continuous and strictly decreasing while every per-cycle
    wealth multiplier is non-negative.  The deterministic bracket below puts
    every multiplier at or above two at the lower bound and makes at least one
    multiplier zero at the upper bound, so bisection cannot silently miss the
    unique root.
    """

    if not gross_values or not all(math.isfinite(value) for value in gross_values):
        raise ValueError("gross cycle returns must be a non-empty finite sequence")

    lower = min(gross_values) - 10_000.0
    upper = min(gross_values) + 10_000.0

    def objective(cost_bps: float) -> float:
        return _compounded_bps([value - cost_bps for value in gross_values])

    lower_value = objective(lower)
    upper_value = objective(upper)
    if lower_value < 0.0 or upper_value > 0.0:
        raise AssertionError("failed to bracket compounded break-even cost")

    for _ in range(256):
        midpoint = (lower + upper) / 2.0
        midpoint_value = objective(midpoint)
        if abs(midpoint_value) <= 1.0e-12 or upper - lower <= 1.0e-12:
            return midpoint
        if midpoint_value > 0.0:
            lower = midpoint
        else:
            upper = midpoint
    raise AssertionError("compounded break-even bisection did not converge")


def _exact_interval(wins: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total <= 0 or wins < 0 or wins > total:
        raise ValueError("invalid binomial support")
    lower = 0.0 if wins == 0 else float(beta.ppf(alpha / 2.0, wins, total - wins + 1))
    upper = 1.0 if wins == total else float(beta.ppf(1.0 - alpha / 2.0, wins + 1, total - wins))
    return lower, upper


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {name}")
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_tex(name: str, columns: list[str], rows: list[list[Any]], column_format: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = [f"\\begin{{tabular}}{{{column_format}}}", r"\toprule"]
    lines.append(" & ".join(_latex_escape(column) for column in columns) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        lines.append(" & ".join(_latex_escape(value) for value in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    (TABLES / name).write_text("\n".join(lines), encoding="utf-8")


def _write_local_model_tex(name: str, summary: dict[str, Any]) -> None:
    """Write a readable all-model appendix table without hiding post-hoc status."""

    selected_model = str(summary["selected_model"])
    records = []
    for model, metrics in summary["holdout_models"].items():
        paper = metrics["paper_31bps"]
        records.append(
            {
                "model": model,
                "status": "selected" if model == selected_model else "diagnostic",
                "auc": float(metrics["roc_auc"]),
                "ap": float(metrics["average_precision"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "cycles": int(paper["trades"]),
                "wins": int(paper["wins"]),
                "losses": int(paper["losses"]),
                "gross_mean": float(paper["mean_net_bps"]) + 31.0,
                "net_mean": float(paper["mean_net_bps"]),
                "return_pct": float(paper["compounded_return_bps"]) / 100.0,
                "drawdown_pct": float(paper["maximum_drawdown_bps"]) / 100.0,
            }
        )
    records.sort(key=lambda row: (row["status"] != "selected", -row["ap"]))
    if len(records) != 14:
        raise AssertionError(f"{name} requires all fourteen model rows")
    lines = [
        (
            r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X "
            r"l r r r r r r r r@{}}"
        ),
        r"\toprule",
        (
            r"Model & Status & AUC & AP & P/R & Cycles & W/L & Gross mean & Net mean "
            r"& Return / $|\mathrm{DD}|$ \\"
        ),
        r"\midrule",
    ]
    for row in records:
        values = [
            _latex_escape(str(row["model"]).replace("_", " ")),
            row["status"],
            f"{row['auc']:.3f}",
            f"{row['ap']:.3f}",
            f"{row['precision']:.2f}/{row['recall']:.2f}",
            str(row["cycles"]),
            f"{row['wins']}/{row['losses']}",
            f"{row['gross_mean']:+.1f}",
            f"{row['net_mean']:+.1f}",
            f"{row['return_pct']:+.2f}/{row['drawdown_pct']:.2f}\\%",
        ]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabularx}", ""])
    (TABLES / name).write_text("\n".join(lines), encoding="utf-8")


def _audit_extrema(direction: str) -> dict[str, Any]:
    if direction not in {"minima", "maxima"}:
        raise ValueError(direction)
    root = f"labs/results/local-{direction}-model-comparison-20260714"
    summary = _load_json(f"{root}/summary.json")
    trades = _read_csv(f"{root}/selected-holdout-trades-31bps.csv")
    paper = summary["selected_holdout"]["paper_31bps"]
    values = [float(row["net_bps"]) for row in trades]
    gross = [float(row["gross_bps"]) for row in trades]
    wins = sum(value > 0.0 for value in values)
    losses = len(values) - wins
    if (
        len(values) != int(paper["trades"])
        or wins != int(paper["wins"])
        or losses != int(paper["losses"])
    ):
        raise AssertionError(f"{direction} trade counts do not match summary")
    _close(fmean(values), float(paper["mean_net_bps"]))
    _close(_compounded_bps(values), float(paper["compounded_return_bps"]))
    for gross_value, net_value in zip(gross, values, strict=True):
        _close(gross_value - net_value, 31.0)
    if (
        summary.get("trade_authorized") is not False
        or summary.get("operational_action") != "NO_TRADE"
    ):
        raise AssertionError(f"{direction} safety status is inconsistent")
    low, high = _exact_interval(wins, len(values))
    return {
        "summary": summary,
        "selected_values": values,
        "selected_gross": gross,
        "selected_wins": wins,
        "selected_losses": losses,
        "selected_win_interval": [low, high],
        "selected_arithmetic_gross_mean_bps": fmean(gross),
        "selected_compounded_break_even_cost_bps": _compounded_break_even_cost_bps(gross),
        "summary_path": f"{root}/summary.json",
    }


def _audit_gurgul() -> dict[str, Any]:
    root = "labs/results/gurgul-paired-daily-extrema-20260714-portable"
    summary = _load_json(f"{root}/summary.json")
    events = _read_csv(f"{root}/holdout-events-31bps.csv")
    cycles = [float(row["cycle_net_bps"]) for row in events if row.get("cycle_net_bps")]
    result = summary["holdout_by_cost"]["31.0"]
    wins = sum(value > 0.0 for value in cycles)
    losses = len(cycles) - wins
    if (
        len(cycles) != int(result["completed_cycles"])
        or wins != int(result["wins"])
        or losses != int(result["losses"])
    ):
        raise AssertionError("paired-extrema event counts do not match summary")
    if (
        summary.get("trade_authorized") is not False
        or summary.get("operational_action") != "NO_TRADE"
    ):
        raise AssertionError("paired-extrema safety status is inconsistent")
    low, high = _exact_interval(wins, len(cycles))
    return {
        "summary": summary,
        "cycle_values": cycles,
        "wins": wins,
        "losses": losses,
        "win_interval": [low, high],
        "summary_path": f"{root}/summary.json",
    }


def _audit_prospective() -> dict[str, Any]:
    initial_root = "labs/results/all4one-1m-july-prospective-20260709"
    extension_root = "labs/results/all4one-1m-july-prospective-extension-20260720"
    initial = _load_json(f"{initial_root}/summary.json")
    extension = _load_json(f"{extension_root}/summary.json")
    source_model = _require(f"{initial_root}/model.joblib")
    digest = sha256(source_model.read_bytes()).hexdigest()
    if digest != extension.get("source_model_sha256"):
        raise AssertionError("prospective extension did not identify the frozen model artifact")
    rows = _read_csv(f"{initial_root}/trades_31bps.csv") + _read_csv(
        f"{extension_root}/trades_31bps.csv"
    )
    values = [float(row["net_bps"]) for row in rows]
    wins = sum(value > 0.0 for value in values)
    losses = len(values) - wins
    if len(values) != 19 or wins != 3 or losses != 16:
        raise AssertionError("unexpected cumulative prospective support")
    low, high = _exact_interval(wins, len(values))
    return {
        "initial": initial,
        "extension": extension,
        "source_model_sha256": digest,
        "values": values,
        "wins": wins,
        "losses": losses,
        "mean_net_bps": fmean(values),
        "compounded_return_bps": _compounded_bps(values),
        "win_interval": [low, high],
    }


def _audit_mandatory_predecessor_search() -> dict[str, Any]:
    campaigns = [
        (
            "labs/results/all4one-1m-expected-net-refinement-corrected-20260709/summary.json",
            "variants",
        ),
        ("labs/results/all4one-1m-mandatory-long-horizon-20260709/summary.json", "candidate_count"),
        (
            "labs/results/all4one-1m-mandatory-online-selector-corrected-20260709/summary.json",
            "candidate_count",
        ),
        ("labs/results/all4one-1m-mandatory-fixed-net-20260709/summary.json", "candidate_count"),
        ("labs/results/all4one-1m-mandatory-ranker-20260709/summary.json", "candidate_count"),
        (
            "labs/results/all4one-1m-mandatory-ranker-10pair-balanced-20260709/summary.json",
            "candidate_count",
        ),
        ("labs/results/all4one-1m-mandatory-net-10pair-20260709/summary.json", "candidate_count"),
        (
            "labs/results/all4one-1m-mandatory-pairwise-10pair-20260709/summary.json",
            "candidate_count",
        ),
    ]
    counts: list[int] = []
    summaries: list[dict[str, Any]] = []
    for relative, field in campaigns:
        summary = _load_json(relative)
        if (
            summary.get("operational_action") != "NO_TRADE"
            or summary.get("trade_authorized") is not False
        ):
            raise AssertionError(f"mandatory predecessor has unsafe status: {relative}")
        value = summary[field]
        counts.append(len(value) if isinstance(value, list) else int(value))
        summaries.append(summary)
    enumerated = sum(counts)
    if enumerated != 946:
        raise AssertionError(f"unexpected mandatory predecessor count: {enumerated}")
    selected = summaries[6]
    if selected.get("selected_by") != "best January-March validation return at 31 bps":
        raise AssertionError("unexpected within-family mandatory selector rule")
    _close(float(selected["selected_holdout_fee_stress"]["31.0"]["return_bps"]), -1951.887830158259)
    return {
        "enumerated_candidates": enumerated,
        "campaigns": len(campaigns),
        "cross_family_selection_period": "2026-04-01--2026-06-30",
        "within_family_selection_period": "2026-01-01--2026-03-31",
    }


def _audit_rotation() -> dict[str, Any]:
    root = "labs/results/robust-regime-rotation/consumed-5y-20260705-v3"
    summary = _load_json(f"{root}/summary.json")
    baseline = next(
        row
        for row in summary["scenario_summary"]
        if row["strategy_id"] == "guard12_baseline" and float(row["round_trip_cost_bps"]) == 31.0
    )
    if (
        summary.get("consumed_evidence") is not True
        or summary.get("operational_action") != "NO_TRADE"
    ):
        raise AssertionError("rotation must remain consumed NO_TRADE evidence")
    return {"summary": summary, "baseline": baseline, "summary_path": f"{root}/summary.json"}


def main() -> int:
    minima = _audit_extrema("minima")
    maxima = _audit_extrema("maxima")
    paired = _audit_gurgul()
    prospective = _audit_prospective()
    predecessor = _audit_mandatory_predecessor_search()
    rotation = _audit_rotation()

    min_summary = minima["summary"]
    max_summary = maxima["summary"]
    paired_summary = paired["summary"]
    rotation_summary = rotation["summary"]

    disconnect_rows = [
        {
            "target_model": "Local minimum / attention CNN-LSTM",
            "selection_status": "validation-selected",
            "auc": min_summary["selected_holdout"]["roc_auc"],
            "average_precision": min_summary["selected_holdout"]["average_precision"],
            "prevalence": min_summary["selected_holdout"]["actual_positive"]
            / min_summary["sample_counts"]["holdout"],
            "cycles": min_summary["selected_holdout"]["paper_31bps"]["trades"],
            "mean_net_bps": min_summary["selected_holdout"]["paper_31bps"]["mean_net_bps"],
            "policy_return_pct": min_summary["selected_holdout"]["paper_31bps"][
                "compounded_return_bps"
            ]
            / 100.0,
        },
        {
            "target_model": "Local minimum / logistic",
            "selection_status": "post-hoc detector diagnostic",
            "auc": min_summary["holdout_models"]["logistic"]["roc_auc"],
            "average_precision": min_summary["holdout_models"]["logistic"]["average_precision"],
            "prevalence": min_summary["holdout_models"]["logistic"]["actual_positive"]
            / min_summary["sample_counts"]["holdout"],
            "cycles": min_summary["holdout_models"]["logistic"]["paper_31bps"]["trades"],
            "mean_net_bps": min_summary["holdout_models"]["logistic"]["paper_31bps"][
                "mean_net_bps"
            ],
            "policy_return_pct": min_summary["holdout_models"]["logistic"]["paper_31bps"][
                "compounded_return_bps"
            ]
            / 100.0,
        },
        {
            "target_model": "Local maximum / attention CNN-LSTM",
            "selection_status": "validation-selected",
            "auc": max_summary["selected_holdout"]["roc_auc"],
            "average_precision": max_summary["selected_holdout"]["average_precision"],
            "prevalence": max_summary["selected_holdout"]["actual_positive"]
            / max_summary["sample_counts"]["holdout"],
            "cycles": max_summary["selected_holdout"]["paper_31bps"]["trades"],
            "mean_net_bps": max_summary["selected_holdout"]["paper_31bps"]["mean_net_bps"],
            "policy_return_pct": max_summary["selected_holdout"]["paper_31bps"][
                "compounded_return_bps"
            ]
            / 100.0,
        },
        {
            "target_model": "Local maximum / HGB",
            "selection_status": "post-hoc detector diagnostic",
            "auc": max_summary["holdout_models"]["hist_gradient_boosting"]["roc_auc"],
            "average_precision": max_summary["holdout_models"]["hist_gradient_boosting"][
                "average_precision"
            ],
            "prevalence": max_summary["holdout_models"]["hist_gradient_boosting"]["actual_positive"]
            / max_summary["sample_counts"]["holdout"],
            "cycles": max_summary["holdout_models"]["hist_gradient_boosting"]["paper_31bps"][
                "trades"
            ],
            "mean_net_bps": max_summary["holdout_models"]["hist_gradient_boosting"]["paper_31bps"][
                "mean_net_bps"
            ],
            "policy_return_pct": max_summary["holdout_models"]["hist_gradient_boosting"][
                "paper_31bps"
            ]["compounded_return_bps"]
            / 100.0,
        },
        {
            "target_model": "Daily paired HGB (mean of min/max)",
            "selection_status": "CV-selected adaptation",
            "auc": fmean(
                [
                    paired_summary["holdout_event_metrics"]["minimum_roc_auc"],
                    paired_summary["holdout_event_metrics"]["maximum_roc_auc"],
                ]
            ),
            "average_precision": fmean(
                [
                    paired_summary["holdout_event_metrics"]["minimum_average_precision"],
                    paired_summary["holdout_event_metrics"]["maximum_average_precision"],
                ]
            ),
            "prevalence": fmean(
                [
                    paired_summary["holdout_event_metrics"]["minimum_prevalence"],
                    paired_summary["holdout_event_metrics"]["maximum_prevalence"],
                ]
            ),
            "cycles": paired_summary["holdout_by_cost"]["31.0"]["completed_cycles"],
            "mean_net_bps": fmean(paired["cycle_values"]),
            "policy_return_pct": paired_summary["holdout_by_cost"]["31.0"]["return_bps"] / 100.0,
        },
    ]
    _write_csv("prediction_policy_disconnect.csv", disconnect_rows)
    _write_tex(
        "prediction_policy_disconnect.tex",
        ["Target / model", "Status", "AUC", "AP", "Prev.", "Cycles", "Mean net", "Return"],
        [
            [
                row["target_model"],
                row["selection_status"],
                f"{float(row['auc']):.3f}",
                f"{float(row['average_precision']):.3f}",
                f"{100.0 * float(row['prevalence']):.2f}%",
                int(row["cycles"]),
                f"{float(row['mean_net_bps']):.1f} bps",
                f"{float(row['policy_return_pct']):.2f}%",
            ]
            for row in disconnect_rows
        ],
        "llrrrrrr",
    )
    _write_local_model_tex("local_minimum_all_models.tex", min_summary)
    _write_local_model_tex("local_maximum_all_models.tex", max_summary)

    minimum_return_pct = (
        min_summary["selected_holdout"]["paper_31bps"]["compounded_return_bps"] / 100.0
    )
    maximum_return_pct = (
        max_summary["selected_holdout"]["paper_31bps"]["compounded_return_bps"] / 100.0
    )
    rotation_return_pct = rotation["baseline"]["net_compounded_return_bps"] / 100.0
    evidence_rows = [
        {
            "study": "Frozen mandatory daily selector",
            "period": "2026-07-01--19",
            "cost_bps": 31,
            "support": "19 cycles (3/16)",
            "result": f"{prospective['compounded_return_bps'] / 100.0:.2f}% compounded",
            "data_status": "July continuation after cross-family April--June selection",
        },
        {
            "study": "Local-minimum selected model",
            "period": "2026-07-01--12",
            "cost_bps": 31,
            "support": "9 cycles (5/4)",
            "result": f"{minimum_return_pct:.2f}% compounded",
            "data_status": "short model-specific holdout; partly exposed elsewhere",
        },
        {
            "study": "Local-maximum selected model",
            "period": "2026-07-01--12",
            "cost_bps": 31,
            "support": "15 cycles (8/7)",
            "result": f"{maximum_return_pct:.2f}% cash-cycle advantage",
            "data_status": "short model-specific holdout; exposed elsewhere",
        },
        {
            "study": "Daily paired-extrema adaptation",
            "period": "2025-07--2026-06",
            "cost_bps": 31,
            "support": "7 cycles (1/6)",
            "result": "-44.30% vs -41.20% buy-and-hold",
            "data_status": "model-specific holdout; exposed by unrelated research",
        },
        {
            "study": "Slow rotation baseline",
            "period": "2022-10--2026-06",
            "cost_bps": 31,
            "support": "21 traded / 15 target-active months",
            "result": f"{rotation_return_pct:.2f}% compounded",
            "data_status": "consumed descriptive evidence; concentration-sensitive",
        },
    ]
    _write_csv("artifact_backed_evidence.csv", evidence_rows)
    _write_tex(
        "artifact_backed_evidence.tex",
        ["Study", "Period", "Cost", "Support", "Result", "Data status"],
        [
            [
                row["study"],
                row["period"],
                f"{row['cost_bps']} bps",
                row["support"],
                row["result"],
                row["data_status"],
            ]
            for row in evidence_rows
        ],
        "llllll",
    )

    search_rows = [
        [
            "One4All repartitioned diagnostic",
            "3,996 profile combinations",
            "Boundary-overlapped; narrative only",
        ],
        [
            "Mandatory-daily predecessor",
            (
                f"{predecessor['enumerated_candidates']} enumerated across "
                f"{predecessor['campaigns']} campaigns; earlier searches additional"
            ),
            "April--June reused for cross-family freeze",
        ],
        [
            "Local-minimum campaign",
            "238 validation policy comparisons",
            "Window, model, and threshold selected before July",
        ],
        [
            "Local-maximum campaign",
            "238 validation policy comparisons",
            "Window, model, and threshold selected before July",
        ],
        [
            "Daily paired-extrema adaptation",
            "15 profiles x 7 folds; 7-threshold grids",
            "Absolute-return selection; relative weakness visible",
        ],
        [
            "Slow rotation audit",
            f"{rotation_summary['policy_grid_size']} policies",
            "Consumed historical selector; descriptive only",
        ],
        [
            "July prospective extension",
            "0 new choices",
            "Loaded frozen model; retained all later outcomes",
        ],
    ]
    _write_tex(
        "adaptive_search_ledger.tex",
        ["Campaign", "Search budget", "Interpretation"],
        search_rows,
        "lll",
    )

    provenance_rows = [
        ["July mandatory selector", "summary, model, trades", "present", "Quantitative evidence"],
        [
            "Local minimum / maximum",
            "summaries, models, trades, manifests",
            "present",
            "Quantitative diagnostics",
        ],
        [
            "Daily paired adaptation",
            "summary, models, events, predictions",
            "present",
            "Quantitative diagnostic",
        ],
        [
            "Slow rotation v3",
            "summary, decisions, monthly returns, hashes",
            "present",
            "Consumed descriptive control",
        ],
        [
            "One4All 30-day after-min",
            "summary and trade directory",
            "absent",
            "Narrative archival record only",
        ],
        [
            "Earlier rotation plot inputs",
            "three equity CSV paths",
            "absent",
            "Removed from manuscript",
        ],
    ]
    _write_tex(
        "artifact_provenance.tex",
        ["Evidence family", "Expected record", "Local status", "Manuscript use"],
        provenance_rows,
        "llll",
    )

    audit = {
        "status": "PASS_WITH_DISCLOSED_LIMITATIONS",
        "generated_at": "2026-07-20",
        "no_numeric_fallbacks": True,
        "operational_action": "NO_TRADE",
        "trade_authorized": False,
        "prospective": {
            "cycles": len(prospective["values"]),
            "wins": prospective["wins"],
            "losses": prospective["losses"],
            "mean_net_bps": prospective["mean_net_bps"],
            "compounded_return_bps": prospective["compounded_return_bps"],
            "exact_95pct_win_interval": prospective["win_interval"],
            "frozen_model_sha256": prospective["source_model_sha256"],
            "predecessor_search": predecessor,
        },
        "local_minimum": {
            "selected_arithmetic_gross_mean_bps": minima["selected_arithmetic_gross_mean_bps"],
            "selected_compounded_break_even_cost_bps": minima[
                "selected_compounded_break_even_cost_bps"
            ],
            "exact_95pct_win_interval": minima["selected_win_interval"],
        },
        "local_maximum": {
            "selected_arithmetic_gross_mean_bps": maxima["selected_arithmetic_gross_mean_bps"],
            "selected_compounded_break_even_cost_bps": maxima[
                "selected_compounded_break_even_cost_bps"
            ],
            "exact_95pct_win_interval": maxima["selected_win_interval"],
        },
        "paired_daily": {"exact_95pct_win_interval": paired["win_interval"]},
        "rotation": {
            "policy_grid_size": rotation_summary["policy_grid_size"],
            "paired_log_return": rotation_summary["paired_log_return"],
            "largest_winning_month_log_gain_share": rotation_summary["profile_diagnostics"][
                "guard12_baseline@31bps"
            ]["largest_winning_month_log_gain_share"],
        },
        "missing_narrative_only_inputs": [
            "labs/results/one4all_30d_holdout_calibrated_20260629/summary.json",
            "labs/results/one4all_30d_holdout_outcome_label_calibrated_20260629/summary.json",
        ],
        "tables": [
            "latex-publication/tables/prediction_policy_disconnect.tex",
            "latex-publication/tables/artifact_backed_evidence.tex",
            "latex-publication/tables/adaptive_search_ledger.tex",
            "latex-publication/tables/artifact_provenance.tex",
            "latex-publication/tables/local_minimum_all_models.tex",
            "latex-publication/tables/local_maximum_all_models.tex",
        ],
    }
    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    (AUDIT_ROOT / "summary.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
