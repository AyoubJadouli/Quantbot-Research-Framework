#!/usr/bin/env python3
"""Audit evidence and generate the manuscript's artifact-backed empirical figures.

Missing inputs, hash mismatches, schema drift, row-count changes, and reconciliation
failures are fatal.  The generator contains no fallback performance values.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "latex-publication"
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from publication_empirical_figures import (  # noqa: E402
    plot_evidence_chronology,
    plot_local_extrema_dashboard,
    plot_paired_daily_dashboard,
    plot_prospective_july_dashboard,
    plot_rotation_control_dashboard,
)


def main() -> int:
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("audit_empirical_evidence.py"))],
        cwd=ROOT,
        check=True,
    )
    plot_evidence_chronology()
    plot_prospective_july_dashboard()
    plot_local_extrema_dashboard()
    plot_paired_daily_dashboard()
    plot_rotation_control_dashboard()
    print(f"wrote five fail-closed empirical figure suites to {OUT / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
