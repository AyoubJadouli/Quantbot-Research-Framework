#!/usr/bin/env python3
"""Research-only local-maximum model and window comparison."""

from pathlib import Path

from compare_local_minima_models import main

if __name__ == "__main__":
    raise SystemExit(main(Path("config/local-maxima-comparison.research.yaml")))
