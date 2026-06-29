from pathlib import Path
required=['README.md','docs/research/feasibility-report.md','DELIVERY_REPORT.md']
missing=[p for p in required if not Path(p).exists()]
print({'missing': missing})
raise SystemExit(1 if missing else 0)
