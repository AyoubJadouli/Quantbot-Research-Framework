from __future__ import annotations
from pathlib import Path
import json
import pandas as pd
from quantbot.reporting.charts import write_equity_outputs


def build_report(results: str | Path, out: str | Path) -> dict[str, str]:
    res = Path(results); outdir = Path(out); outdir.mkdir(parents=True, exist_ok=True)
    summary_path = res / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    charts = {}
    if (res / 'equity.csv').exists():
        charts = write_equity_outputs(res / 'equity.csv', outdir)
    html = outdir / 'report.html'
    html.write_text(f"""<html><body><h1>Quantbot P0 Report</h1><p><b>Fidelity:</b> {summary.get('fidelity_level','unknown')}</p><p><b>Warning:</b> {summary.get('warning','No profitability claim.')}</p><pre>{json.dumps(summary, indent=2)}</pre></body></html>""", encoding='utf-8')
    summary_json = outdir / 'summary.json'
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    (outdir / 'summary.csv').write_text(pd.DataFrame([summary]).to_csv(index=False), encoding='utf-8')
    return {'html': str(html), 'report_html': str(html), 'summary_json': str(summary_json), **charts}
