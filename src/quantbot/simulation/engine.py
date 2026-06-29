from __future__ import annotations
from pathlib import Path
from quantbot.backtest.engine import run_backtest
from quantbot.config.schema import AppConfig
import json

def run_simulation(config: AppConfig, events_path: str | Path, out: str | Path) -> dict[str, object]:
    result = run_backtest(config, events_path, out, mode='rules', broker_fault_mode='mixed')
    summary = dict(result.summary)
    summary['mode'] = 'fault_injected_paper'
    summary['fault_profile'] = 'synthetic_mixed_faults'
    summary['paper_broker_fidelity'] = config.fidelity
    summary['fault_injections'] = ['partial_fill', 'missed_fill', 'rejected_order', 'unknown_status', 'latency_spike']
    p = Path(out); p.mkdir(parents=True, exist_ok=True)
    (p / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True), encoding='utf-8')
    return summary
