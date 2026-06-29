from __future__ import annotations
from rich.table import Table
from rich.console import Console

def render_status(summary: dict[str, object]) -> None:
    table = Table(title='Quantbot Paper Status')
    table.add_column('Field'); table.add_column('Value')
    for key in ['state','mode','fidelity_level','orders','fills','total_return_bps','max_drawdown_bps']:
        table.add_row(key, str(summary.get(key, 'n/a')))
    Console().print(table)
