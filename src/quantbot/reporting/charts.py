from __future__ import annotations
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def equity_figure(equity: pd.DataFrame):
    fig = go.Figure()
    if not equity.empty:
        fig.add_trace(go.Scatter(x=equity['timestamp'], y=equity['equity'], mode='lines', name='equity'))
    fig.update_layout(title='Equity curve')
    return fig


def drawdown_frame(equity: pd.DataFrame) -> pd.DataFrame:
    if equity.empty:
        return pd.DataFrame(columns=['timestamp','drawdown_bps'])
    peak = equity['equity'].cummax()
    out = equity[['timestamp']].copy()
    out['drawdown_bps'] = (equity['equity'] / peak - 1.0) * 10000.0
    return out


def write_equity_outputs(equity_csv: str | Path, out: str | Path) -> dict[str, str]:
    outdir = Path(out); outdir.mkdir(parents=True, exist_ok=True)
    eq = pd.read_csv(equity_csv) if Path(equity_csv).exists() else pd.DataFrame()
    fig = equity_figure(eq)
    html = outdir / 'equity.html'
    fig.write_html(html)
    png = outdir / 'equity.png'
    plt.figure()
    if not eq.empty:
        plt.plot(eq['equity'])
    plt.title('Equity curve')
    plt.xlabel('event')
    plt.ylabel('equity')
    plt.savefig(png)
    plt.close()
    dd = drawdown_frame(eq)
    dd.to_csv(outdir / 'drawdown.csv', index=False)
    return {'equity_html': str(html), 'equity_png': str(png), 'drawdown_csv': str(outdir / 'drawdown.csv')}
