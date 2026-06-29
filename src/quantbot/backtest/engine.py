from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Literal

from quantbot.adapters.replay.recorder import read_events
from quantbot.application.services.approval import ApprovalService
from quantbot.backtest.metrics import max_drawdown
from quantbot.backtest.results import BacktestResult
from quantbot.config.schema import AppConfig
from quantbot.data.features import events_to_frame
from quantbot.domain.account import AccountState, AssetBalance
from quantbot.domain.money import ZERO
from quantbot.domain.orders import OrderStatus
from quantbot.execution.paper_broker import PaperBroker
from quantbot.risk.limits import RuntimeRiskState
from quantbot.strategy.meta_labeled import MetaLabeledStrategy
from quantbot.strategy.transparent_baseline import VolatilityBreakoutBaseline


def _account(config: AppConfig) -> AccountState:
    acc = AccountState(quote_asset=config.quote_asset)
    acc.balances[config.quote_asset] = AssetBalance(config.quote_asset, config.starting_quote, config.starting_quote)
    acc.balances[config.base_asset] = AssetBalance(config.base_asset, ZERO, ZERO)
    acc.high_water_equity = config.starting_quote
    return acc


def run_backtest(
    config: AppConfig,
    events_path: str | Path,
    out: str | Path,
    model=None,
    mode: Literal['rules','ml']='rules',
    broker_fault_mode: str = 'none',
    include_detail_json: bool = True,
    include_csv: bool = True,
    strategy_override=None,
) -> BacktestResult:
    events = read_events(events_path)
    df = events_to_frame(events)
    if mode == "ml" and model is not None and not df.empty:
        df = df.copy()
        df["_meta_probability"] = model.predict_frame(df)
        if hasattr(model, "threshold_frame"):
            df["_meta_threshold"] = model.threshold_frame(df, df["_meta_probability"])
    account = _account(config)
    broker = PaperBroker(account, config.base_asset, fault_mode=broker_fault_mode)
    approval = ApprovalService(config)
    if strategy_override is not None:
        strategy = strategy_override
    else:
        base = VolatilityBreakoutBaseline(config.strategy, config.symbol)
        strategy = MetaLabeledStrategy(base, model, config.ml.abstention_probability) if mode == 'ml' and model is not None else base
    equity_rows: list[dict[str, object]] = []
    order_rows: list[dict[str, object]] = []
    fill_rows: list[dict[str, object]] = []
    decision_rows: list[dict[str, object]] = []
    abstentions: list[dict[str, object]] = []
    runtime = RuntimeRiskState()
    orders_used = 0
    last_price = Decimal('0')
    for i, row in df.iterrows():
        base_bal = account.ensure(config.base_asset)
        has_position = base_bal.defensible_available() > Decimal('0.000000')
        row = row.copy()
        row['position_qty'] = str(base_bal.defensible_available())
        last_price = Decimal(str(row.get('close', 0)))
        signal = strategy.propose(row, has_position)
        if signal.abstain:
            abstentions.append({'timestamp': str(row['timestamp']), 'reason': ';'.join(signal.abstention_reasons), 'strength_bps': str(signal.strength_bps)})
        runtime = RuntimeRiskState(open_positions=1 if has_position else 0, orders_used=orders_used)
        result = approval.approve(signal, row, account, runtime)
        for d in result.decisions:
            decision_rows.append({'timestamp': str(row['timestamp']), 'gate': d.gate, 'approved': d.approved, 'reason': d.reason, 'details': d.details})
        if result.approved_order is not None:
            status = broker.submit_paper_order(result.approved_order)
            orders_used += 1
            order_rows.append({'timestamp': str(row['timestamp']), 'client_order_id': result.approved_order.intent.client_order_id, 'side': result.approved_order.intent.side.value, 'qty': str(result.approved_order.intent.quantity), 'price': str(result.approved_order.intent.limit_price), 'status': status.value, 'net_edge_bps': str(result.approved_order.intent.expected_net_edge_bps)})
            for fill in broker.fills_for(result.approved_order.intent.client_order_id):
                fill_rows.append({'timestamp': fill.filled_at.isoformat(), 'client_order_id': fill.client_order_id, 'side': fill.side.value, 'qty': str(fill.quantity), 'price': str(fill.price), 'commission': str(fill.commission)})
            if status == OrderStatus.UNKNOWN:
                account.unreconciled = True
        equity = account.equity({config.base_asset: last_price})
        equity_rows.append({'timestamp': str(row['timestamp']), 'equity': float(equity), 'quote': float(account.ensure(config.quote_asset).settled_total), 'base': float(account.ensure(config.base_asset).settled_total), 'price': float(last_price)})
    start_equity = float(config.starting_quote)
    end_equity = equity_rows[-1]['equity'] if equity_rows else start_equity
    no_trade_return_bps = 0.0
    buy_hold_bps = 0.0
    if len(df) > 1:
        buy_hold_bps = float((df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 10000)
    summary = {
        'fidelity_level': config.fidelity,
        'mode': mode,
        'start_equity': start_equity,
        'end_equity': end_equity,
        'total_return_bps': (end_equity / start_equity - 1) * 10000 if start_equity else 0,
        'max_drawdown_bps': max_drawdown([float(x['equity']) for x in equity_rows]),
        'turnover_quote': float(account.turnover_quote),
        'orders': len(order_rows),
        'fills': len(fill_rows),
        'unknown_status_count': sum(1 for row in order_rows if row.get('status') == 'UNKNOWN'),
        'rejected_order_count': sum(1 for row in order_rows if row.get('status') == 'REJECTED'),
        'decisions': len(decision_rows),
        'abstentions': len(abstentions),
        'no_trade_return_bps': no_trade_return_bps,
        'buy_hold_return_bps': buy_hold_bps,
        'warning': 'Replay/paper result only; not evidence of live profitability.',
    }
    result = BacktestResult(summary, equity_rows, order_rows, fill_rows, decision_rows, abstentions)
    result.write(out, include_detail_json=include_detail_json, include_csv=include_csv)
    return result
