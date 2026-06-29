from __future__ import annotations
from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry, generate_latest

REGISTRY = CollectorRegistry()
ORDERS = Counter('quantbot_orders_total', 'Paper orders', registry=REGISTRY)
FILLS = Counter('quantbot_fills_total', 'Paper fills', registry=REGISTRY)
REJECTS = Counter('quantbot_rejects_total', 'Paper rejects', registry=REGISTRY)
RISK_DENIALS = Counter('quantbot_risk_denials_total', 'Risk denials', registry=REGISTRY)
COMPLIANCE_DENIALS = Counter('quantbot_compliance_denials_total', 'Compliance denials', registry=REGISTRY)
DATA_FRESHNESS = Gauge('quantbot_market_data_freshness_seconds', 'Market data freshness', registry=REGISTRY)
UNKNOWN_ORDERS = Gauge('quantbot_unknown_orders', 'Unknown orders', registry=REGISTRY)
LATENCY = Histogram('quantbot_latency_seconds', 'Latency histogram', registry=REGISTRY)
PNL = Gauge('quantbot_pnl_quote', 'PnL quote', registry=REGISTRY)
DRAWDOWN = Gauge('quantbot_drawdown_bps', 'Drawdown bps', registry=REGISTRY)

def prometheus_text() -> bytes:
    return generate_latest(REGISTRY)
