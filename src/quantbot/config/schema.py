from __future__ import annotations

from decimal import Decimal
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Mode(str, Enum):
    offline_synthetic = "offline_synthetic"
    offline_replay = "offline_replay"
    live_public_data_paper = "live_public_data_paper"
    binance_spot_testnet = "binance_spot_testnet"


class ShariaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy_mode: str = "research_only_no_orders"
    screening_file: Path = Path("config/asset-screening.example.yaml")


class RiskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_expected_net_edge_bps: Decimal = Decimal("8")
    max_position_value: Decimal = Decimal("200")
    max_asset_concentration_pct: Decimal = Decimal("25")
    max_concurrent_positions: int = 1
    max_order_notional: Decimal = Decimal("50")
    max_daily_realized_loss: Decimal = Decimal("20")
    max_session_loss: Decimal = Decimal("30")
    max_drawdown_pct: Decimal = Decimal("10")
    trailing_capital_floor: Decimal = Decimal("800")
    max_consecutive_losses: int = 3
    max_turnover_quote: Decimal = Decimal("1000")
    cooldown_events_after_loss: int = 5
    stale_data_seconds: int = 30
    spread_blowout_bps: Decimal = Decimal("25")
    volatility_shock_bps: Decimal = Decimal("250")
    experiment_order_budget: int = 25


class CostConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preset: str = "base_conservative"
    maker_fee_bps: Decimal = Decimal("10")
    taker_fee_bps: Decimal = Decimal("10")
    fee_floor_bps: Decimal = Decimal("10")
    slippage_bps: Decimal = Decimal("2")
    latency_bps: Decimal = Decimal("2")
    missed_fill_bps: Decimal = Decimal("2")
    queue_uncertainty_bps: Decimal = Decimal("3")
    adverse_selection_bps: Decimal = Decimal("4")
    cancellation_delay_bps: Decimal = Decimal("1")
    rejection_bps: Decimal = Decimal("1")
    safety_margin_bps: Decimal = Decimal("5")
    use_discount: bool = False


class StrategyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    breakout_lookback: int = 20
    momentum_threshold_bps: Decimal = Decimal("12")
    exit_momentum_bps: Decimal = Decimal("-6")
    max_relative_spread_bps: Decimal = Decimal("20")
    min_dollar_volume: Decimal = Decimal("1000")
    max_volatility_bps: Decimal = Decimal("180")
    min_volatility_bps: Decimal = Decimal("2")
    order_notional: Decimal = Decimal("25")


class MLConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    abstention_probability: float = Field(default=0.6, ge=0.0, le=1.0)
    random_seed: int = 42


class SupervisorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str = "disabled"
    timeout_seconds: float = 2.0
    retry_budget: int = 0
    api_key: SecretStr | None = None
    oca_config_path: Path = Path("~/cache/OCAStarter/config.yaml")
    oca_token_path: Path = Path("~/cache/OCAStarter/token.json")
    oca_timeout_seconds: float = 300.0


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Mode = Mode.offline_replay
    fidelity: str = "L1_TRADES_TOP_OF_BOOK"
    symbol: str = "BTCUSDT"
    quote_asset: str = "USDT"
    base_asset: str = "BTC"
    starting_quote: Decimal = Decimal("1000.00")
    ledger_path: Path = Path("labs/results/demo.sqlite3")
    panic_token: str = "local-dev-panic-token"
    sharia: ShariaConfig = Field(default_factory=ShariaConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    cost: CostConfig = Field(default_factory=CostConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    ml: MLConfig = Field(default_factory=MLConfig)
    supervisor: SupervisorConfig = Field(default_factory=SupervisorConfig)
