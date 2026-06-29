from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class PublicStreamConfig:
    stream_base: str = 'wss://data-stream.binance.vision'
    rest_public_base: str = 'https://data-api.binance.vision'

class BinancePublicDataAdapter:
    """Public-data-only scaffold. It cannot submit orders and has no private endpoints."""

    def __init__(self, config: PublicStreamConfig | None = None) -> None:
        self.config = config or PublicStreamConfig()

    def stream_names(self, symbol: str) -> list[str]:
        s = symbol.lower()
        return [f'{s}@aggTrade', f'{s}@bookTicker', f'{s}@depth@100ms']

    def supports_orders(self) -> bool:
        return False
