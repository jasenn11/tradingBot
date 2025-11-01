from pydantic import BaseModel
from datetime import datetime
from typing import Optional, List

class MarketData(BaseModel):
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    indicators: dict  # Store calculated indicators