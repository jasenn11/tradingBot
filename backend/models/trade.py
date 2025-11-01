from pydantic import BaseModel
from datetime import datetime
from typing import Optional

class Trade(BaseModel):
    symbol: str
    entry_time: datetime
    entry_price: float
    direction: str  # "LONG" or "SHORT"
    amount: float
    duration: int  # in seconds
    stop_loss: Optional[float]
    take_profit: Optional[float]
    exit_time: Optional[datetime]
    exit_price: Optional[float]
    status: str  # "OPEN", "CLOSED", "CANCELLED"
    pnl: Optional[float]
    confidence_score: float
    strategy_name: str