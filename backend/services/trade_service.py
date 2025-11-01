from datetime import datetime
from typing import List, Dict
from models.trade import Trade
import pandas as pd

class TradeService:
    def __init__(self):
        self.db = None

    async def initialize(self):
        """Initialize trade service"""
        # Initialize database connection
        pass

    async def cleanup(self):
        """Cleanup resources"""
        pass

    async def create_trade(self, trade: Trade) -> Trade:
        """Create a new trade"""
        # Save trade to database
        trade_dict = trade.dict()
        result = await self.db.trades.insert_one(trade_dict)
        trade_dict['id'] = str(result.inserted_id)
        return Trade(**trade_dict)

    async def get_trades(self, limit: int = 50) -> List[Trade]:
        """Get historical trades"""
        cursor = self.db.trades.find().sort('entry_time', -1).limit(limit)
        trades = []
        async for document in cursor:
            document['id'] = str(document.pop('_id'))
            trades.append(Trade(**document))
        return trades

    async def update_trade(self, trade_id: str, updates: Dict) -> Trade:
        """Update an existing trade"""
        result = await self.db.trades.update_one(
            {'_id': trade_id},
            {'$set': updates}
        )
        if result.modified_count == 0:
            raise ValueError(f"Trade {trade_id} not found")
        
        trade_dict = await self.db.trades.find_one({'_id': trade_id})
        trade_dict['id'] = str(trade_dict.pop('_id'))
        return Trade(**trade_dict)

    async def get_performance_metrics(self) -> Dict:
        """Calculate trading performance metrics"""
        # Get all completed trades
        cursor = self.db.trades.find({'status': 'CLOSED'})
        trades = []
        async for trade in cursor:
            trades.append(trade)

        if not trades:
            return {
                'total_trades': 0,
                'win_rate': 0,
                'avg_profit': 0,
                'profit_factor': 0
            }

        df = pd.DataFrame(trades)
        
        # Calculate metrics
        total_trades = len(df)
        winning_trades = len(df[df['pnl'] > 0])
        losing_trades = len(df[df['pnl'] < 0])
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        total_profit = df[df['pnl'] > 0]['pnl'].sum()
        total_loss = abs(df[df['pnl'] < 0]['pnl'].sum())
        
        profit_factor = total_profit / total_loss if total_loss != 0 else float('inf')
        
        avg_profit = df['pnl'].mean()
        
        return {
            'total_trades': total_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_profit': avg_profit,
            'total_profit': float(total_profit),
            'total_loss': float(total_loss),
            'largest_win': float(df['pnl'].max()),
            'largest_loss': float(df['pnl'].min()),
            'avg_trade_duration': df['duration'].mean()
        }

    def _calculate_trade_risk(self, trade: Trade) -> float:
        """Calculate risk for a trade"""
        if trade.stop_loss:
            risk = abs(trade.entry_price - trade.stop_loss)
            return (risk / trade.entry_price) * trade.amount
        return 0

    def _validate_trade(self, trade: Trade) -> bool:
        """Validate trade parameters"""
        # Check for required fields
        if not all([trade.symbol, trade.entry_price, trade.direction, trade.amount]):
            return False
        
        # Validate direction
        if trade.direction not in ["LONG", "SHORT"]:
            return False
        
        # Validate prices
        if trade.stop_loss:
            if trade.direction == "LONG" and trade.stop_loss >= trade.entry_price:
                return False
            if trade.direction == "SHORT" and trade.stop_loss <= trade.entry_price:
                return False
        
        if trade.take_profit:
            if trade.direction == "LONG" and trade.take_profit <= trade.entry_price:
                return False
            if trade.direction == "SHORT" and trade.take_profit >= trade.entry_price:
                return False
        
        return True