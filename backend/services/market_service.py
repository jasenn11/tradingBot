import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict
import asyncio
from models.market_data import MarketData

class MarketService:
    def __init__(self):
        from config.settings import Settings
        self.connected = False
        self.data_cache = {}
        self.settings = Settings()
        self.brokers = {
            'pocket_option': {
                'api_key': self.settings.pocket_option_api_key,
                'base_url': 'https://api.pocketoption.com',
            },
            'expert_option': {
                'api_key': self.settings.expert_option_api_key,
                'base_url': 'https://api.expertoption.com',
            }
        }

    async def initialize(self):
        """Initialize market data connections"""
        self.connected = True
        # Initialize broker API connections here

    async def cleanup(self):
        """Cleanup resources"""
        self.connected = False

    async def get_available_markets(self) -> List[str]:
        """Get list of available trading pairs"""
        # Implement broker-specific market fetching
        return ["EURUSD", "GBPUSD", "BTCUSDT"]  # Example

    async def get_historical_data(
        self, symbol: str, timeframe: str, limit: int = 1000, broker: str = 'pocket_option'
    ) -> List[MarketData]:
        """Fetch historical market data from broker API or fallback to mock data"""
        try:
            # Example: Replace with real broker API call
            # url = f"{self.brokers[broker]['base_url']}/v1/history?symbol={symbol}&timeframe={timeframe}&limit={limit}"
            # headers = {"Authorization": f"Bearer {self.brokers[broker]['api_key']}"}
            # async with aiohttp.ClientSession() as session:
            #     async with session.get(url, headers=headers) as resp:
            #         data = await resp.json()
            #         return [MarketData(**item) for item in data['candles']]
            # Fallback to mock data
            import random
            now = datetime.utcnow()
            candles = []
            price = 1.1000
            for i in range(limit):
                open_ = price
                close = open_ + random.uniform(-0.001, 0.001)
                high = max(open_, close) + random.uniform(0, 0.0005)
                low = min(open_, close) - random.uniform(0, 0.0005)
                volume = random.uniform(100, 1000)
                candles.append(MarketData(
                    symbol=symbol,
                    timestamp=now,
                    open=open_,
                    high=high,
                    low=low,
                    close=close,
                    volume=volume,
                    indicators={}
                ))
                now = now - pd.Timedelta(minutes=1)
                price = close
            return candles
        except Exception as e:
            print(f"Error fetching historical data: {e}")
            return []

    async def get_live_data(self, symbol: str, broker: str = 'pocket_option') -> MarketData:
        """Get real-time market data from broker API or fallback to mock data"""
        try:
            # Example: Replace with real broker API call
            # url = f"{self.brokers[broker]['base_url']}/v1/ticker?symbol={symbol}"
            # headers = {"Authorization": f"Bearer {self.brokers[broker]['api_key']}"}
            # async with aiohttp.ClientSession() as session:
            #     async with session.get(url, headers=headers) as resp:
            #         data = await resp.json()
            #         return MarketData(**data['ticker'])
            # Fallback to mock data
            import random
            now = datetime.utcnow()
            price = 1.1000 + random.uniform(-0.001, 0.001)
            open_ = price
            close = open_ + random.uniform(-0.001, 0.001)
            high = max(open_, close) + random.uniform(0, 0.0005)
            low = min(open_, close) - random.uniform(0, 0.0005)
            volume = random.uniform(100, 1000)
            return MarketData(
                symbol=symbol,
                timestamp=now,
                open=open_,
                high=high,
                low=low,
                close=close,
                volume=volume,
                indicators={}
            )
        except Exception as e:
            print(f"Error fetching live data: {e}")
            return None

    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators"""
        # RSI
        data['RSI'] = self._calculate_rsi(data['close'])
        
        # MACD
        data['MACD'], data['Signal'], data['MACD_hist'] = self._calculate_macd(data['close'])
        
        # Bollinger Bands
        data['BB_upper'], data['BB_middle'], data['BB_lower'] = self._calculate_bollinger_bands(data['close'])
        
        # Stochastic Oscillator
        data['Stoch_K'], data['Stoch_D'] = self._calculate_stochastic(data)
        
        # ATR
        data['ATR'] = self._calculate_atr(data)
        # Parabolic SAR
        data['SAR'] = self._calculate_parabolic_sar(data)
        # ADX
        data['ADX'] = self._calculate_adx(data)
        return data

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def _calculate_macd(
        self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
    ) -> tuple:
        """Calculate MACD, Signal line, and MACD histogram"""
        exp1 = prices.ewm(span=fast, adjust=False).mean()
        exp2 = prices.ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line
        return macd, signal_line, histogram

    def _calculate_bollinger_bands(
        self, prices: pd.Series, period: int = 20, std_dev: int = 2
    ) -> tuple:
        """Calculate Bollinger Bands"""
        middle_band = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper_band = middle_band + (std_dev * std)
        lower_band = middle_band - (std_dev * std)
        return upper_band, middle_band, lower_band

    def _calculate_stochastic(
        self, data: pd.DataFrame, k_period: int = 14, d_period: int = 3
    ) -> tuple:
        """Calculate Stochastic Oscillator"""
        low_min = data['low'].rolling(window=k_period).min()
        high_max = data['high'].rolling(window=k_period).max()
        
        k = 100 * ((data['close'] - low_min) / (high_max - low_min))
        d = k.rolling(window=d_period).mean()
        
        return k, d

    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        high = data['high']
        low = data['low']
        close = data['close']
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr

    def _calculate_parabolic_sar(self, data: pd.DataFrame, step=0.02, max_step=0.2) -> pd.Series:
        high = data['high']
        low = data['low']
        sar = [low.iloc[0]]
        ep = high.iloc[0]
        af = step
        long = True
        for i in range(1, len(data)):
            prev_sar = sar[-1]
            if long:
                sar.append(prev_sar + af * (ep - prev_sar))
                if high.iloc[i] > ep:
                    ep = high.iloc[i]
                    af = min(af + step, max_step)
                if low.iloc[i] < sar[-1]:
                    long = False
                    ep = low.iloc[i]
                    af = step
            else:
                sar.append(prev_sar + af * (ep - prev_sar))
                if low.iloc[i] < ep:
                    ep = low.iloc[i]
                    af = min(af + step, max_step)
                if high.iloc[i] > sar[-1]:
                    long = True
                    ep = high.iloc[i]
                    af = step
        return pd.Series(sar, index=data.index)

    def _calculate_adx(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        high = data['high']
        low = data['low']
        close = data['close']
        plus_dm = high.diff()
        minus_dm = low.diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).sum() / atr)
        minus_di = 100 * (abs(minus_dm).rolling(window=period).sum() / atr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        return adx