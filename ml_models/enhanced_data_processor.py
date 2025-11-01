"""
Enhanced data processor with advanced technical indicators and deep learning support.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class EnhancedDataProcessor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.features = []
        self.feature_sets = {}

    def add_advanced_technical_indicators(self) -> 'EnhancedDataProcessor':
        """Add advanced technical indicators"""
        try:
            # Basic price indicators
            self.df['Returns'] = self.df['Close'].pct_change()
            self.df['Log_Returns'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
            
            # Trend indicators
            windows = [5, 10, 20, 50, 200]
            # First compute all moving averages (so later comparisons are safe)
            for window in windows:
                self.df[f'SMA_{window}'] = self.df['Close'].rolling(window=window).mean()
                self.df[f'EMA_{window}'] = self.df['Close'].ewm(span=window).mean()

            # Now compute distance-from-MA and MA crosses using all SMAs available
            for window in windows:
                self.df[f'Distance_MA_{window}'] = (
                    (self.df['Close'] - self.df[f'SMA_{window}']) / self.df[f'SMA_{window}']
                )

            # MA Cross signals (compare each shorter MA to longer ones)
            for i, window in enumerate(windows[:-1]):
                for longer in windows[i+1:]:
                    self.df[f'MA_Cross_{window}_{longer}'] = (
                        self.df[f'SMA_{window}'] > self.df[f'SMA_{longer}']
                    ).astype(float)

            # Volatility indicators
            for window in [5, 10, 20, 50]:
                self.df[f'Volatility_{window}'] = self.df['Returns'].rolling(window=window).std()
                self.df[f'ATR_{window}'] = self._calculate_atr(window)
                
            # Volume indicators
            self.df['Volume_SMA_5'] = self.df['Volume'].rolling(window=5).mean()
            self.df['Volume_Ratio'] = self.df['Volume'] / self.df['Volume_SMA_5']
            self.df['OBV'] = self._calculate_obv()
            
            # Momentum indicators
            self.df['RSI'] = self._calculate_rsi(14)
            self.df['MACD'], self.df['MACD_Signal'] = self._calculate_macd()
            
            # Volatility Regime
            self.df['Volatility_Regime'] = self._calculate_volatility_regime()
            
            # Price patterns
            self.df['Higher_Highs'] = self._identify_higher_highs()
            self.df['Lower_Lows'] = self._identify_lower_lows()
            
            # Update feature lists
            self._update_feature_sets()
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
            raise

    def _calculate_atr(self, window: int) -> pd.Series:
        """Calculate Average True Range"""
        high = self.df['High']
        low = self.df['Low']
        close = self.df['Close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        return tr.rolling(window=window).mean()

    def _calculate_obv(self) -> pd.Series:
        """Calculate On-Balance Volume"""
        # Use a robust vectorized calculation to avoid index/length alignment issues
        price_diff = self.df['Close'].diff().fillna(0)
        # sign: 1 for up, -1 for down, 0 for no change
        sign = price_diff.apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        obv = (sign * self.df['Volume']).cumsum()
        return obv

    def _calculate_rsi(self, periods: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = self.df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
        
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def _calculate_macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series]:
        """Calculate MACD and Signal line"""
        exp1 = self.df['Close'].ewm(span=fast).mean()
        exp2 = self.df['Close'].ewm(span=slow).mean()
        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal).mean()
        return macd, signal_line

    def _calculate_volatility_regime(self, window: int = 20) -> pd.Series:
        """Identify volatility regime"""
        volatility = self.df['Returns'].rolling(window=window).std()
        high_vol = volatility > volatility.rolling(window=252).mean()
        return high_vol.astype(int)

    def _identify_higher_highs(self, window: int = 20) -> pd.Series:
        """Identify higher highs pattern"""
        highs = self.df['High'].rolling(window=window).max()
        return (highs > highs.shift()).astype(int)

    def _identify_lower_lows(self, window: int = 20) -> pd.Series:
        """Identify lower lows pattern"""
        lows = self.df['Low'].rolling(window=window).min()
        return (lows < lows.shift()).astype(int)

    def _update_feature_sets(self):
        """Update feature sets for different training strategies"""
        self.feature_sets = {
            'trend': [col for col in self.df.columns if 'SMA_' in col or 'EMA_' in col or 'Distance_MA_' in col],
            'momentum': [col for col in self.df.columns if 'RSI' in col or 'MACD' in col],
            'volatility': [col for col in self.df.columns if 'Volatility_' in col or 'ATR_' in col],
            'volume': [col for col in self.df.columns if 'Volume_' in col or 'OBV' in col],
            'patterns': ['Higher_Highs', 'Lower_Lows']
        }
        
        # All features except the basic OHLCV
        self.features = [col for col in self.df.columns 
                        if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]

    def prepare_lstm_data(
        self,
        sequence_length: int = 60,
        target_horizon: int = 5,
        train_size: float = 0.7,
        val_size: float = 0.15
    ) -> tuple:
        """Prepare data for LSTM model"""
        # Create sequences
        data = self.df[self.features].fillna(0)
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)
        
        X, y = [], []
        for i in range(len(data_scaled) - sequence_length - target_horizon + 1):
            X.append(data_scaled[i:(i + sequence_length)])
            # Target is the price direction after target_horizon days
            future_return = (
                self.df['Close'].iloc[i + sequence_length + target_horizon - 1] /
                self.df['Close'].iloc[i + sequence_length - 1] - 1
            )
            y.append(1 if future_return > 0 else 0)
            
        X = np.array(X)
        y = np.array(y)
        
        # Split data
        train_end = int(len(X) * train_size)
        val_end = int(len(X) * (train_size + val_size))
        
        X_train = X[:train_end]
        X_val = X[train_end:val_end]
        X_test = X[val_end:]
        
        y_train = y[:train_end]
        y_val = y[train_end:val_end]
        y_test = y[val_end:]
        
        return (X_train, X_val, X_test, y_train, y_val, y_test, 
                self.features, scaler)

    def prepare_training_data(
        self,
        target_horizon: int = 5,
        train_size: float = 0.7,
        validation_size: float = 0.15
    ) -> tuple:
        """Prepare data for traditional ML models"""
        # Basic feature engineering is done in add_technical_indicators
        features_df = self.df[self.features].fillna(0)
        
        # Calculate future returns for target
        future_returns = self.df['Close'].shift(-target_horizon) / self.df['Close'] - 1
        
        # Remove rows with NaN targets
        valid_indices = ~future_returns.isna()
        X = features_df[valid_indices]
        y = future_returns[valid_indices]
        
        # Split data chronologically
        train_end = int(len(X) * train_size)
        val_end = int(len(X) * (train_size + validation_size))
        
        X_train = X[:train_end]
        X_val = X[train_end:val_end]
        X_test = X[val_end:]
        
        y_train = y[:train_end]
        y_val = y[train_end:val_end]
        y_test = y[val_end:]
        
        return X_train, X_val, X_test, y_train, y_val, y_test, self.features
