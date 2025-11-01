import pandas as pd
import numpy as np
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.features = []

    def add_technical_indicators(self) -> 'DataProcessor':
        """
        Add technical analysis indicators to the dataset.
        """
        try:
            # Price-based indicators
            self.df['Returns'] = self.df['Close'].pct_change()
            self.df['Log_Returns'] = np.log(self.df['Close'] / self.df['Close'].shift(1))
            
            # Moving averages
            for window in [5, 10, 20, 50, 200]:
                self.df[f'SMA_{window}'] = self.df['Close'].rolling(window=window).mean()
                self.df[f'EMA_{window}'] = self.df['Close'].ewm(span=window).mean()
            
            # Volatility
            self.df['Daily_Volatility'] = self.df['Returns'].rolling(window=20).std()
            
            # Volume indicators
            self.df['Volume_SMA_5'] = self.df['Volume'].rolling(window=5).mean()
            self.df['Volume_Ratio'] = self.df['Volume'] / self.df['Volume_SMA_5']
            
            # Price momentum
            self.df['RSI'] = self._calculate_rsi(self.df['Close'], periods=14)
            
            # Update features list
            self.features = [col for col in self.df.columns if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]
            
            return self
            
        except Exception as e:
            logger.error(f"Error adding technical indicators: {str(e)}")
            raise

    def _calculate_rsi(self, prices: pd.Series, periods: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
        
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def prepare_training_data(
        self,
        target_horizon: int = 5,
        train_size: float = 0.7,
        validation_size: float = 0.15
    ) -> tuple:
        """
        Prepare data for model training.
        
        Args:
            target_horizon: Number of days to look ahead for returns
            train_size: Proportion of data for training
            validation_size: Proportion of data for validation
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        # Create target variable (future returns)
        self.df['Target'] = self.df['Close'].shift(-target_horizon) / self.df['Close'] - 1
        
        # Drop rows with NaN values
        self.df = self.df.dropna()
        
        # Prepare features and target
        X = self.df[self.features]
        y = self.df['Target']
        
        # Split data chronologically
        train_end = int(len(X) * train_size)
        val_end = int(len(X) * (train_size + validation_size))
        
        X_train = X[:train_end]
        X_val = X[train_end:val_end]
        X_test = X[val_end:]
        
        y_train = y[:train_end]
        y_val = y[train_end:val_end]
        y_test = y[val_end:]
        
        return X_train, X_val, X_test, y_train, y_val, y_test

    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return self.features