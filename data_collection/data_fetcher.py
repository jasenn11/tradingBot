import yfinance as yf
import pandas as pd
from typing import List, Optional
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher:
    def __init__(self):
        self.cache = {}  # Simple cache to avoid repeated API calls

    def fetch_stock_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical stock data from Yahoo Finance.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            interval: Data interval (1d, 1h, etc.)
            
        Returns:
            DataFrame with historical data or None if fetch fails
        """
        cache_key = f"{symbol}_{start_date}_{end_date}_{interval}"
        
        if cache_key in self.cache:
            logger.info(f"Returning cached data for {symbol}")
            return self.cache[cache_key]

        try:
            logger.info(f"Fetching data for {symbol} from {start_date} to {end_date}")
            stock = yf.Ticker(symbol)
            df = stock.history(start=start_date, end=end_date, interval=interval)
            
            if df.empty:
                logger.warning(f"No data found for {symbol}")
                return None
                
            # Basic data validation
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            if not all(col in df.columns for col in required_columns):
                logger.error(f"Missing required columns for {symbol}")
                return None
                
            self.cache[cache_key] = df
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {symbol}: {str(e)}")
            return None

    def fetch_multiple_stocks(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        interval: str = "1d"
    ) -> dict:
        """
        Fetch data for multiple stock symbols.
        
        Returns:
            Dictionary mapping symbols to their respective DataFrames
        """
        return {
            symbol: self.fetch_stock_data(symbol, start_date, end_date, interval)
            for symbol in symbols
        }

    def fetch_market_index(
        self,
        index_symbol: str = "^GSPC",  # S&P 500 by default
        start_date: str = None,
        end_date: str = None
    ) -> Optional[pd.DataFrame]:
        """
        Fetch market index data for reference.
        """
        return self.fetch_stock_data(index_symbol, start_date, end_date)

    @staticmethod
    def get_valid_timerange(years_back: int = 5) -> tuple:
        """
        Get a valid time range for historical data.
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365 * years_back)
        return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")