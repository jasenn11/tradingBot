from data_fetcher import DataFetcher
from data_processor import DataProcessor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    # Initialize data fetcher
    fetcher = DataFetcher()
    
    # Get default time range (5 years of historical data)
    start_date, end_date = fetcher.get_valid_timerange()
    
    # Example symbols (you can modify this list)
    symbols = ['AAPL', 'MSFT', 'GOOGL']
    
    for symbol in symbols:
        # Fetch data
        df = fetcher.fetch_stock_data(symbol, start_date, end_date)
        if df is None:
            logger.error(f"Failed to fetch data for {symbol}")
            continue
            
        # Process data
        processor = DataProcessor(df)
        try:
            # Add technical indicators
            processor.add_technical_indicators()
            
            # Prepare training data
            X_train, X_val, X_test, y_train, y_val, y_test = processor.prepare_training_data()
            
            logger.info(f"Successfully prepared training data for {symbol}")
            logger.info(f"Training set shape: {X_train.shape}")
            logger.info(f"Features used: {processor.get_feature_names()}")
            
        except Exception as e:
            logger.error(f"Error processing data for {symbol}: {str(e)}")
            continue

if __name__ == "__main__":
    main()