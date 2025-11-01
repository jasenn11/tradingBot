import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.data_fetcher import DataFetcher
from enhanced_data_processor import EnhancedDataProcessor


def main():
    fetcher = DataFetcher()
    # Use a shorter range for fast testing
    start_date, end_date = fetcher.get_valid_timerange(years_back=1)
    df = fetcher.fetch_stock_data('AAPL', start_date, end_date)
    if df is None:
        print('Failed to fetch data for AAPL')
        return
    
    processor = EnhancedDataProcessor(df)
    try:
        processor.add_advanced_technical_indicators()
        print('Columns added:', len(processor.features))
        print('Sample columns:', processor.features[:20])
        print('Data shape:', processor.df.shape)
        print('NaN counts per column (top 10):')
        print(processor.df.isna().sum().sort_values(ascending=False).head(10))
    except Exception as e:
        import traceback
        print('Error during feature engineering:', e)
        traceback.print_exc()

if __name__ == '__main__':
    main()
