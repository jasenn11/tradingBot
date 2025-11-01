"""Short LSTM training script used for verification.
Performs a small training run (few epochs) for one symbol and saves the model.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from data_collection.data_fetcher import DataFetcher
from enhanced_data_processor import EnhancedDataProcessor
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = 'trained_models'
os.makedirs(MODEL_DIR, exist_ok=True)


def build_lstm(input_shape):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam

    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(32))
    model.add(Dropout(0.2))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def main(symbol='AAPL'):
    fetcher = DataFetcher()
    # Use 1 year range to keep things fast
    start_date, end_date = fetcher.get_valid_timerange(years_back=1)
    logger.info(f"Fetching {symbol} from {start_date} to {end_date}")
    df = fetcher.fetch_stock_data(symbol, start_date, end_date)
    if df is None:
        logger.error('Failed to fetch data')
        return

    processor = EnhancedDataProcessor(df)
    processor.add_advanced_technical_indicators()

    # Prepare LSTM sequences
    X_train, X_val, X_test, y_train, y_val, y_test, features, scaler = processor.prepare_lstm_data(
        sequence_length=30, target_horizon=3, train_size=0.7, val_size=0.15)

    logger.info(f"Sequence shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

    if len(X_train) < 10:
        logger.error('Not enough training sequences to run LSTM short test; need at least 10')
        return

    model = build_lstm(input_shape=(X_train.shape[1], X_train.shape[2]))
    early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

    # Short run for verification
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=16,
        callbacks=[early],
        verbose=1
    )

    # Evaluate quickly
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"LSTM test accuracy: {acc:.4f}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = os.path.join(MODEL_DIR, f"{symbol}_lstm_short_{timestamp}")
    model.save(model_path)
    logger.info(f"Saved LSTM model to {model_path}")


if __name__ == '__main__':
    main()
