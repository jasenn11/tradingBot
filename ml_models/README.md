# ML Model Training

This directory contains scripts and instructions for training machine learning models used by the trading bot.

## Steps

1. Prepare historical candle data as `historical_candles.csv`.
2. Run `train_model.py` to train and save the model and scaler.
3. Place the resulting `rf_model.joblib` and `scaler.joblib` in this directory.
4. Update the backend to load these files for predictions.

## Features Used
- Price change
- Price volatility
- RSI
- MACD histogram
- Bollinger Bands position
- Stochastic Oscillator
- Volume change

## Output
- `rf_model.joblib`: Trained RandomForest model
- `scaler.joblib`: Feature scaler
