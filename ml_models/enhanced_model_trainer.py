"""
Enhanced model trainer with LSTM support and ensemble methods.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
import joblib
import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.data_fetcher import DataFetcher
from enhanced_data_processor import EnhancedDataProcessor

logger = logging.getLogger(__name__)

class EnhancedModelTrainer:
    def __init__(self, symbols: list, model_dir: str = 'models'):
        self.symbols = symbols
        self.model_dir = model_dir
        self.fetcher = DataFetcher()
        os.makedirs(model_dir, exist_ok=True)

    def create_lstm_model(self, input_shape: tuple) -> keras.Sequential:
        """Create LSTM model for sequence prediction"""
        model = keras.Sequential([
            keras.layers.LSTM(100, input_shape=input_shape, return_sequences=True),
            keras.layers.Dropout(0.2),
            keras.layers.LSTM(50, return_sequences=False),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(25, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model

    def prepare_data(self, symbol: str) -> Tuple:
        """Fetch and prepare data for a single symbol"""
        # Get 5 years of historical data
        start_date, end_date = self.fetcher.get_valid_timerange(years_back=5)
        
        # Fetch stock data
        df = self.fetcher.fetch_stock_data(symbol, start_date, end_date)
        if df is None:
            raise ValueError(f"Failed to fetch data for {symbol}")

        # Process data and add technical indicators
        processor = EnhancedDataProcessor(df)
        processor.add_advanced_technical_indicators()

        # Prepare both traditional and LSTM data
        traditional_data = processor.prepare_training_data(
            target_horizon=5,
            train_size=0.7,
            validation_size=0.15
        )
        
        lstm_data = processor.prepare_lstm_data(
            sequence_length=60,
            target_horizon=5,
            train_size=0.7,
            val_size=0.15
        )
        
        return traditional_data, lstm_data

    def train_model(self, symbol: str):
        """Train models for a single symbol"""
        logger.info(f"Training models for {symbol}")
        
        try:
            # Prepare data
            traditional_data, lstm_data = self.prepare_data(symbol)
            (X_train, X_val, X_test, y_train, y_val, y_test, features) = traditional_data
            (X_train_seq, X_val_seq, X_test_seq, y_train_seq, y_val_seq, y_test_seq, 
             seq_features, seq_scaler) = lstm_data
            
            # Scale features for traditional models
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)

            # Convert regression targets to classification
            y_train_class = (y_train > 0).astype(int)
            y_val_class = (y_val > 0).astype(int)
            y_test_class = (y_test > 0).astype(int)

            # Train traditional models with GridSearch
            rf_model, rf_best_params = self._train_random_forest(
                X_train_scaled, y_train_class, X_val_scaled, y_val_class)
            
            xgb_model, xgb_best_params = self._train_xgboost(
                X_train_scaled, y_train_class, X_val_scaled, y_val_class)
            
            # Train LSTM model
            lstm_model, lstm_history = self._train_lstm(
                X_train_seq, y_train_seq, X_val_seq, y_val_seq)
            
            # Create ensemble
            ensemble = VotingClassifier(
                estimators=[
                    ('rf', rf_model),
                    ('xgb', xgb_model)
                ],
                voting='soft'
            )
            
            ensemble.fit(X_train_scaled, y_train_class)
            
            # Evaluate all models
            models_eval = self._evaluate_models(
                rf_model, xgb_model, lstm_model, ensemble,
                X_train_scaled, X_val_scaled, X_test_scaled,
                X_train_seq, X_val_seq, X_test_seq,
                y_train_class, y_val_class, y_test_class,
                y_train_seq, y_val_seq, y_test_seq
            )
            
            # Select best model based on validation accuracy
            best_model_name = max(models_eval.items(), key=lambda x: x[1]['val_accuracy'])[0]
            
            # Save models and metadata
            saved_paths = self._save_models(
                symbol,
                {
                    'random_forest': rf_model,
                    'xgboost': xgb_model,
                    'lstm': lstm_model,
                    'ensemble': ensemble
                },
                {
                    'traditional': scaler,
                    'sequence': seq_scaler
                },
                models_eval,
                {
                    'random_forest': rf_best_params,
                    'xgboost': xgb_best_params,
                    'features': features,
                    'sequence_features': seq_features
                }
            )
            
            return {
                'symbol': symbol,
                'models_evaluation': models_eval,
                'best_model': best_model_name,
                'saved_paths': saved_paths
            }
            
        except Exception as e:
            logger.error(f"Error training models for {symbol}: {str(e)}")
            raise

    def _train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest with GridSearch"""
        params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2, 4]
        }
        
        rf = GridSearchCV(
            RandomForestClassifier(random_state=42, n_jobs=-1),
            params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        
        rf.fit(X_train, y_train)
        return rf.best_estimator_, rf.best_params_

    def _train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost with GridSearch"""
        params = {
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'n_estimators': [100, 200],
            'min_child_weight': [1, 3],
            'subsample': [0.8, 1.0]
        }
        
        xgb_model = GridSearchCV(
            xgb.XGBClassifier(random_state=42, n_jobs=-1),
            params,
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        
        xgb_model.fit(X_train, y_train)
        return xgb_model.best_estimator_, xgb_model.best_params_

    def _train_lstm(self, X_train, y_train, X_val, y_val):
        """Train LSTM model"""
        model = self.create_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=50,
            batch_size=32,
            callbacks=[early_stopping],
            verbose=0
        )
        
        return model, history

    def _evaluate_models(self, rf_model, xgb_model, lstm_model, ensemble,
                        X_train, X_val, X_test, X_train_seq, X_val_seq, X_test_seq,
                        y_train, y_val, y_test, y_train_seq, y_val_seq, y_test_seq):
        """Evaluate all models"""
        evaluations = {}
        
        # Evaluate traditional models
        for name, model in [
            ('random_forest', rf_model),
            ('xgboost', xgb_model),
            ('ensemble', ensemble)
        ]:
            train_acc = model.score(X_train, y_train)
            val_acc = model.score(X_val, y_val)
            test_acc = model.score(X_test, y_test)
            
            evaluations[name] = {
                'train_accuracy': float(train_acc),
                'val_accuracy': float(val_acc),
                'test_accuracy': float(test_acc)
            }
        
        # Evaluate LSTM
        evaluations['lstm'] = {
            'train_accuracy': float(lstm_model.evaluate(X_train_seq, y_train_seq, verbose=0)[1]),
            'val_accuracy': float(lstm_model.evaluate(X_val_seq, y_val_seq, verbose=0)[1]),
            'test_accuracy': float(lstm_model.evaluate(X_test_seq, y_test_seq, verbose=0)[1])
        }
        
        return evaluations

    def _save_models(self, symbol, models, scalers, evaluations, metadata):
        """Save all models and their metadata"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_path = os.path.join(self.model_dir, f"{symbol}_{timestamp}")
        
        saved_paths = {}
        
        # Save traditional models
        for name, model in models.items():
            if name != 'lstm':
                model_path = f"{base_path}_{name}_model.joblib"
                joblib.dump(model, model_path)
                saved_paths[f"{name}_model"] = model_path
        
        # Save LSTM model
        lstm_path = f"{base_path}_lstm_model"
        models['lstm'].save(lstm_path)
        saved_paths['lstm_model'] = lstm_path
        
        # Save scalers
        for name, scaler in scalers.items():
            scaler_path = f"{base_path}_{name}_scaler.joblib"
            joblib.dump(scaler, scaler_path)
            saved_paths[f"{name}_scaler"] = scaler_path
        
        # Save metadata
        metadata_path = f"{base_path}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump({
                'symbol': symbol,
                'timestamp': timestamp,
                'evaluations': evaluations,
                'metadata': metadata
            }, f, indent=2)
        
        saved_paths['metadata'] = metadata_path
        return saved_paths

    def train_all_models(self):
        """Train models for all symbols"""
        results = []
        for symbol in self.symbols:
            try:
                result = self.train_model(symbol)
                results.append(result)
            except Exception as e:
                logger.error(f"Skipping {symbol} due to error: {str(e)}")
                continue
        return results

def main():
    # Define symbols to train models for
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']
    
    # Initialize trainer
    trainer = EnhancedModelTrainer(symbols, model_dir='trained_models')
    
    # Train all models
    try:
        results = trainer.train_all_models()
        
        # Print comprehensive summary
        logger.info("\n=== Training Summary ===")
        
        for result in results:
            symbol = result['symbol']
            eval_data = result['models_evaluation']
            best_model = result['best_model']
            
            logger.info(f"\nResults for {symbol}:")
            logger.info(f"Best Model: {best_model}")
            
            # Compare model performances
            logger.info("\nModel Performances (Test Accuracy):")
            for model_name, metrics in eval_data.items():
                logger.info(f"{model_name}: {metrics['test_accuracy']:.4f}")
            
            logger.info(f"\nModel artifacts saved in: {result['saved_paths']['metadata']}")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
