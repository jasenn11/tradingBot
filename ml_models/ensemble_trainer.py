import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import xgboost as xgb
from tensorflow import keras
import joblib
from datetime import datetime
import os
import logging
from enhanced_data_processor import EnhancedDataProcessor
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnsembleTrainer:
    def __init__(self, symbol, lstm_model_path=None):
        self.symbol = symbol
        self.lstm_model_path = lstm_model_path
        self.data_processor = None  # Will be initialized when data is loaded
        
        # Initialize classical models
        self.rf = RandomForestClassifier(n_estimators=100, random_state=42)
        self.xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        
        # Load LSTM model if provided
        self.lstm_model = None
        if lstm_model_path:
            self.lstm_model = keras.models.load_model(lstm_model_path)
    
    def prepare_classical_features(self, X_seq):
        """Convert sequence data to classical format by taking last timestep"""
        return X_seq[:, -1, :]  # Take last timestep features
    
    def train_classical_models(self, X_train_seq, y_train):
        """Train RF and XGBoost models"""
        X_train_flat = self.prepare_classical_features(X_train_seq)
        
        logger.info("Training Random Forest...")
        self.rf.fit(X_train_flat, y_train)
        
        logger.info("Training XGBoost...")
        self.xgb.fit(X_train_flat, y_train)
    
    def get_lstm_predictions(self, X_seq):
        """Get LSTM predictions if model is available"""
        if self.lstm_model is None:
            return None
        return self.lstm_model.predict(X_seq)
    
    def train_ensemble(self, train_start_date, train_end_date):
        """Train the full ensemble"""
        # Prepare data
        logger.info(f"Preparing data for {self.symbol}")
        import sys
        sys.path.append('..')
        from data_collection.data_fetcher import DataFetcher
        
        # Fetch data
        fetcher = DataFetcher()
        df = fetcher.fetch_stock_data(self.symbol, train_start_date, train_end_date)
        
        # Initialize data processor with fetched data
        self.data_processor = EnhancedDataProcessor(df)
        # Process data using the consistent methods from enhanced_data_processor
        self.data_processor.add_advanced_technical_indicators()
        # Prepare LSTM sequences with splits handled by the processor
        X_train, X_val, X_test, y_train, y_val, y_test, features, scaler = self.data_processor.prepare_lstm_data(
            sequence_length=30,
            target_horizon=5,
            train_size=0.7,
            val_size=0.15
        )
        
        # Data already split by prepare_lstm_data
        X_train_seq = X_train
        X_val_seq = X_val
        X_test_seq = X_test
        # y_train, y_val, y_test are returned by prepare_lstm_data above
        
        # Train classical models
        self.train_classical_models(X_train_seq, y_train)
        
        # Prepare predictions for validation set
        X_val_flat = self.prepare_classical_features(X_val_seq)
        
        val_predictions = {
            'rf': self.rf.predict_proba(X_val_flat)[:, 1],
            'xgb': self.xgb.predict_proba(X_val_flat)[:, 1]
        }
        
        if self.lstm_model:
            val_predictions['lstm'] = self.get_lstm_predictions(X_val_seq).flatten()
        
        # Simple weighted average ensemble
        weights = {'rf': 0.3, 'xgb': 0.3, 'lstm': 0.4} if self.lstm_model else {'rf': 0.5, 'xgb': 0.5}
        ensemble_val_preds = np.zeros(len(y_val))
        
        for model_name, preds in val_predictions.items():
            ensemble_val_preds += weights[model_name] * preds
        
        ensemble_val_preds_binary = (ensemble_val_preds > 0.5).astype(int)
        
        # Evaluate on test set
        X_test_flat = self.prepare_classical_features(X_test_seq)
        test_predictions = {
            'rf': self.rf.predict_proba(X_test_flat)[:, 1],
            'xgb': self.xgb.predict_proba(X_test_flat)[:, 1]
        }
        
        if self.lstm_model:
            test_predictions['lstm'] = self.get_lstm_predictions(X_test_seq).flatten()
        
        ensemble_test_preds = np.zeros(len(y_test))
        for model_name, preds in test_predictions.items():
            ensemble_test_preds += weights[model_name] * preds
        
        ensemble_test_preds_binary = (ensemble_test_preds > 0.5).astype(int)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, ensemble_test_preds_binary, ensemble_test_preds)
        
        # Save models and metrics
        self.save_models_and_metrics(metrics)
        
        return metrics
    
    def calculate_metrics(self, y_true, y_pred_binary, y_pred_proba):
        """Calculate comprehensive evaluation metrics"""
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred_binary, average='binary')
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred_binary),
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc_score(y_true, y_pred_proba)
        }
        
        return metrics
    
    def save_models_and_metrics(self, metrics):
        """Save trained models and metrics"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_dir = os.path.join('trained_models', f'{self.symbol}_ensemble_{timestamp}')
        os.makedirs(save_dir, exist_ok=True)
        
        # Save classical models
        joblib.dump(self.rf, os.path.join(save_dir, 'random_forest.joblib'))
        joblib.dump(self.xgb, os.path.join(save_dir, 'xgboost.joblib'))
        
        # Save metrics
        with open(os.path.join(save_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)
        
        logger.info(f"Saved ensemble models and metrics to {save_dir}")
        
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='AAPL', help='Stock symbol to train on')
    parser.add_argument('--lstm_model', help='Path to trained LSTM model')
    args = parser.parse_args()
    
    # Use data from a period we know exists
    from datetime import datetime, timedelta
    end_date = '2023-10-31'  # Use known historical date
    start_date = '2022-11-01'  # One year before end date
    
    trainer = EnsembleTrainer(args.symbol, args.lstm_model)
    metrics = trainer.train_ensemble(start_date, end_date)
    
    logger.info("Final metrics:")
    for metric, value in metrics.items():
        logger.info(f"{metric}: {value:.4f}")
