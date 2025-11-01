import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
import joblib
import logging
from datetime import datetime
import sys
import os
import json
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_collection.data_fetcher import DataFetcher
from data_collection.data_processor import DataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, symbols: list, model_dir: str = 'models'):
        self.symbols = symbols
        self.model_dir = model_dir
        self.fetcher = DataFetcher()
        os.makedirs(model_dir, exist_ok=True)

    def prepare_data(self, symbol: str):
        """Fetch and prepare data for a single symbol"""
        # Get 5 years of historical data
        start_date, end_date = self.fetcher.get_valid_timerange(years_back=5)
        
        # Fetch stock data
        df = self.fetcher.fetch_stock_data(symbol, start_date, end_date)
        if df is None:
            raise ValueError(f"Failed to fetch data for {symbol}")

        # Process data and add technical indicators
        processor = DataProcessor(df)
        processor.add_technical_indicators()

        # Get training data with a 5-day prediction horizon
        X_train, X_val, X_test, y_train, y_val, y_test = processor.prepare_training_data(
            target_horizon=5,
            train_size=0.7,
            validation_size=0.15
        )

        return X_train, X_val, X_test, y_train, y_val, y_test, processor.get_feature_names()

    def detect_market_regime(self, returns, window=252):
        """Detect market regime using volatility and trend"""
        volatility = returns.rolling(window=window).std()
        trend = returns.rolling(window=window).mean()
        
        # Classify market regime
        regimes = pd.Series(index=returns.index, dtype='str')
        regimes[(trend > 0) & (volatility < volatility.median())] = 'bull_low_vol'
        regimes[(trend > 0) & (volatility >= volatility.median())] = 'bull_high_vol'
        regimes[(trend <= 0) & (volatility < volatility.median())] = 'bear_low_vol'
        regimes[(trend <= 0) & (volatility >= volatility.median())] = 'bear_high_vol'
        
        return regimes

    def train_model(self, symbol: str):
        """Train model for a single symbol"""
        logger.info(f"Training model for {symbol}")
        
        try:
            # Prepare data
            X_train, X_val, X_test, y_train, y_val, y_test, features = self.prepare_data(symbol)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)

            # Convert regression targets to classification
            y_train_class = (y_train > 0).astype(int)
            y_val_class = (y_val > 0).astype(int)
            y_test_class = (y_test > 0).astype(int)

            # Define model parameters for grid search
            rf_params = {
                'n_estimators': [100, 200, 300],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2, 4]
            }
            
            xgb_params = {
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'n_estimators': [100, 200],
                'min_child_weight': [1, 3],
                'subsample': [0.8, 1.0]
            }

            # Train both RF and XGBoost models
            rf_model = GridSearchCV(
                RandomForestClassifier(random_state=42, n_jobs=-1),
                rf_params,
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            
            xgb_model = GridSearchCV(
                xgb.XGBClassifier(random_state=42, n_jobs=-1),
                xgb_params,
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )

            # Fit both models
            logger.info("Training Random Forest...")
            rf_model.fit(X_train_scaled, y_train_class)
            
            logger.info("Training XGBoost...")
            xgb_model.fit(X_train_scaled, y_train_class)

            # Select the best model based on validation set performance
            rf_val_accuracy = rf_model.score(X_val_scaled, y_val_class)
            xgb_val_accuracy = xgb_model.score(X_val_scaled, y_val_class)

            if rf_val_accuracy > xgb_val_accuracy:
                model = rf_model.best_estimator_
                best_params = rf_model.best_params_
                model_type = 'RandomForest'
            else:
                model = xgb_model.best_estimator_
                best_params = xgb_model.best_params_
                model_type = 'XGBoost'

            # Calculate final accuracy scores
            train_accuracy = model.score(X_train_scaled, y_train_class)
            val_accuracy = model.score(X_val_scaled, y_val_class)
            test_accuracy = model.score(X_test_scaled, y_test_class)

            # Generate detailed performance metrics
            y_pred = model.predict(X_test_scaled)
            classification_rep = classification_report(y_test_class, y_pred, output_dict=True)
            conf_matrix = confusion_matrix(y_test_class, y_pred).tolist()

            # Get feature importance
            if model_type == 'RandomForest':
                feature_importance = dict(zip(features, model.feature_importances_))
            else:
                feature_importance = dict(zip(features, model.feature_importances_))
            
            # Log performance metrics
            logger.info(f"\n{symbol} Model Performance:")
            logger.info(f"Best Model Type: {model_type}")
            logger.info(f"Best Parameters: {best_params}")
            logger.info(f"Training Accuracy: {train_accuracy:.4f}")
            logger.info(f"Validation Accuracy: {val_accuracy:.4f}")
            logger.info(f"Test Accuracy: {test_accuracy:.4f}")
            
            # Log top 10 most important features
            sorted_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
            logger.info("\nTop 10 Important Features:")
            for feat, imp in list(sorted_features.items())[:10]:
                logger.info(f"{feat}: {imp:.4f}")

            # Save model artifacts
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_path = os.path.join(self.model_dir, f"{symbol}_{timestamp}")
            model_path = f"{base_path}_model.joblib"
            scaler_path = f"{base_path}_scaler.joblib"
            metadata_path = f"{base_path}_metadata.json"
            
            # Save model and scaler
            joblib.dump(model, model_path)
            joblib.dump(scaler, scaler_path)
            
            # Save metadata including performance metrics and feature importance
            metadata = {
                'symbol': symbol,
                'model_type': model_type,
                'best_parameters': best_params,
                'performance': {
                    'train_accuracy': train_accuracy,
                    'val_accuracy': val_accuracy,
                    'test_accuracy': test_accuracy,
                    'classification_report': classification_rep,
                    'confusion_matrix': conf_matrix
                },
                'feature_importance': feature_importance,
                'features': features,
                'timestamp': timestamp
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"\nModel artifacts saved in {self.model_dir}")
            
            return {
                'symbol': symbol,
                'model_type': model_type,
                'train_accuracy': train_accuracy,
                'val_accuracy': val_accuracy,
                'test_accuracy': test_accuracy,
                'model_path': model_path,
                'scaler_path': scaler_path,
                'metadata_path': metadata_path,
                'feature_importance': sorted_features
            }
            
        except Exception as e:
            logger.error(f"Error training model for {symbol}: {str(e)}")
            raise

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
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA']  # Add more symbols as needed
    
    # Initialize trainer
    trainer = ModelTrainer(symbols, model_dir='trained_models')
    
    # Train all models
    try:
        results = trainer.train_all_models()
        
        # Print comprehensive summary
        logger.info("\n=== Training Summary ===")
        
        # Overall performance table
        logger.info("\nOverall Performance:")
        logger.info(f"{'Symbol':<8} {'Model Type':<12} {'Train Acc':<10} {'Val Acc':<10} {'Test Acc':<10}")
        logger.info("-" * 60)
        
        for result in results:
            logger.info(
                f"{result['symbol']:<8} "
                f"{result['model_type']:<12} "
                f"{result['train_accuracy']:.4f}     "
                f"{result['val_accuracy']:.4f}     "
                f"{result['test_accuracy']:.4f}"
            )
        
        # Average performance metrics
        avg_test_acc = np.mean([r['test_accuracy'] for r in results])
        best_model = max(results, key=lambda x: x['test_accuracy'])
        worst_model = min(results, key=lambda x: x['test_accuracy'])
        
        logger.info("\nSummary Statistics:")
        logger.info(f"Average Test Accuracy: {avg_test_acc:.4f}")
        logger.info(f"Best Model: {best_model['symbol']} ({best_model['test_accuracy']:.4f})")
        logger.info(f"Worst Model: {worst_model['symbol']} ({worst_model['test_accuracy']:.4f})")
        
        # Feature importance analysis
        logger.info("\nMost Important Features (Top 5 averaged across models):")
        all_features = {}
        for result in results:
            for feat, imp in result['feature_importance'].items():
                if feat not in all_features:
                    all_features[feat] = []
                all_features[feat].append(imp)
        
        avg_importance = {f: np.mean(imps) for f, imps in all_features.items()}
        top_features = dict(sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)[:5])
        
        for feat, imp in top_features.items():
            logger.info(f"{feat}: {imp:.4f}")
        
        logger.info("\nModel artifacts saved in 'trained_models' directory")
            
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()