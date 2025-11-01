import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict
from models.market_data import MarketData
from services.market_service import MarketService
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

class AnalysisService:
    def __init__(self):
        self.market_service = MarketService()
        self.model = None
        self.scaler = StandardScaler()
        # Flag to indicate whether a trained ML model was successfully loaded
        self.model_loaded = False

    async def initialize(self):
        """Initialize analysis service"""
        # Load ML model
        self.model = self._load_model()
        self.model_loaded = self.model is not None

    async def cleanup(self):
        """Cleanup resources"""
        pass

    async def generate_signal(self, symbol: str, timeframe: str) -> Dict:
        """Generate trading signals using AI/ML models"""
        # Get historical data
        data = await self.market_service.get_historical_data(symbol, timeframe)
        
        # Prepare features
        features = self._prepare_features(data)
        
        # Generate predictions
        prediction = self._generate_prediction(features)
        
        # Calculate confidence score
        confidence = self._calculate_confidence(prediction, features)
        
        # Determine optimal trade parameters
        trade_params = self._calculate_trade_parameters(prediction, confidence, data)
        
        return {
            "signal": prediction["direction"],
            "confidence": confidence,
            "trade_params": trade_params,
            "analysis": self._generate_analysis_explanation(prediction, features)
        }

    def _load_model(self):
        """Load the trained ML model and scaler"""
        import joblib
        try:
            model = joblib.load('ml_models/rf_model.joblib')
            self.scaler = joblib.load('ml_models/scaler.joblib')
            print("ML model and scaler loaded successfully")
            return model
        except FileNotFoundError as e:
            # Expected in fresh checkouts; allow service to continue in degraded mode
            print(f"Model files not found, continuing in degraded mode: {e}")
            return None
        except Exception as e:
            # Catch other errors (corrupt file, version mismatch, etc.) and continue
            print(f"Error loading model or scaler, continuing in degraded mode: {e}")
            return None

    def _prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML model"""
        # Add technical indicators
        data = self.market_service.calculate_indicators(data)
        
        # Create feature columns
        features = pd.DataFrame()
        
        # Price-based features
        features['price_change'] = data['close'].pct_change()
        features['price_volatility'] = data['close'].rolling(window=14).std()
        
        # Indicator-based features
        features['rsi'] = data['RSI']
        features['macd_hist'] = data['MACD_hist']
        features['bb_position'] = (data['close'] - data['BB_lower']) / (data['BB_upper'] - data['BB_lower'])
        features['stoch_position'] = data['Stoch_K']
        
        # Volume-based features
        features['volume_change'] = data['volume'].pct_change()
        
        return features

    def _generate_prediction(self, features: pd.DataFrame) -> Dict:
        """Generate predictions using the ML model"""
        # If no trained model is loaded, use a simple heuristic fallback
        if not self.model_loaded or self.model is None:
            try:
                # Ensure features has data
                if features is None or len(features) == 0:
                    return {"direction": "NEUTRAL", "probability": 0.5}

                last_rsi = float(features['rsi'].iloc[-1]) if 'rsi' in features else 50.0
                last_macd = float(features['macd_hist'].iloc[-1]) if 'macd_hist' in features else 0.0

                # Simple rule-based signals
                if last_rsi < 30 and last_macd > 0:
                    return {"direction": "LONG", "probability": 0.6}
                if last_rsi > 70 and last_macd < 0:
                    return {"direction": "SHORT", "probability": 0.6}

                # Fallback to neutral
                return {"direction": "NEUTRAL", "probability": 0.5}
            except Exception as e:
                print(f"Fallback prediction error: {e}")
                return {"direction": "NEUTRAL", "probability": 0.5}

        # When model is available, perform normal prediction flow
        # Scale features
        scaled_features = self.scaler.transform(features)

        # Generate prediction probabilities if available, else class output
        try:
            # Prefer predict_proba for probability estimate
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(scaled_features)
                # take class 1 probability for first row
                prob = float(proba[0][1])
                direction = "LONG" if prob >= 0.5 else "SHORT"
                return {"direction": direction, "probability": prob}
            else:
                prediction = self.model.predict(scaled_features)
                direction = "LONG" if prediction[0] > 0.5 else "SHORT"
                return {"direction": direction, "probability": float(prediction[0])}
        except Exception as e:
            print(f"Error during model prediction, falling back: {e}")
            return {"direction": "NEUTRAL", "probability": 0.5}

    def _calculate_confidence(self, prediction: Dict, features: pd.DataFrame) -> float:
        """Calculate confidence score for the prediction"""
        # Combine multiple factors for confidence calculation
        confidence_factors = []
        
        # Prediction probability
        confidence_factors.append(abs(prediction["probability"] - 0.5) * 2)
        
        # Indicator agreement
        if features['rsi'].iloc[-1] > 70 and prediction["direction"] == "SHORT":
            confidence_factors.append(0.8)
        elif features['rsi'].iloc[-1] < 30 and prediction["direction"] == "LONG":
            confidence_factors.append(0.8)
        
        # MACD confirmation
        if features['macd_hist'].iloc[-1] > 0 and prediction["direction"] == "LONG":
            confidence_factors.append(0.7)
        elif features['macd_hist'].iloc[-1] < 0 and prediction["direction"] == "SHORT":
            confidence_factors.append(0.7)
        
        # Calculate final confidence score
        return np.mean(confidence_factors) if confidence_factors else 0.5

    def _calculate_trade_parameters(
        self, prediction: Dict, confidence: float, data: pd.DataFrame
    ) -> Dict:
        """Calculate optimal trade parameters"""
        # Calculate volatility
        volatility = data['close'].pct_change().std()
        
        # Calculate ATR for stop loss and take profit
        atr = self._calculate_atr(data)
        
        # Determine trade duration based on volatility and timeframe
        duration = self._calculate_optimal_duration(volatility)
        
        # Calculate stop loss and take profit levels
        stop_loss = atr * 1.5  # 1.5 times ATR
        take_profit = atr * 2.5  # 2.5 times ATR
        
        return {
            "duration": duration,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "position_size": self._calculate_position_size(confidence, volatility)
        }

    def _calculate_atr(self, data: pd.DataFrame, period: int = 14) -> float:
        """Calculate Average True Range"""
        high = data['high']
        low = data['low']
        close = data['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        
        return atr.iloc[-1]

    def _calculate_optimal_duration(self, volatility: float) -> int:
        """Calculate optimal trade duration based on volatility"""
        # Base duration in seconds
        base_duration = 300  # 5 minutes
        
        # Adjust duration based on volatility
        if volatility > 0.002:  # High volatility
            return base_duration // 2
        elif volatility < 0.0005:  # Low volatility
            return base_duration * 2
        
        return base_duration

    def _calculate_position_size(self, confidence: float, volatility: float) -> float:
        """Calculate recommended position size based on confidence and volatility"""
        # Base position size (percentage of account)
        base_size = 0.02  # 2%
        
        # Adjust based on confidence
        conf_adjustment = confidence / 0.5  # Scale based on confidence
        
        # Adjust based on volatility (inverse relationship)
        vol_adjustment = 1 / (volatility * 100)
        
        return min(base_size * conf_adjustment * vol_adjustment, 0.05)  # Cap at 5%

    def _generate_analysis_explanation(self, prediction: Dict, features: pd.DataFrame) -> Dict:
        """Generate human-readable explanation of the analysis"""
        return {
            "summary": f"Signal: {prediction['direction']} with {prediction['probability']:.2%} probability",
            "indicators": {
                "RSI": f"RSI is {'oversold' if features['rsi'].iloc[-1] < 30 else 'overbought' if features['rsi'].iloc[-1] > 70 else 'neutral'}",
                "MACD": f"MACD histogram is {'positive' if features['macd_hist'].iloc[-1] > 0 else 'negative'}",
                "Stochastic": f"Stochastic is at {features['stoch_position'].iloc[-1]:.2f}%"
            }
        }