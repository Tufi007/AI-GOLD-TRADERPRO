import pandas as pd
import numpy as np
from datetime import datetime
import logging

class RealTimeSignalEngine:
    def __init__(self, model, feature_pipeline, rule_filters, config):
        self.model = model
        self.feature_pipeline = feature_pipeline
        self.rule_filters = rule_filters
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        self.current_features = None
        self.last_signal = None
        
    def generate_signal(self, market_data, macro_data=None, news_data=None):
        """Generate real-time trading signal"""
        try:
            # Feature engineering
            features = self.feature_pipeline.transform(
                market_data, macro_data, news_data
            )
            
            if features.empty:
                self.logger.warning("No features generated")
                return None
                
            self.current_features = features.iloc[-1:].copy()
            
            # Model prediction
            prediction, confidence = self.model.predict_with_confidence(
                self.current_features,
                threshold=self.config['min_confidence']
            )
            
            # Apply rule-based filters
            filtered_signal = self.rule_filters.apply_filters(
                prediction[0], confidence[0], market_data, macro_data
            )
            
            # Generate signal object
            signal = {
                'timestamp': datetime.now(),
                'symbol': self.config['symbol'],
                'signal': filtered_signal,
                'confidence': confidence[0],
                'price': market_data['Close'].iloc[-1],
                'tp_level': self._calculate_tp_level(market_data, filtered_signal),
                'sl_level': self._calculate_sl_level(market_data, filtered_signal),
                'features': self.current_features.iloc[-1].to_dict()
            }
            
            self.last_signal = signal
            self.logger.info(f"Signal generated: {signal}")
            
            return signal
            
        except Exception as e:
            self.logger.error(f"Error generating signal: {e}")
            return None
    
    def _calculate_tp_level(self, market_data, signal):
        """Calculate take profit level based on ATR"""
        atr = market_data['atr_14'].iloc[-1] if 'atr_14' in market_data else 1.0
        current_price = market_data['Close'].iloc[-1]
        
        if signal == 1:  # BUY
            return current_price + (atr * self.config['tp_multiplier'])
        elif signal == -1:  # SELL
            return current_price - (atr * self.config['tp_multiplier'])
        return current_price
    
    def _calculate_sl_level(self, market_data, signal):
        """Calculate stop loss level based on ATR"""
        atr = market_data['atr_14'].iloc[-1] if 'atr_14' in market_data else 1.0
        current_price = market_data['Close'].iloc[-1]
        
        if signal == 1:  # BUY
            return current_price - (atr * self.config['sl_multiplier'])
        elif signal == -1:  # SELL
            return current_price + (atr * self.config['sl_multiplier'])
        return current_price
