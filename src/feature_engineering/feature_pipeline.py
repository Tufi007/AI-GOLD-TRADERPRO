import pandas as pd
import numpy as np
from .technical_indicators import TechnicalIndicators
from .multi_timeframe import MultiTimeframeFeatures
from .macro_features import MacroFeatures
from .sentiment_features import SentimentFeatures
import logging

class FeaturePipeline:
    def __init__(self, config):
        self.config = config
        self.technical_calculator = TechnicalIndicators()
        self.multi_tf_calculator = MultiTimeframeFeatures()
        self.macro_calculator = MacroFeatures()
        self.sentiment_calculator = SentimentFeatures()
        self.logger = logging.getLogger(__name__)
    
    def transform(self, market_data, macro_data=None, news_data=None):
        """Transform raw data into features"""
        try:
            features_list = []
            
            # Technical indicators
            tech_features = self.technical_calculator.calculate_all_indicators(market_data)
            features_list.append(tech_features)
            
            # Multi-timeframe features (if multiple timeframes available)
            if hasattr(self, 'multi_tf_data'):
                multi_tf_features = self.multi_tf_calculator.create_cross_timeframe_features(self.multi_tf_data)
                features_list.append(multi_tf_features)
            
            # Macro features
            if self.config.get('enable_macro', True) and macro_data is not None:
                macro_features = self.macro_calculator.create_macro_features(market_data, macro_data)
                features_list.append(macro_features)
            
            # Sentiment features
            if self.config.get('enable_sentiment', True) and news_data is not None:
                sentiment_features = self.sentiment_calculator.create_sentiment_features(market_data, news_data)
                features_list.append(sentiment_features)
            
            # Combine all features
            combined_features = pd.concat(features_list, axis=1)
            
            # Clean features (remove inf, handle NaN)
            combined_features = self._clean_features(combined_features)
            
            self.logger.info(f"Generated {combined_features.shape[1]} features")
            return combined_features
            
        except Exception as e:
            self.logger.error(f"Error in feature pipeline: {e}")
            return pd.DataFrame()
    
    def _clean_features(self, features):
        """Clean and prepare features for modeling"""
        # Replace infinities with NaN
        features = features.replace([np.inf, -np.inf], np.nan)
        
        # Forward fill then backward fill missing values
        features = features.ffill().bfill()
        
        # Remove any columns that are still all NaN
        features = features.dropna(axis=1, how='all')
        
        return features
    
    def set_multi_timeframe_data(self, multi_tf_data):
        """Set multiple timeframe data for cross-timeframe features"""
        self.multi_tf_data = multi_tf_data
