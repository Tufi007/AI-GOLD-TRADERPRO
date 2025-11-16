import pandas as pd
import numpy as np

class SentimentFeatures:
    def __init__(self):
        self.features = {}
    
    def create_sentiment_features(self, market_data, sentiment_data):
        """Create sentiment-based features"""
        if sentiment_data.empty or market_data.empty:
            return pd.DataFrame()
        
        features = {}
        
        # Align sentiment data with market data
        aligned_sentiment = self._align_sentiment_data(market_data, sentiment_data)
        
        if aligned_sentiment.empty:
            return pd.DataFrame()
        
        # Basic sentiment metrics
        features['sentiment_score'] = aligned_sentiment['sentiment']
        features['sentiment_ma'] = aligned_sentiment['sentiment'].rolling(5).mean()
        features['sentiment_std'] = aligned_sentiment['sentiment'].rolling(5).std()
        
        # Sentiment extremes
        features['sentiment_extreme_positive'] = (
            aligned_sentiment['sentiment'] > aligned_sentiment['sentiment'].rolling(20).quantile(0.8)
        ).astype(int)
        
        features['sentiment_extreme_negative'] = (
            aligned_sentiment['sentiment'] < aligned_sentiment['sentiment'].rolling(20).quantile(0.2)
        ).astype(int)
        
        # Sentiment momentum
        features['sentiment_momentum'] = aligned_sentiment['sentiment'].diff(3)
        
        return pd.DataFrame(features, index=market_data.index)
    
    def _align_sentiment_data(self, market_data, sentiment_data):
        """Align sentiment data with market data timestamps"""
        if sentiment_data.empty:
            return pd.DataFrame()
        
        # Create a copy of market data index
        aligned_index = market_data.index
        
        # Forward fill sentiment data to match market data timestamps
        sentiment_data = sentiment_data.set_index('timestamp')
        aligned_sentiment = sentiment_data.reindex(aligned_index, method='ffill')
        
        return aligned_sentiment
