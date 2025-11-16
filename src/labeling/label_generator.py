import pandas as pd
import numpy as np
from .signal_definition import SignalDefinition

class LabelGenerator:
    def __init__(self, config):
        self.config = config
        self.signal_definition = SignalDefinition(config)
    
    def generate_labels(self, market_data, features_df):
        """Generate labels for the entire dataset"""
        if market_data.empty:
            return pd.DataFrame()
        
        # Use ATR for dynamic thresholds if available
        volatility_series = None
        if 'atr_14' in features_df.columns:
            volatility_series = features_df['atr_14']
        
        # Generate labels
        labels, confidences = self.signal_definition.create_labels(
            market_data['Close'], volatility_series
        )
        
        # Create label DataFrame
        label_df = pd.DataFrame({
            'label': labels,
            'confidence': confidences,
            'buy_signal': (labels == 1).astype(int),
            'sell_signal': (labels == -1).astype(int)
        }, index=market_data.index)
        
        return label_df
    
    def prepare_training_data(self, features_df, label_df):
        """Prepare features and labels for training"""
        if features_df.empty or label_df.empty:
            return pd.DataFrame(), pd.Series()
        
        # Align indices
        aligned_features = features_df.align(label_df, join='inner')[0]
        aligned_labels = features_df.align(label_df, join='inner')[1]['label']
        
        # Remove rows with NaN values
        valid_mask = ~aligned_features.isna().any(axis=1) & ~aligned_labels.isna()
        
        return aligned_features[valid_mask], aligned_labels[valid_mask]
