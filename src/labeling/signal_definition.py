import pandas as pd
import numpy as np

class SignalDefinition:
    def __init__(self, config):
        self.config = config
        self.tp_multiplier = config.get('tp_multiplier', 1.5)
        self.sl_multiplier = config.get('sl_multiplier', 1.0)
        self.lookforward_period = 30  # 30-minute lookahead
    
    def create_labels(self, price_series, volatility_series=None):
        """Create trading labels based on future price movement"""
        labels = []
        probabilities = []
        
        for i in range(len(price_series) - self.lookforward_period):
            current_price = price_series.iloc[i]
            future_prices = price_series.iloc[i+1:i+self.lookforward_period+1]
            
            # Calculate max profit and max loss in the lookforward period
            max_price = future_prices.max()
            min_price = future_prices.min()
            
            # Calculate returns
            max_return = (max_price - current_price) / current_price
            min_return = (min_price - current_price) / current_price
            
            # Use ATR for dynamic thresholds if available
            if volatility_series is not None and i < len(volatility_series):
                atr = volatility_series.iloc[i]
                tp_threshold = (atr / current_price) * self.tp_multiplier
                sl_threshold = (atr / current_price) * self.sl_multiplier * -1
            else:
                # Static thresholds
                tp_threshold = 0.0025  # 0.25%
                sl_threshold = -0.0015  # -0.15%
            
            # Determine label
            if max_return >= tp_threshold and max_return > abs(min_return):
                label = 1  # BUY
                confidence = min(max_return / tp_threshold, 1.0)
            elif min_return <= sl_threshold and abs(min_return) > max_return:
                label = -1  # SELL
                confidence = min(abs(min_return) / abs(sl_threshold), 1.0)
            else:
                label = 0  # HOLD/NEUTRAL
                confidence = 0.0
            
            labels.append(label)
            probabilities.append(confidence)
        
        # Pad with zeros for the last lookforward_period values
        labels.extend([0] * (len(price_series) - len(labels)))
        probabilities.extend([0.0] * (len(price_series) - len(probabilities)))
        
        return pd.Series(labels, index=price_series.index), pd.Series(probabilities, index=price_series.index)
    
    def create_probabilistic_labels(self, price_series, volatility_series=None):
        """Create probabilistic labels (0-1 for buy, 0-1 for sell)"""
        binary_labels, confidences = self.create_labels(price_series, volatility_series)
        
        buy_prob = np.where(binary_labels == 1, confidences, 0)
        sell_prob = np.where(binary_labels == -1, confidences, 0)
        
        return buy_prob, sell_prob
