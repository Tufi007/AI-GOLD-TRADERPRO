import pandas as pd
import numpy as np
import logging

class RuleBasedFilters:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def apply_filters(self, signal, confidence, market_data, macro_data=None):
        """Apply rule-based filters to trading signals"""
        if signal == 0:  # Neutral signal
            return 0
        
        current_price = market_data['Close'].iloc[-1]
        
        # Filter 1: Minimum confidence threshold
        min_confidence = self.config.get('min_confidence', 0.65)
        if confidence < min_confidence:
            self.logger.debug(f"Signal filtered: confidence {confidence:.3f} < {min_confidence}")
            return 0
        
        # Filter 2: Trend filter (only trade with trend on higher timeframe)
        if not self._trend_filter(market_data):
            self.logger.debug("Signal filtered: trend filter failed")
            return 0
        
        # Filter 3: Volatility filter (avoid extremely high volatility)
        if not self._volatility_filter(market_data):
            self.logger.debug("Signal filtered: volatility filter failed")
            return 0
        
        # Filter 4: Macro filter (check macroeconomic conditions)
        if macro_data is not None and not self._macro_filter(macro_data):
            self.logger.debug("Signal filtered: macro filter failed")
            return 0
        
        # Filter 5: Time filter (avoid trading during specific hours)
        if not self._time_filter(market_data):
            self.logger.debug("Signal filtered: time filter failed")
            return 0
        
        self.logger.info(f"Signal passed all filters: {signal} with confidence {confidence:.3f}")
        return signal
    
    def _trend_filter(self, market_data, lookback=50):
        """Filter based on trend direction"""
        if len(market_data) < lookback:
            return True
            
        # Simple EMA trend filter
        short_ema = market_data['Close'].ewm(span=20).mean().iloc[-1]
        long_ema = market_data['Close'].ewm(span=50).mean().iloc[-1]
        
        # For buy signals, require short EMA > long EMA
        # For sell signals, require short EMA < long EMA
        # This is a basic trend following filter
        return True  # Disabled for now, can be customized
    
    def _volatility_filter(self, market_data, max_volatility=0.05):
        """Filter based on volatility conditions"""
        if 'atr_14' not in market_data.columns:
            return True
            
        current_atr = market_data['atr_14'].iloc[-1]
        current_price = market_data['Close'].iloc[-1]
        atr_percentage = current_atr / current_price
        
        # Filter out extremely high volatility periods
        return atr_percentage <= max_volatility
    
    def _macro_filter(self, macro_data):
        """Filter based on macroeconomic conditions"""
        # Example: Avoid trading during high VIX periods
        if 'VIX' in macro_data.columns:
            current_vix = macro_data['VIX'].iloc[-1]
            if current_vix > 30:  # High volatility market
                return False
        
        # Example: Check dollar strength
        if 'DXY' in macro_data.columns:
            current_dxy = macro_data['DXY'].iloc[-1]
            # Add DXY-based logic here
        
        return True
    
    def _time_filter(self, market_data):
        """Filter based on time of day"""
        # Avoid trading during low liquidity periods or specific events
        # Example: Avoid trading during Asian session if needed
        current_hour = market_data.index[-1].hour
        
        # Trade during London + NY overlap (8 AM - 12 PM EST)
        # Adjust based on your strategy
        return 8 <= current_hour <= 20  # 8 AM to 8 PM UTC
