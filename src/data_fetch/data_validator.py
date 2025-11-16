import pandas as pd
import numpy as np
import logging

class DataValidator:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def validate_market_data(self, df):
        """Validate market data for quality issues"""
        if df.empty:
            self.logger.error("Empty DataFrame provided")
            return False
        
        # Check for required columns
        required_cols = ['Open', 'High', 'Low', 'Close']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            self.logger.error(f"Missing required columns: {missing_cols}")
            return False
        
        # Check for NaN values
        nan_count = df[required_cols].isna().sum().sum()
        if nan_count > 0:
            self.logger.warning(f"Found {nan_count} NaN values in market data")
        
        # Check for zero or negative prices
        invalid_prices = (df[required_cols] <= 0).any().any()
        if invalid_prices:
            self.logger.error("Found zero or negative prices")
            return False
        
        # Check for high-low consistency
        inconsistent_hl = (df['High'] < df['Low']).any()
        if inconsistent_hl:
            self.logger.error("Found High < Low inconsistencies")
            return False
        
        # Check for open-close consistency
        inconsistent_oc = ((df['Open'] < df['Low']) | (df['Open'] > df['High']) | 
                          (df['Close'] < df['Low']) | (df['Close'] > df['High'])).any()
        if inconsistent_oc:
            self.logger.error("Found Open/Close outside High/Low range")
            return False
        
        self.logger.info("Market data validation passed")
        return True
    
    def clean_data(self, df):
        """Clean and prepare data for processing"""
        # Forward fill missing values
        df_clean = df.ffill()
        
        # Remove any remaining NaN values
        df_clean = df_clean.dropna()
        
        return df_clean
