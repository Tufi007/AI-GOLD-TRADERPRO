import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from feature_engineering.technical_indicators import TechnicalIndicators

class TestTechnicalIndicators:
    def setup_method(self):
        self.technical_calculator = TechnicalIndicators()
        
        # Create sample market data
        dates = pd.date_range('2024-01-01', periods=100, freq='H')
        self.sample_data = pd.DataFrame({
            'Open': np.random.uniform(1800, 2000, 100),
            'High': np.random.uniform(1900, 2100, 100),
            'Low': np.random.uniform(1700, 1900, 100),
            'Close': np.random.uniform(1800, 2000, 100),
            'Volume': np.random.uniform(1000, 10000, 100)
        }, index=dates)
    
    def test_calculate_all_indicators(self):
        """Test that all indicators are calculated"""
        result = self.technical_calculator.calculate_all_indicators(self.sample_data)
        
        # Check that result is not empty
        assert not result.empty
        
        # Check that specific indicators are present
        expected_indicators = ['ema_20', 'rsi_14', 'macd', 'atr_14']
        for indicator in expected_indicators:
            assert indicator in result.columns
    
    def test_trend_indicators(self):
        """Test trend indicator calculation"""
        result = self.technical_calculator._add_trend_indicators(self.sample_data)
        
        # Check EMA calculation
        assert 'ema_20' in result.columns
        assert result['ema_20'].iloc[-1] is not None
        
        # Check ADX calculation
        assert 'adx' in result.columns
    
    def test_momentum_indicators(self):
        """Test momentum indicator calculation"""
        result = self.technical_calculator._add_momentum_indicators(self.sample_data)
        
        # Check RSI calculation
        assert 'rsi_14' in result.columns
        rsi_values = result['rsi_14'].dropna()
        assert (rsi_values >= 0).all() and (rsi_values <= 100).all()
        
        # Check MACD calculation
        assert 'macd' in result.columns

if __name__ == '__main__':
    pytest.main([__file__])
