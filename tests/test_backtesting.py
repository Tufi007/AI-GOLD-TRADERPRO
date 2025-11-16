import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from backtesting.performance_metrics import PerformanceMetrics

class TestPerformanceMetrics:
    def setup_method(self):
        self.metrics_calculator = PerformanceMetrics()
        
        # Create sample returns series
        np.random.seed(42)
        n_periods = 252  # 1 year of daily data
        self.sample_returns = pd.Series(np.random.normal(0.001, 0.02, n_periods))
    
    def test_basic_metrics(self):
        """Test basic performance metrics calculation"""
        metrics = self.metrics_calculator.calculate_all_metrics(self.sample_returns)
        
        # Check that all expected metrics are present
        expected_metrics = [
            'total_return', 'sharpe_ratio', 'sortino_ratio', 
            'max_drawdown', 'volatility', 'win_rate', 'profit_factor'
        ]
        
        for metric in expected_metrics:
            assert metric in metrics
        
        # Check metric ranges
        assert metrics['win_rate'] >= 0 and metrics['win_rate'] <= 1
        assert metrics['total_return'] is not None
    
    def test_sharpe_ratio(self):
        """Test Sharpe ratio calculation"""
        sharpe = self.metrics_calculator._calculate_sharpe(self.sample_returns)
        
        # Sharpe ratio should be a finite number
        assert np.isfinite(sharpe)
    
    def test_max_drawdown(self):
        """Test maximum drawdown calculation"""
        drawdown = self.metrics_calculator._calculate_max_drawdown(self.sample_returns)
        
        # Drawdown should be <= 0 (negative or zero)
        assert drawdown <= 0
    
    def test_report_generation(self):
        """Test performance report generation"""
        report = self.metrics_calculator.generate_report(self.sample_returns)
        
        # Report should be a string
        assert isinstance(report, str)
        assert len(report) > 0
        
        # Report should contain key sections
        assert 'PERFORMANCE REPORT' in report
        assert 'Total Return' in report

if __name__ == '__main__':
    pytest.main([__file__])
