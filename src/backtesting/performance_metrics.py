import pandas as pd
import numpy as np
import quantstats as qs

class PerformanceMetrics:
    def __init__(self):
        self.metrics = {}
    
    def calculate_all_metrics(self, returns_series, benchmark_returns=None):
        """Calculate comprehensive performance metrics"""
        metrics = {}
        
        # Basic metrics
        metrics['total_return'] = returns_series.sum()
        metrics['sharpe_ratio'] = self._calculate_sharpe(returns_series)
        metrics['sortino_ratio'] = self._calculate_sortino(returns_series)
        metrics['max_drawdown'] = self._calculate_max_drawdown(returns_series)
        metrics['volatility'] = returns_series.std() * np.sqrt(252)
        
        # Win rate and profit factor
        winning_trades = returns_series[returns_series > 0]
        losing_trades = returns_series[returns_series < 0]
        
        metrics['win_rate'] = len(winning_trades) / len(returns_series) if len(returns_series) > 0 else 0
        metrics['profit_factor'] = abs(winning_trades.sum() / losing_trades.sum()) if losing_trades.sum() != 0 else np.inf
        
        # Calmar ratio
        metrics['calmar_ratio'] = metrics['total_return'] / metrics['max_drawdown'] if metrics['max_drawdown'] != 0 else np.inf
        
        return metrics
    
    def _calculate_sharpe(self, returns, risk_free_rate=0.02):
        """Calculate Sharpe ratio"""
        excess_returns = returns - (risk_free_rate / 252)
        return excess_returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0
    
    def _calculate_sortino(self, returns, risk_free_rate=0.02):
        """Calculate Sortino ratio"""
        excess_returns = returns - (risk_free_rate / 252)
        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() if len(downside_returns) > 0 else 0
        
        return excess_returns.mean() / downside_std * np.sqrt(252) if downside_std != 0 else 0
    
    def _calculate_max_drawdown(self, returns):
        """Calculate maximum drawdown"""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        return drawdown.min()
    
    def generate_report(self, returns_series, benchmark_returns=None):
        """Generate comprehensive performance report"""
        metrics = self.calculate_all_metrics(returns_series, benchmark_returns)
        
        report = f"""
        PERFORMANCE REPORT
        =================
        Total Return: {metrics['total_return']:.2%}
        Sharpe Ratio: {metrics['sharpe_ratio']:.2f}
        Sortino Ratio: {metrics['sortino_ratio']:.2f}
        Max Drawdown: {metrics['max_drawdown']:.2%}
        Volatility: {metrics['volatility']:.2%}
        Win Rate: {metrics['win_rate']:.2%}
        Profit Factor: {metrics['profit_factor']:.2f}
        Calmar Ratio: {metrics['calmar_ratio']:.2f}
        """
        
        return report
