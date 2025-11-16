import pandas as pd
import numpy as np
import logging
from datetime import datetime

class PerformanceTracker:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        self.trade_history = []
        self.daily_performance = {}
        self.signals_history = []
        
    def record_signal(self, signal, executed=False):
        """Record trading signal for performance tracking"""
        signal_record = {
            'timestamp': signal['timestamp'],
            'symbol': signal['symbol'],
            'signal': signal['signal'],
            'confidence': signal['confidence'],
            'price': signal['price'],
            'executed': executed,
            'tp_level': signal.get('tp_level'),
            'sl_level': signal.get('sl_level')
        }
        
        self.signals_history.append(signal_record)
        
        # Keep only last 1000 signals
        if len(self.signals_history) > 1000:
            self.signals_history = self.signals_history[-1000:]
    
    def record_trade(self, trade_data):
        """Record completed trade"""
        self.trade_history.append(trade_data)
        
        # Update daily performance
        trade_date = trade_data['entry_time'].date()
        if trade_date not in self.daily_performance:
            self.daily_performance[trade_date] = {
                'trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'total_pnl': 0
            }
        
        daily = self.daily_performance[trade_date]
        daily['trades'] += 1
        daily['total_pnl'] += trade_data['pnl']
        
        if trade_data['pnl'] > 0:
            daily['winning_trades'] += 1
        else:
            daily['losing_trades'] += 1
    
    def calculate_performance_metrics(self):
        """Calculate current performance metrics"""
        if not self.trade_history:
            return {}
        
        trades_df = pd.DataFrame(self.trade_history)
        
        metrics = {
            'total_trades': len(trades_df),
            'winning_trades': len(trades_df[trades_df['pnl'] > 0]),
            'losing_trades': len(trades_df[trades_df['pnl'] < 0]),
            'total_pnl': trades_df['pnl'].sum(),
            'win_rate': len(trades_df[trades_df['pnl'] > 0]) / len(trades_df),
            'avg_win': trades_df[trades_df['pnl'] > 0]['pnl'].mean(),
            'avg_loss': trades_df[trades_df['pnl'] < 0]['pnl'].mean(),
            'profit_factor': abs(trades_df[trades_df['pnl'] > 0]['pnl'].sum() / 
                               trades_df[trades_df['pnl'] < 0]['pnl'].sum()) 
                           if trades_df[trades_df['pnl'] < 0]['pnl'].sum() != 0 else np.inf
        }
        
        return metrics
    
    def get_recent_signals(self, n=10):
        """Get most recent signals"""
        return self.signals_history[-n:] if self.signals_history else []
    
    def generate_performance_report(self):
        """Generate performance report"""
        metrics = self.calculate_performance_metrics()
        
        report = f"""
        PERFORMANCE TRACKING REPORT
        ===========================
        As of: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Trading Statistics:
        - Total Trades: {metrics.get('total_trades', 0)}
        - Win Rate: {metrics.get('win_rate', 0):.2%}
        - Total P&L: ${metrics.get('total_pnl', 0):.2f}
        - Profit Factor: {metrics.get('profit_factor', 0):.2f}
        - Average Win: ${metrics.get('avg_win', 0):.2f}
        - Average Loss: ${metrics.get('avg_loss', 0):.2f}
        
        Recent Signals: {len(self.signals_history)}
        """
        
        return report
