import pandas as pd
import numpy as np

class RiskManager:
    def __init__(self, config):
        self.config = config
        self.risk_per_trade = config.get('risk_per_trade', 0.02)  # 2%
        self.max_daily_loss = config.get('max_daily_loss', 0.05)  # 5%
        
    def calculate_position_size(self, account_balance, stop_loss_pips, pip_value=1.0):
        """Calculate position size based on risk parameters"""
        risk_amount = account_balance * self.risk_per_trade
        position_size = risk_amount / (stop_loss_pips * pip_value)
        
        return min(position_size, account_balance * 0.1)  # Max 10% of account
    
    def calculate_stop_loss(self, current_price, signal, atr, multiplier=1.0):
        """Calculate dynamic stop loss based on ATR"""
        if signal == 1:  # BUY
            return current_price - (atr * multiplier)
        elif signal == -1:  # SELL
            return current_price + (atr * multiplier)
        else:
            return current_price
    
    def calculate_take_profit(self, current_price, signal, atr, multiplier=1.5):
        """Calculate dynamic take profit based on ATR"""
        if signal == 1:  # BUY
            return current_price + (atr * multiplier)
        elif signal == -1:  # SELL
            return current_price - (atr * multiplier)
        else:
            return current_price
    
    def check_daily_loss_limit(self, daily_pnl, account_balance):
        """Check if daily loss limit is exceeded"""
        daily_loss_pct = abs(min(daily_pnl, 0)) / account_balance
        return daily_loss_pct <= self.max_daily_loss
