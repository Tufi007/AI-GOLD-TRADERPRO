from datetime import datetime, timedelta
import pandas as pd

def get_market_hours():
    """Get gold market trading hours"""
    # Gold trades nearly 24/5, but with different session characteristics
    market_hours = {
        'asian': (18, 2),      # 6 PM - 2 AM EST
        'london': (2, 8),      # 2 AM - 8 AM EST  
        'ny_am': (8, 12),      # 8 AM - 12 PM EST
        'ny_pm': (12, 17)      # 12 PM - 5 PM EST
    }
    return market_hours

def is_market_open():
    """Check if market is currently open (gold trades 24/5)"""
    now = datetime.now()
    # Gold doesn't trade weekends
    if now.weekday() >= 5:  # Saturday (5) or Sunday (6)
        return False
    return True

def next_market_open():
    """Get next market opening time"""
    now = datetime.now()
    if now.weekday() >= 5:  # Weekend
        # Next opening is Monday 00:00
        days_until_monday = (7 - now.weekday()) % 7
        next_open = now + timedelta(days=days_until_monday)
        next_open = next_open.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        # Market opens at next day 00:00 if after 5 PM
        if now.hour >= 17:
            next_open = now + timedelta(days=1)
            next_open = next_open.replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            next_open = now  # Market is open
    
    return next_open

def calculate_time_until_next_signal(current_time, signal_interval_minutes=5):
    """Calculate time until next signal generation"""
    next_signal = current_time + timedelta(minutes=signal_interval_minutes)
    next_signal = next_signal.replace(second=0, microsecond=0)
    return next_signal

def get_optimal_trading_hours():
    """Get optimal trading hours based on market sessions"""
    # London-NY overlap (8 AM - 12 PM EST) is typically most volatile
    optimal_hours = {
        'start_hour': 8,  # 8 AM EST
        'end_hour': 12    # 12 PM EST
    }
    return optimal_hours

def is_optimal_trading_time():
    """Check if current time is during optimal trading hours"""
    optimal_hours = get_optimal_trading_hours()
    current_hour = datetime.now().hour
    
    return optimal_hours['start_hour'] <= current_hour < optimal_hours['end_hour']
