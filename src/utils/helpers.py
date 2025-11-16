import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

def calculate_percentage_change(initial, final):
    """Calculate percentage change"""
    return (final - initial) / initial * 100

def format_currency(amount):
    """Format number as currency"""
    return f"${amount:,.2f}"

def format_percentage(value):
    """Format number as percentage"""
    return f"{value:.2%}"

def safe_divide(numerator, denominator, default=0):
    """Safely divide two numbers, return default if denominator is 0"""
    return numerator / denominator if denominator != 0 else default

def datetime_to_str(dt, format='%Y-%m-%d %H:%M:%S'):
    """Convert datetime to string"""
    return dt.strftime(format)

def str_to_datetime(date_str, format='%Y-%m-%d %H:%M:%S'):
    """Convert string to datetime"""
    return datetime.strptime(date_str, format)

def save_json(data, filepath):
    """Save data to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, default=str)

def load_json(filepath):
    """Load data from JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)

def calculate_rolling_mean(series, window=20):
    """Calculate rolling mean"""
    return series.rolling(window=window).mean()

def calculate_rolling_std(series, window=20):
    """Calculate rolling standard deviation"""
    return series.rolling(window=window).std()

def detect_outliers_iqr(series, multiplier=1.5):
    """Detect outliers using IQR method"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    return (series < lower_bound) | (series > upper_bound)
