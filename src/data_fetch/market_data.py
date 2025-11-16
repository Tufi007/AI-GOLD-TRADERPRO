import yfinance as yf
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import time

class MarketDataFetcher:
    def __init__(self, symbol="XAUUSD", source="yfinance"):
        self.symbol = symbol
        self.source = source
        self.symbol_map = {
            "XAUUSD": "GC=F",  # Gold Futures
            "GOLD": "GC=F",    # Alternative symbol
            "GOLDUSD": "GC=F", # Another alternative
        }
        
    def fetch_ohlcv(self, timeframe="1h", periods=1000):
        """Fetch OHLCV data with multiple timeframe support and fallback symbols"""
        try:
            # Map timeframe to yfinance interval
            interval_map = {
                "1m": "1m", "5m": "5m", "15m": "15m",
                "1h": "1h", "4h": "1h", "daily": "1d"
            }
            
            if self.source == "yfinance":
                # Try multiple symbols for gold
                symbols_to_try = [self.symbol_map.get(self.symbol, self.symbol), "GC=F", "GLD"]
                
                for symbol in symbols_to_try:
                    try:
                        print(f"Trying symbol: {symbol}")
                        data = yf.download(symbol, period=f"{periods}d", interval=interval_map[timeframe])
                        
                        if not data.empty:
                            print(f"Successfully fetched data for {symbol}")
                            
                            # Resample if needed for 4h
                            if timeframe == "4h":
                                data = data.resample('4H').agg({
                                    'Open': 'first',
                                    'High': 'max', 
                                    'Low': 'min',
                                    'Close': 'last',
                                    'Volume': 'sum'
                                })
                            
                            return data
                            
                    except Exception as e:
                        print(f"Failed with {symbol}: {e}")
                        continue
                
                # If all symbols fail, create sample data for testing
                print("All symbols failed, creating sample data for testing...")
                return self._create_sample_data(periods)
                
            elif self.source == "tradingview":
                # Implement TradingView API call
                return self._fetch_tradingview_data(timeframe, periods)
                
        except Exception as e:
            print(f"Error fetching market data: {e}")
            return self._create_sample_data(periods)
    
    def _fetch_tradingview_data(self, timeframe, periods):
        """Fetch data from TradingView"""
        # Placeholder for TradingView API implementation
        print("TradingView API not implemented, using sample data")
        return self._create_sample_data(periods)
    
    def _create_sample_data(self, periods):
        """Create sample gold price data for testing when live data fails"""
        dates = pd.date_range(end=datetime.now(), periods=periods, freq='H')
        
        # Create realistic gold price data (around $2000 range)
        base_price = 2000
        volatility = 10
        
        np.random.seed(42)  # For reproducible results
        returns = np.random.normal(0, 0.002, periods)  # Small random returns
        
        prices = [base_price]
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        data = pd.DataFrame({
            'Open': [p * (1 + np.random.normal(0, 0.001)) for p in prices],
            'High': [p * (1 + abs(np.random.normal(0, 0.002))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.002))) for p in prices],
            'Close': prices,
            'Volume': np.random.randint(1000, 10000, periods)
        }, index=dates)
        
        # Ensure High >= Open, High >= Close, Low <= Open, Low <= Close
        data['High'] = data[['Open', 'Close', 'High']].max(axis=1)
        data['Low'] = data[['Open', 'Close', 'Low']].min(axis=1)
        
        print("Using sample data for testing")
        return data
