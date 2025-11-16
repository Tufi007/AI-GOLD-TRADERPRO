import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

class MacroDataFetcher:
    def __init__(self):
        self.macro_symbols = {
            'DXY': 'DX=F',      # US Dollar Index
            'US10Y': '^TNX',    # 10-Year Treasury Yield
            'VIX': '^VIX',      # Volatility Index
            'SPX': '^GSPC'      # S&P 500
        }
    
    def fetch_macro_data(self, symbols=None, periods=1000):
        """Fetch macroeconomic data"""
        if symbols is None:
            symbols = list(self.macro_symbols.keys())
            
        macro_data = {}
        
        for symbol in symbols:
            if symbol in self.macro_symbols:
                try:
                    data = yf.download(self.macro_symbols[symbol], period=f"{periods}d", interval="1d")
                    macro_data[symbol] = data['Close']
                except Exception as e:
                    print(f"Error fetching {symbol}: {e}")
                    macro_data[symbol] = pd.Series()
        
        return pd.DataFrame(macro_data)
