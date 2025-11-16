import pandas as pd
import numpy as np

class TechnicalIndicators:
    def __init__(self):
        self.indicators = {}
    
    def calculate_all_indicators(self, df):
        """Calculate comprehensive technical indicators without external packages"""
        if df.empty:
            return df
            
        try:
            # Make a copy to avoid modifying original
            result_df = df.copy()
            
            # Trend indicators - EMAs
            result_df['ema_5'] = self._ema(result_df['Close'], 5)
            result_df['ema_10'] = self._ema(result_df['Close'], 10)
            result_df['ema_20'] = self._ema(result_df['Close'], 20)
            result_df['ema_50'] = self._ema(result_df['Close'], 50)
            result_df['ema_100'] = self._ema(result_df['Close'], 100)
            
            # Trend indicators - SMAs
            result_df['sma_20'] = self._sma(result_df['Close'], 20)
            result_df['sma_50'] = self._sma(result_df['Close'], 50)
            result_df['sma_100'] = self._sma(result_df['Close'], 100)
            
            # Momentum indicators - RSI
            result_df['rsi_7'] = self._rsi(result_df['Close'], 7)
            result_df['rsi_14'] = self._rsi(result_df['Close'], 14)
            result_df['rsi_21'] = self._rsi(result_df['Close'], 21)
            
            # Momentum indicators - MACD
            macd_line, macd_signal, macd_histogram = self._macd(result_df['Close'])
            result_df['macd'] = macd_line
            result_df['macd_signal'] = macd_signal
            result_df['macd_histogram'] = macd_histogram
            
            # Volatility indicators - Bollinger Bands
            bb_upper, bb_lower, bb_middle = self._bollinger_bands(result_df['Close'])
            result_df['bb_upper'] = bb_upper
            result_df['bb_lower'] = bb_lower
            result_df['bb_middle'] = bb_middle
            result_df['bb_width'] = (bb_upper - bb_lower) / bb_middle
            
            # Volatility indicators - ATR
            result_df['atr_7'] = self._atr(result_df, 7)
            result_df['atr_14'] = self._atr(result_df, 14)
            
            # Volume indicators (if available)
            if 'Volume' in result_df.columns:
                result_df['obv'] = self._obv(result_df['Close'], result_df['Volume'])
                result_df['volume_sma'] = self._sma(result_df['Volume'], 20)
            
            # Additional custom indicators
            result_df['price_rate_of_change'] = self._roc(result_df['Close'], 10)
            result_df['volatility'] = result_df['Close'].rolling(20).std()
            
            return result_df
            
        except Exception as e:
            print(f"Error calculating indicators: {e}")
            return df
    
    def _ema(self, series, period):
        """Exponential Moving Average"""
        return series.ewm(span=period, adjust=False).mean()
    
    def _sma(self, series, period):
        """Simple Moving Average"""
        return series.rolling(window=period).mean()
    
    def _rsi(self, prices, period=14):
        """Relative Strength Index"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _macd(self, prices, fast=12, slow=26, signal=9):
        """MACD Indicator"""
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        macd_signal = macd_line.ewm(span=signal, adjust=False).mean()
        macd_histogram = macd_line - macd_signal
        return macd_line, macd_signal, macd_histogram
    
    def _bollinger_bands(self, prices, period=20, std_dev=2):
        """Bollinger Bands"""
        middle_band = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper_band = middle_band + (std * std_dev)
        lower_band = middle_band - (std * std_dev)
        return upper_band, lower_band, middle_band
    
    def _atr(self, df, period=14):
        """Average True Range"""
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        true_range = np.maximum(high_low, np.maximum(high_close, low_close))
        atr = true_range.rolling(window=period).mean()
        return atr
    
    def _obv(self, close, volume):
        """On Balance Volume"""
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        return obv
    
    def _roc(self, series, period):
        """Rate of Change"""
        return series.pct_change(period) * 100
    
    def _hull_moving_average(self, series, period=14):
        """Hull Moving Average"""
        half_length = int(period / 2)
        sqrt_length = int(np.sqrt(period))
        
        wma_half = series.rolling(half_length).mean()
        wma_full = series.rolling(period).mean()
        
        hull_series = 2 * wma_half - wma_full
        return hull_series.rolling(sqrt_length).mean()