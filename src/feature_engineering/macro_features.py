import pandas as pd
import numpy as np

class MacroFeatures:
    def __init__(self):
        self.features = {}
    
    def create_macro_features(self, market_data, macro_data):
        """Create macroeconomic-based features"""
        if macro_data.empty or market_data.empty:
            return pd.DataFrame()
        
        features = {}
        
        # Align timestamps (macro data is usually daily)
        aligned_macro = macro_data.reindex(market_data.index, method='ffill')
        
        # Price vs Macro correlations
        if 'DXY' in aligned_macro.columns:
            features['price_dxy_correlation'] = self._rolling_correlation(
                market_data['Close'], aligned_macro['DXY'], window=20
            )
            features['dxy_zscore'] = self._zscore(aligned_macro['DXY'], window=50)
        
        if 'US10Y' in aligned_macro.columns:
            features['yield_zscore'] = self._zscore(aligned_macro['US10Y'], window=50)
            features['price_yield_correlation'] = self._rolling_correlation(
                market_data['Close'], aligned_macro['US10Y'], window=20
            )
        
        if 'VIX' in aligned_macro.columns:
            features['vix_zscore'] = self._zscore(aligned_macro['VIX'], window=50)
            features['vix_spike'] = (aligned_macro['VIX'] > aligned_macro['VIX'].rolling(20).mean() + 
                                   aligned_macro['VIX'].rolling(20).std()).astype(int)
        
        return pd.DataFrame(features, index=market_data.index)
    
    def _rolling_correlation(self, series1, series2, window=20):
        """Calculate rolling correlation between two series"""
        return series1.rolling(window).corr(series2)
    
    def _zscore(self, series, window=50):
        """Calculate rolling z-score"""
        return (series - series.rolling(window).mean()) / series.rolling(window).std()
