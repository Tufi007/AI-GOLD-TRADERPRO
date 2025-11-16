import pandas as pd
import numpy as np

class MultiTimeframeFeatures:
    def __init__(self):
        self.timeframes = ['5m', '15m', '1h', '4h']
    
    def create_cross_timeframe_features(self, df_dict):
        """Create features across multiple timeframes"""
        features = {}
        
        # Use highest timeframe as base
        base_tf = '1h'
        if base_tf not in df_dict:
            return pd.DataFrame()
            
        base_df = df_dict[base_tf].copy()
        
        # Slope differences between timeframes
        for tf in ['5m', '15m']:
            if tf in df_dict:
                # Calculate slopes
                base_slope = self._calculate_slope(base_df['Close'], period=5)
                tf_slope = self._calculate_slope(df_dict[tf]['Close'], period=5)
                
                # Align timeframes and calculate difference
                aligned_slope = tf_slope.reindex(base_df.index, method='ffill')
                features[f'slope_diff_{tf}_vs_{base_tf}'] = aligned_slope - base_slope
        
        # Momentum confirmation
        for indicator in ['rsi_14', 'macd']:
            base_values = base_df.get(indicator, pd.Series(index=base_df.index))
            for tf in self.timeframes:
                if tf in df_dict and indicator in df_dict[tf]:
                    tf_values = df_dict[tf][indicator].reindex(base_df.index, method='ffill')
                    features[f'{indicator}_confirmation_{tf}'] = (
                        np.sign(base_values) == np.sign(tf_values)
                    ).astype(int)
        
        return pd.DataFrame(features, index=base_df.index)
    
    def _calculate_slope(self, series, period=5):
        """Calculate linear regression slope"""
        if len(series) < period:
            return pd.Series(index=series.index)
            
        slopes = []
        for i in range(len(series)):
            if i < period:
                slopes.append(np.nan)
            else:
                y = series.iloc[i-period:i].values
                x = np.arange(period)
                slope = np.polyfit(x, y, 1)[0]
                slopes.append(slope)
                
        return pd.Series(slopes, index=series.index)
