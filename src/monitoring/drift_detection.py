import pandas as pd
import numpy as np
from scipy import stats
import logging

class DriftDetector:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.reference_distribution = None
        
    def set_reference_distribution(self, features):
        """Set reference distribution for drift detection"""
        self.reference_distribution = {
            'mean': features.mean(),
            'std': features.std(),
            'skew': features.skew(),
            'kurtosis': features.kurtosis()
        }
    
    def detect_drift(self, current_features, threshold=0.05):
        """Detect feature drift using statistical tests"""
        if self.reference_distribution is None:
            self.logger.warning("No reference distribution set")
            return {}
        
        drift_results = {}
        
        for column in current_features.columns:
            if column in self.reference_distribution['mean']:
                # KS test for distribution similarity
                ks_stat, p_value = stats.ks_2samp(
                    self.reference_distribution[column], 
                    current_features[column]
                )
                
                # Mean drift test
                mean_drift = abs(current_features[column].mean() - 
                               self.reference_distribution['mean'][column])
                mean_drift_pct = mean_drift / self.reference_distribution['std'][column]
                
                drift_results[column] = {
                    'ks_p_value': p_value,
                    'mean_drift': mean_drift,
                    'mean_drift_pct': mean_drift_pct,
                    'is_drifted': p_value < threshold or mean_drift_pct > 2.0
                }
        
        return drift_results
    
    def generate_drift_report(self, drift_results):
        """Generate human-readable drift report"""
        drifted_features = [col for col, result in drift_results.items() if result['is_drifted']]
        
        report = f"""
        DRIFT DETECTION REPORT
        ======================
        Total Features Checked: {len(drift_results)}
        Drifted Features: {len(drifted_features)}
        
        Drifted Features:
        {', '.join(drifted_features) if drifted_features else 'None'}
        """
        
        return report
