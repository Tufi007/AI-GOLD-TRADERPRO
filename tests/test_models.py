import pytest
import pandas as pd
import numpy as np
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from model.ensemble import EnsembleModel

class TestEnsembleModel:
    def setup_method(self):
        self.config = {
            'models': ['lightgbm', 'xgboost', 'random_forest']
        }
        self.ensemble = EnsembleModel(self.config)
        
        # Create sample data
        np.random.seed(42)
        n_samples = 100
        n_features = 10
        
        self.X = np.random.randn(n_samples, n_features)
        self.y = np.random.randint(0, 2, n_samples)
    
    def test_initialize_models(self):
        """Test model initialization"""
        self.ensemble.initialize_models()
        
        # Check that all models are initialized
        expected_models = ['lightgbm', 'xgboost', 'random_forest']
        for model_name in expected_models:
            assert model_name in self.ensemble.base_models
        
        # Check that models are not fitted initially
        assert not self.ensemble.is_fitted
    
    def test_model_training(self):
        """Test model training"""
        self.ensemble.initialize_models()
        self.ensemble.fit(self.X, self.y)
        
        # Check that models are fitted
        assert self.ensemble.is_fitted
        assert self.ensemble.meta_model is not None
    
    def test_prediction(self):
        """Test model prediction"""
        self.ensemble.initialize_models()
        self.ensemble.fit(self.X, self.y)
        
        # Test predictions
        predictions, probabilities = self.ensemble.predict_with_confidence(self.X[:5])
        
        # Check prediction shapes
        assert predictions.shape[0] == 5
        assert probabilities.shape[0] == 5
        
        # Check probability range
        assert (probabilities >= 0).all() and (probabilities <= 1).all()

if __name__ == '__main__':
    pytest.main([__file__])
