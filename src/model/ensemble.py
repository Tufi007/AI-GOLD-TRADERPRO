import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

class EnsembleModel:
    def __init__(self, config):
        self.config = config
        self.base_models = {}
        self.meta_model = None
        self.is_fitted = False
        
    def initialize_models(self):
        """Initialize base models"""
        model_configs = {
            'lightgbm': {
                'class': lgb.LGBMClassifier,
                'params': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 7,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42
                }
            },
            'xgboost': {
                'class': xgb.XGBClassifier,
                'params': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 6,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42
                }
            },
            'random_forest': {
                'class': RandomForestClassifier,
                'params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'min_samples_split': 5,
                    'random_state': 42
                }
            }
        }
        
        for model_name in self.config.get('models', []):
            if model_name in model_configs:
                config = model_configs[model_name]
                self.base_models[model_name] = config['class'](**config['params'])
    
    def fit(self, X, y):
        """Fit ensemble models"""
        # Fit base models
        base_predictions = {}
        
        for name, model in self.base_models.items():
            print(f"Training {name}...")
            model.fit(X, y)
            
            # Get calibrated probabilities
            calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv=3)
            calibrated_model.fit(X, y)
            
            base_predictions[name] = calibrated_model.predict_proba(X)[:, 1]
        
        # Create meta-features
        meta_X = np.column_stack([base_predictions[name] for name in self.base_models.keys()])
        
        # Train meta-model
        self.meta_model = LogisticRegression(random_state=42)
        self.meta_model.fit(meta_X, y)
        
        self.is_fitted = True
    
    def predict_proba(self, X):
        """Get ensemble probabilities"""
        if not self.is_fitted:
            raise ValueError("Model not fitted yet!")
        
        base_predictions = {}
        for name, model in self.base_models.items():
            base_predictions[name] = model.predict_proba(X)[:, 1]
        
        meta_X = np.column_stack([base_predictions[name] for name in self.base_models.keys()])
        
        return self.meta_model.predict_proba(meta_X)[:, 1]
    
    def predict_with_confidence(self, X, threshold=0.65):
        """Get predictions with confidence scores"""
        probabilities = self.predict_proba(X)
        predictions = (probabilities >= threshold).astype(int)
        
        return predictions, probabilities
