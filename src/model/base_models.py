import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

class BaseModelFactory:
    def __init__(self, config):
        self.config = config
    
    def create_model(self, model_name):
        """Create base model instance"""
        if model_name == 'lightgbm':
            return lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        elif model_name == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )
        elif model_name == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )
        elif model_name == 'logistic_regression':
            return LogisticRegression(random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def create_calibrated_model(self, model, X, y):
        """Create calibrated version of the model"""
        calibrated_model = CalibratedClassifierCV(model, method='isotonic', cv=3)
        calibrated_model.fit(X, y)
        return calibrated_model
