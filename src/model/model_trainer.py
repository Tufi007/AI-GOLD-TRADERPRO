import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging

class ModelTrainer:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def train_models(self, features, labels, model):
        """Train machine learning models"""
        if features.empty or labels.empty:
            self.logger.error("No features or labels provided for training")
            return None
        
        # Split data (time-series aware)
        X_train, X_test, y_train, y_test = self._time_series_split(features, labels)
        
        if X_train.empty:
            self.logger.error("No training data after split")
            return None
        
        # Train model
        self.logger.info(f"Training on {len(X_train)} samples")
        model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        self.logger.info(f"Training score: {train_score:.4f}")
        self.logger.info(f"Testing score: {test_score:.4f}")
        
        # Additional evaluation metrics
        y_pred = model.predict(X_test)
        self.logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        
        return model
    
    def _time_series_split(self, features, labels, test_size=0.2):
        """Time-series aware train-test split"""
        split_index = int(len(features) * (1 - test_size))
        
        X_train = features.iloc[:split_index]
        X_test = features.iloc[split_index:]
        y_train = labels.iloc[:split_index]
        y_test = labels.iloc[split_index:]
        
        return X_train, X_test, y_train, y_test
    
    def walk_forward_validation(self, features, labels, model, n_splits=5):
        """Perform walk-forward time-series cross-validation"""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        
        for train_index, test_index in tscv.split(features):
            X_train, X_test = features.iloc[train_index], features.iloc[test_index]
            y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]
            
            model.fit(X_train, y_train)
            score = model.score(X_test, y_test)
            scores.append(score)
        
        return np.mean(scores), np.std(scores)
    
    def save_model(self, model, filepath):
        """Save trained model to file"""
        joblib.dump(model, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model from file"""
        model = joblib.load(filepath)
        self.logger.info(f"Model loaded from {filepath}")
        return model
