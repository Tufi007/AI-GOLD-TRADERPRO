import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
import logging

class WalkForwardBacktest:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def run_backtest(self, features, labels, model, initial_train_size=0.7):
        """Run walk-forward backtest"""
        results = []
        
        # Create time-series split
        n_splits = 5
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        for fold, (train_index, test_index) in enumerate(tscv.split(features)):
            # Split data
            X_train, X_test = features.iloc[train_index], features.iloc[test_index]
            y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]
            
            # Train model
            model.fit(X_train, y_train)
            
            # Get predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate performance metrics
            fold_results = self._calculate_metrics(y_test, y_pred, y_prob, fold)
            results.append(fold_results)
            
            self.logger.info(f"Fold {fold + 1}/{n_splits} completed")
        
        return pd.DataFrame(results)
    
    def _calculate_metrics(self, y_true, y_pred, y_prob, fold):
        """Calculate backtest performance metrics"""
        # Basic metrics
        accuracy = np.mean(y_true == y_pred)
        
        # Buy signals performance (assuming 1 is buy, -1 is sell, 0 is hold)
        buy_signals = y_pred == 1
        sell_signals = y_pred == -1
        
        buy_accuracy = np.mean(y_true[buy_signals] == 1) if np.any(buy_signals) else 0
        sell_accuracy = np.mean(y_true[sell_signals] == -1) if np.any(sell_signals) else 0
        
        return {
            'fold': fold + 1,
            'accuracy': accuracy,
            'buy_accuracy': buy_accuracy,
            'sell_accuracy': sell_accuracy,
            'n_buy_signals': np.sum(buy_signals),
            'n_sell_signals': np.sum(sell_signals),
            'n_hold_signals': np.sum(y_pred == 0)
        }
