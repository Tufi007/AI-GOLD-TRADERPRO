#!/usr/bin/env python3
"""
Script to train AI-GOLD-TRADER models
"""

import sys
import os
import pandas as pd
import yaml
import joblib

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from data_fetch.market_data import MarketDataFetcher
from data_fetch.macro_data import MacroDataFetcher
from feature_engineering.feature_pipeline import FeaturePipeline
from labeling.label_generator import LabelGenerator
from model.ensemble import EnsembleModel
from model.model_trainer import ModelTrainer
from utils.logging_config import setup_logging
import logging

def main():
    """Main model training function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        with open('../config/main_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info("Starting AI-GOLD-TRADER Model Training")
        
        # Initialize components
        market_fetcher = MarketDataFetcher()
        macro_fetcher = MacroDataFetcher()
        feature_pipeline = FeaturePipeline(config)
        label_generator = LabelGenerator(config)
        ensemble_model = EnsembleModel(config)
        model_trainer = ModelTrainer(config)
        
        # Fetch data
        logger.info("Fetching training data...")
        market_data = market_fetcher.fetch_ohlcv(timeframe="1h", periods=2000)  # More data for training
        macro_data = macro_fetcher.fetch_macro_data()
        
        if market_data.empty:
            logger.error("No market data fetched")
            return
        
        # Generate features
        logger.info("Generating features...")
        features = feature_pipeline.transform(market_data, macro_data)
        
        # Generate labels
        logger.info("Generating labels...")
        labels = label_generator.generate_labels(market_data, features)
        
        # Prepare training data
        X, y = label_generator.prepare_training_data(features, labels)
        
        if X.empty or y.empty:
            logger.error("No training data available")
            return
        
        logger.info(f"Training data shape: {X.shape}")
        logger.info(f"Label distribution:\n{y.value_counts()}")
        
        # Initialize and train ensemble model
        logger.info("Initializing and training ensemble model...")
        ensemble_model.initialize_models()
        ensemble_model.fit(X, y)
        
        # Validate model performance
        train_score = ensemble_model.model.score(X, y) if hasattr(ensemble_model, 'model') else 0.5
        logger.info(f"Training score: {train_score:.4f}")
        
        # Save trained model
        model_path = '../data/processed/models/ensemble_model.joblib'
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(ensemble_model, model_path)
        logger.info(f"Model saved to {model_path}")
        
        # Perform walk-forward validation
        from backtesting.walk_forward import WalkForwardBacktest
        backtester = WalkForwardBacktest(config)
        backtest_results = backtester.run_backtest(X, y, ensemble_model)
        
        logger.info("Backtest results:")
        logger.info(f"Average Accuracy: {backtest_results['accuracy'].mean():.2%}")
        
        logger.info("Model training completed successfully")
        
    except Exception as e:
        logger.error(f"Error in model training: {e}")
        raise

if __name__ == "__main__":
    main()
