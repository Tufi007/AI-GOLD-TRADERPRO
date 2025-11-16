#!/usr/bin/env python3
"""
Script to run comprehensive backtesting for AI-GOLD-TRADER
"""

import sys
import os
import pandas as pd
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from data_fetch.market_data import MarketDataFetcher
from data_fetch.macro_data import MacroDataFetcher
from feature_engineering.feature_pipeline import FeaturePipeline
from labeling.label_generator import LabelGenerator
from model.ensemble import EnsembleModel
from backtesting.walk_forward import WalkForwardBacktest
from utils.logging_config import setup_logging
import logging

def main():
    """Main backtesting function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        with open('../config/main_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info("Starting AI-GOLD-TRADER Backtest")
        
        # Initialize components
        market_fetcher = MarketDataFetcher()
        macro_fetcher = MacroDataFetcher()
        feature_pipeline = FeaturePipeline(config)
        label_generator = LabelGenerator(config)
        ensemble_model = EnsembleModel(config)
        backtester = WalkForwardBacktest(config)
        
        # Fetch data
        logger.info("Fetching market data...")
        market_data = market_fetcher.fetch_ohlcv(timeframe="1h", periods=1000)
        
        logger.info("Fetching macro data...")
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
        
        # Initialize and train ensemble model
        logger.info("Initializing ensemble model...")
        ensemble_model.initialize_models()
        
        # Run backtest
        logger.info("Running walk-forward backtest...")
        backtest_results = backtester.run_backtest(X, y, ensemble_model)
        
        # Display results
        print("\n" + "="*50)
        print("BACKTEST RESULTS")
        print("="*50)
        print(backtest_results.to_string())
        
        # Calculate average performance
        avg_accuracy = backtest_results['accuracy'].mean()
        avg_buy_accuracy = backtest_results['buy_accuracy'].mean()
        avg_sell_accuracy = backtest_results['sell_accuracy'].mean()
        
        print(f"\nAverage Accuracy: {avg_accuracy:.2%}")
        print(f"Average Buy Accuracy: {avg_buy_accuracy:.2%}")
        print(f"Average Sell Accuracy: {avg_sell_accuracy:.2%}")
        
        logger.info("Backtest completed successfully")
        
    except Exception as e:
        logger.error(f"Error in backtest: {e}")
        raise

if __name__ == "__main__":
    main()
