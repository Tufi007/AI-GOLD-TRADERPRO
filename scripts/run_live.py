#!/usr/bin/env python3
"""
Script to run AI-GOLD-TRADER in live mode
"""

import sys
import os
import time
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from main import AIGoldTrader
from utils.logging_config import setup_logging
import logging

def main():
    """Main live trading function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Starting AI-GOLD-TRADER Live System")
        
        # Initialize the trading system
        trader = AIGoldTrader('../config/main_config.yaml')
        
        # Run the live system
        trader.run_live()
        
    except KeyboardInterrupt:
        logger.info("Live trading stopped by user")
    except Exception as e:
        logger.error(f"Error in live trading: {e}")
        raise

if __name__ == "__main__":
    main()
