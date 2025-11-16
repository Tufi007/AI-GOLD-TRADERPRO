#!/usr/bin/env python3
"""
Script to monitor AI-GOLD-TRADER performance
"""

import sys
import os
import pandas as pd
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from monitoring.performance_tracker import PerformanceTracker
from monitoring.drift_detection import DriftDetector
from utils.logging_config import setup_logging
import logging

def main():
    """Main performance monitoring function"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # Load configuration
        with open('../config/main_config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info("Starting AI-GOLD-TRADER Performance Monitoring")
        
        # Initialize monitoring components
        performance_tracker = PerformanceTracker(config)
        drift_detector = DriftDetector(config)
        
        # Load recent performance data (in a real system, this would come from live tracking)
        # For demo purposes, we'll create some sample data
        
        # Generate performance report
        performance_report = performance_tracker.generate_performance_report()
        print(performance_report)
        
        # Check for feature drift (this would use actual current features in live system)
        logger.info("Performance monitoring completed")
        
        # In a real implementation, you would:
        # 1. Load actual trade history
        # 2. Calculate current performance metrics
        # 3. Check for feature/data drift
        # 4. Generate alerts if necessary
        # 5. Update dashboards/reports
        
    except Exception as e:
        logger.error(f"Error in performance monitoring: {e}")
        raise

if __name__ == "__main__":
    main()
