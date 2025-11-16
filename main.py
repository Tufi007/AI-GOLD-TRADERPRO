import yaml
import logging
from src.utils.logging_config import setup_logging
from src.data_fetch.market_data import MarketDataFetcher
from src.feature_engineering.feature_pipeline import FeaturePipeline
from src.model.ensemble import EnsembleModel
from src.model.rule_filters import RuleBasedFilters
from src.live_signal.real_time_engine import RealTimeSignalEngine
from src.live_signal.telegram_bot import TradingTelegramBot
import time

class AIGoldTrader:
    def __init__(self, config_path="config/main_config.yaml"):
        self.config = self._load_config(config_path)
        setup_logging()
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.data_fetcher = MarketDataFetcher(
            symbol=self.config['symbol'],
            source=self.config['data_sources']['market']
        )
        
        self.feature_pipeline = FeaturePipeline(self.config)
        self.rule_filters = RuleBasedFilters(self.config)
        self.model = self._initialize_model()
        
        self.signal_engine = RealTimeSignalEngine(
            model=self.model,
            feature_pipeline=self.feature_pipeline,
            rule_filters=self.rule_filters,
            config=self.config
        )
        
        if self.config['telegram']['enabled']:
            self.telegram_bot = TradingTelegramBot(
                token=self.config['telegram']['token'],
                chat_id=self.config['telegram']['chat_id'],
                signal_engine=self.signal_engine
            )
        else:
            self.telegram_bot = None
    
    def _load_config(self, config_path):
        with open(config_path, 'r') as file:
            return yaml.safe_load(file)
    
    def _initialize_model(self):
        model = EnsembleModel(self.config)
        model.initialize_models()
        # Load pre-trained weights here
        return model
    
    def run_live(self):
        """Run the live trading system"""
        self.logger.info("Starting AI-GOLD-TRADER Live System")
        
        while True:
            try:
                # Fetch latest data
                market_data = self.data_fetcher.fetch_ohlcv(timeframe="5m", periods=200)
                
                if market_data.empty:
                    self.logger.warning("No market data received")
                    continue
                
                # Generate signal
                signal = self.signal_engine.generate_signal(market_data)
                
                # Send signal if conditions met
                if signal and signal['signal'] != 0 and signal['confidence'] > self.config['min_confidence']:
                    if self.telegram_bot:
                        self.telegram_bot.send_signal(signal)
                
                # Wait before next iteration
                time.sleep(60)  # 1 minute
                
            except KeyboardInterrupt:
                self.logger.info("System stopped by user")
                break
            except Exception as e:
                self.logger.error(f"Error in main loop: {e}")
                time.sleep(60)

if __name__ == "__main__":
    trader = AIGoldTrader()
    trader.run_live()
