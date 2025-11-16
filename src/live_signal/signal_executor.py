import logging
from .telegram_bot import TradingTelegramBot
from .broker_api import BrokerAPI

class SignalExecutor:
    def __init__(self, config, telegram_bot=None, broker_api=None):
        self.config = config
        self.telegram_bot = telegram_bot
        self.broker_api = broker_api
        self.logger = logging.getLogger(__name__)
        
        self.last_executed_signal = None
        self.open_positions = []
        
    def execute_signal(self, signal):
        """Execute trading signal through configured channels"""
        if signal is None or signal['signal'] == 0:
            self.logger.debug("No signal to execute")
            return False
        
        executed = False
        
        # Send to Telegram
        if self.telegram_bot and self.config['telegram']['enabled']:
            self.telegram_bot.send_signal(signal)
            executed = True
        
        # Execute through broker API
        if self.broker_api and self.config['broker']['enabled']:
            broker_executed = self._execute_broker_order(signal)
            executed = executed or broker_executed
        
        if executed:
            self.last_executed_signal = signal
            self.logger.info(f"Signal executed: {signal['signal']} at {signal['price']}")
        
        return executed
    
    def _execute_broker_order(self, signal):
        """Execute order through broker API"""
        try:
            # Calculate position size based on risk management
            account_info = self.broker_api.get_account_info()
            if not account_info:
                return False
            
            account_balance = account_info.get('balance', 1000)  # Default to 1000 if not available
            
            # Calculate volume based on risk
            risk_amount = account_balance * self.config['risk_per_trade']
            stop_loss_pips = abs(signal['price'] - signal['sl_level'])
            pip_value = 1.0  # Adjust based on instrument
            volume = risk_amount / (stop_loss_pips * pip_value)
            
            # Place order
            success = self.broker_api.place_order(
                signal=signal['signal'],
                symbol=signal['symbol'],
                volume=volume,
                stop_loss=signal['sl_level'],
                take_profit=signal['tp_level']
            )
            
            return success
            
        except Exception as e:
            self.logger.error(f"Error executing broker order: {e}")
            return False
    
    def get_execution_status(self):
        """Get status of last execution"""
        return {
            'last_signal': self.last_executed_signal,
            'open_positions': len(self.open_positions),
            'telegram_enabled': self.telegram_bot is not None,
            'broker_enabled': self.broker_api is not None
        }
