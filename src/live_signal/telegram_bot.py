import telegram
from telegram.ext import Updater, CommandHandler, MessageHandler, Filters
import logging

class TradingTelegramBot:
    def __init__(self, token, chat_id, signal_engine):
        self.bot = telegram.Bot(token=token)
        self.chat_id = chat_id
        self.signal_engine = signal_engine
        self.logger = logging.getLogger(__name__)
        
    def send_signal(self, signal):
        """Send trading signal to Telegram"""
        if signal is None:
            return
            
        try:
            emoji = "🟢" if signal['signal'] == 1 else "🔴" if signal['signal'] == -1 else "⚪"
            
            message = f"""
{emoji} **AI-GOLD-TRADER SIGNAL** {emoji}

💎 **Symbol**: {signal['symbol']}
🎯 **Signal**: {self._signal_to_text(signal['signal'])}
📊 **Confidence**: {signal['confidence']:.2%}
💰 **Current Price**: ${signal['price']:.2f}

🎯 **Take Profit**: ${signal['tp_level']:.2f}
🛑 **Stop Loss**: ${signal['sl_level']:.2f}

⏰ **Time**: {signal['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}
            """
            
            self.bot.send_message(
                chat_id=self.chat_id,
                text=message,
                parse_mode='Markdown'
            )
            
            self.logger.info("Signal sent to Telegram")
            
        except Exception as e:
            self.logger.error(f"Error sending Telegram message: {e}")
    
    def _signal_to_text(self, signal):
        if signal == 1:
            return "BUY 🟢"
        elif signal == -1:
            return "SELL 🔴"
        else:
            return "NEUTRAL ⚪"
    
    def start_bot(self):
        """Start the Telegram bot for commands"""
        # Implementation for interactive commands
        # /status, /performance, /last_signal, etc.
        pass
