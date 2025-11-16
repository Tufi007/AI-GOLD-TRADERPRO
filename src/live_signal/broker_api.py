import requests
import json
import logging
from datetime import datetime

class BrokerAPI:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.api_key = config.get('api_key')
        self.base_url = self._get_broker_url(config.get('name'))
        
    def _get_broker_url(self, broker_name):
        """Get base URL for different brokers"""
        urls = {
            'exness': 'https://api.exness.com',
            'icmarkets': 'https://icmarkets.com/trading/api',
            'oanda': 'https://api-fxtrade.oanda.com'
        }
        return urls.get(broker_name, '')
    
    def place_order(self, signal, symbol, volume, stop_loss, take_profit):
        """Place order through broker API"""
        if not self.api_key:
            self.logger.error("No API key configured")
            return False
            
        try:
            # Determine order type based on signal
            order_type = "BUY" if signal == 1 else "SELL"
            
            # Prepare order payload
            order_data = {
                'symbol': symbol,
                'type': order_type,
                'volume': volume,
                'stopLoss': stop_loss,
                'takeProfit': take_profit,
                'comment': 'AI-GOLD-TRADER'
            }
            
            # Send order request
            headers = {
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json'
            }
            
            response = requests.post(
                f'{self.base_url}/order',
                json=order_data,
                headers=headers
            )
            
            if response.status_code == 200:
                self.logger.info(f"Order placed successfully: {order_type} {volume} {symbol}")
                return True
            else:
                self.logger.error(f"Order failed: {response.text}")
                return False
                
        except Exception as e:
            self.logger.error(f"Error placing order: {e}")
            return False
    
    def get_account_info(self):
        """Get account information"""
        try:
            headers = {'Authorization': f'Bearer {self.api_key}'}
            response = requests.get(f'{self.base_url}/account', headers=headers)
            
            if response.status_code == 200:
                return response.json()
            else:
                self.logger.error(f"Failed to get account info: {response.text}")
                return None
                
        except Exception as e:
            self.logger.error(f"Error getting account info: {e}")
            return None
