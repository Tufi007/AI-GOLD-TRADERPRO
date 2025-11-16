import requests
import pandas as pd
from datetime import datetime, timedelta
from textblob import TextBlob

class NewsSentimentFetcher:
    def __init__(self, api_key=None):
        self.api_key = api_key
        self.base_url = "https://newsapi.org/v2/everything"
    
    def fetch_news(self, query="gold OR XAUUSD OR Federal Reserve", hours_back=24):
        """Fetch news articles and calculate sentiment"""
        if not self.api_key:
            print("NewsAPI key not provided")
            return pd.DataFrame()
            
        try:
            from_date = (datetime.now() - timedelta(hours=hours_back)).strftime('%Y-%m-%dT%H:%M:%S')
            
            params = {
                'q': query,
                'from': from_date,
                'sortBy': 'publishedAt',
                'apiKey': self.api_key,
                'language': 'en',
                'pageSize': 100
            }
            
            response = requests.get(self.base_url, params=params)
            articles = response.json().get('articles', [])
            
            sentiment_data = []
            for article in articles:
                sentiment = self._calculate_sentiment(article.get('title', '') + ' ' + article.get('description', ''))
                sentiment_data.append({
                    'timestamp': datetime.strptime(article['publishedAt'], '%Y-%m-%dT%H:%M:%SZ'),
                    'title': article['title'],
                    'sentiment': sentiment,
                    'source': article['source']['name']
                })
            
            return pd.DataFrame(sentiment_data)
            
        except Exception as e:
            print(f"Error fetching news: {e}")
            return pd.DataFrame()
    
    def _calculate_sentiment(self, text):
        """Calculate sentiment score using TextBlob"""
        if not text:
            return 0.0
            
        analysis = TextBlob(text)
        return analysis.sentiment.polarity
