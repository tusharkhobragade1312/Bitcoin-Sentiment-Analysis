import os
import ssl
import time
import pandas as pd
from datetime import datetime, timedelta
from pymongo import MongoClient
from transformers import pipeline
import praw
import feedparser
import requests
import certifi
from datasets import load_dataset

# ✅ FinBERT Sentiment Analysis
finbert = pipeline("sentiment-analysis", model="yiyanghkust/finbert-tone", framework="pt")

# ✅ MongoDB Setup
client = MongoClient("mongodb://localhost:27017/")
db = client["bitcoin_data"]
sentiments_collection = db["sentiments"]
prices_collection = db["prices"]

# ✅ Reddit API credentials
REDDIT_CLIENT_ID = "KkiVGDIf7-0m5W3PjIJclQ"
REDDIT_CLIENT_SECRET = "ew3eF9Rty1WVZzF_T5D6NheUNy3zHw"
REDDIT_USER_AGENT = "BitcoinSentimentApp"

reddit = praw.Reddit(
    client_id=REDDIT_CLIENT_ID,
    client_secret=REDDIT_CLIENT_SECRET,
    user_agent=REDDIT_USER_AGENT
)

# ✅ Helper: Clean Text
def clean_text(text):
    return text.replace('\n', ' ').strip()

# ✅ Fetch Reddit posts
def fetch_reddit_data(limit=200):
    subreddit = reddit.subreddit("Bitcoin")
    posts = subreddit.search("Bitcoin", sort="new", time_filter="day", limit=limit)

    data = []
    for post in posts:
        if post.selftext and post.selftext != "[removed]":
            data.append({
                "text": clean_text(post.title + " " + post.selftext),
                "created_utc": datetime.utcfromtimestamp(post.created_utc)
            })
    return data

# ✅ Fetch TweetEval data
def fetch_tweet_eval_data(limit=500):
    try:
        ds = load_dataset("cardiffnlp/tweet_eval", "emoji")
        tweets = []
        for i, item in enumerate(ds['test']):
            if i >= limit:
                break
            text = item["text"] if "text" in item else item[0]  # Fallback
            tweets.append({
                "text": clean_text(text),
                "created_utc": datetime.utcnow()
            })
        return tweets
    except Exception as e:
        print("❌ Error fetching TweetEval data:", e)
        return []

# ✅ Fetch News using Google News RSS
def fetch_news_data_rss():
    feed_url = "https://news.google.com/rss/search?q=bitcoin&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(feed_url)
    articles = []
    for entry in feed.entries:
        articles.append({
            "text": clean_text(entry.title + " " + entry.summary),
            "created_utc": datetime(*entry.published_parsed[:6])
        })
    return articles

# ✅ Fetch historical Bitcoin prices from Coingecko
def fetch_historical_bitcoin_prices(days=30, interval="hourly"):
    try:
        url = f"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
        params = {
            "vs_currency": "usd",
            "days": days,
            "interval": interval
        }

        response = requests.get(url, params=params)
        data = response.json()

        price_data = []
        for price_entry in data["prices"]:
            timestamp = datetime.utcfromtimestamp(price_entry[0] / 1000.0)
            price = price_entry[1]
            price_data.append({
                "price_usd": price,
                "created_at": timestamp
            })

        return price_data

    except Exception as e:
        print("❌ Error fetching historical Bitcoin price data:", e)
        return []

# ✅ Process + Store Sentiment Data
def process_and_store_sentiments(data, source):
    if not data:
        print(f"⚠️ No data to process from {source}.")
        return

    sentiment_data = []
    for item in data:
        sentiment = finbert(item["text"][:512])[0]
        record = {
            "source": source,
            "sentiment": sentiment["label"],
            "score": round(sentiment["score"], 4),
            "created_at": item["created_utc"]
        }
        sentiment_data.append(record)

    df = pd.DataFrame(sentiment_data)
    df = df[['score', 'created_at']]  # Keep only score and created_at
    df['created_at'] = df['created_at'].dt.strftime('%d/%m/%y %H:%M')  # Format created_at

    # Save sentiment data combined into one CSV
    df.to_csv("combined_sentiments.csv", mode='a', header=not os.path.exists("combined_sentiments.csv"), index=False)
    print(f"✅ Saved {len(df)} rows to combined_sentiments.csv")

    # Store in MongoDB
    for entry in sentiment_data:
        sentiments_collection.insert_one({
            "source": entry["source"],
            "sentiment_score": entry["score"] if entry["sentiment"] == "positive" else -entry["score"],
            "created_at": entry["created_at"]
        })

    print(f"✅ Inserted {len(sentiment_data)} records to MongoDB")

# ✅ Store Bitcoin Price Data
def store_bitcoin_prices():
    btc_data = fetch_historical_bitcoin_prices(days=30, interval="hourly")
    if not btc_data:
        print("⚠️ No Bitcoin price data to store.")
        return

    df = pd.DataFrame(btc_data)
    df['created_at'] = df['created_at'].dt.strftime('%d/%m/%y %H:%M')  # Format created_at

    # Save Bitcoin data to CSV
    df.to_csv("bitcoin_prices.csv", index=False)
    print(f"✅ Saved {len(df)} Bitcoin price records to bitcoin_prices.csv")

    # Store in MongoDB
    prices_collection.insert_many(btc_data)
    print(f"✅ Inserted {len(btc_data)} Bitcoin price records into MongoDB")

# ✅ Main
if __name__ == "__main__":
    os.environ['SSL_CERT_FILE'] = certifi.where()

    print("📥 Fetching Reddit data...")
    reddit_data = fetch_reddit_data()
    process_and_store_sentiments(reddit_data, source="reddit")

    print("\n🐦 Fetching TweetEval data...")
    tweet_eval_data = fetch_tweet_eval_data(limit=10000)
    process_and_store_sentiments(tweet_eval_data, source="tweet_eval")

    print("\n📰 Fetching News data via Google News RSS...")
    news_data = fetch_news_data_rss()
    process_and_store_sentiments(news_data, source="news_rss")

    print("\n💰 Fetching Historical Bitcoin Price Data (Bulk)...")
    store_bitcoin_prices()

    print("\n🎉 All done!")
