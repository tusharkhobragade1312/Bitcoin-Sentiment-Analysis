import requests
import pandas as pd
from datetime import datetime

def fetch_bitcoin_price_data():
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {
        "vs_currency": "usd",
        "days": "30"  # Automatically gives hourly data
    }

    response = requests.get(url, params=params)
    data = response.json()

    if 'prices' not in data:
        print("❌ Error: 'prices' key not found in response.")
        print("Response:", data)
        return

    prices = data['prices']  # Each item: [timestamp in ms, price]

    # Convert to DataFrame
    df = pd.DataFrame(prices, columns=["timestamp", "price"])
    df["created_at"] = pd.to_datetime(df["timestamp"], unit="ms")
    
    # Format created_at to dd/mm/yy hh:mm
    df["created_at"] = df["created_at"].dt.strftime("%d/%m/%y %H:%M")

    df = df[["created_at", "price"]]

    # Save to CSV
    df.to_csv("bitcoin_price.csv", index=False)
    print("✅ Bitcoin price data saved to bitcoin_price.csv with formatted timestamp.")

# Run it
fetch_bitcoin_price_data()
