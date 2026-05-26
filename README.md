# Bitcoin Price Prediction Using Sentiment Analysis

A machine learning project that predicts Bitcoin price movements by combining sentiment analysis from multiple sources (Reddit, Twitter/TweetEval, News RSS) with historical price data.

## Project Overview

This project leverages natural language processing and machine learning to analyze market sentiment and predict Bitcoin price movements. It integrates data from multiple sources and uses various prediction models including XGBoost, Prophet, and LSTM.

### Key Features
- **Multi-source sentiment analysis**: Reddit, TweetEval dataset, Google News RSS
- **FinBERT-based sentiment scoring**: Financial domain-specific sentiment analysis
- **MongoDB integration**: Scalable data storage and management
- **Multiple prediction models**: XGBoost classification, XGBoost regression, Prophet time-series, LSTM
- **Real-time data pipeline**: Continuous data collection and sentiment updates
- **Visualization dashboard**: Bitcoin price vs sentiment analysis plots

## Project Structure

```
Bitcoin Prediction/
├── Predictor/                          # Main prediction system
│   ├── Data.ipynb                     # Data collection & preprocessing
│   ├── Model.ipynb                    # Model training & evaluation
│   ├── bitcoin_price.csv              # Sample price data
│   └── combined_sentiments.csv        # Sample sentiment data
├── Traditional System/                 # Alternative LSTM/ARIMA approach
│   ├── LSTM_FINAL.ipynb              # LSTM model implementation
│   ├── ARIMA.ipynb                   # ARIMA model implementation
│   ├── engine.py                     # Real-time trading engine
│   ├── Continuous_Stream_Data.py     # Live price data collection
│   └── Continuous_Stream_Sentiment.py # Live sentiment collection
├── finBERT-master/                    # FinBERT model (submodule)
├── prophet-main/                      # Prophet forecasting (submodule)
├── DataCollection.py                  # Python script for data collection
├── sentiments_pipeline.py             # Sentiment analysis pipeline
├── bitcoinDataCollection.py           # Bitcoin price collection
├── .env.example                       # Environment variables template
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Installation

### Prerequisites
- Python 3.8+
- MongoDB (local or cloud)
- Git

### Setup Steps

1. **Clone the repository**
```bash
git clone https://github.com/shreyashwankhade2003/Prediction-Of-Bitcoin-Price-Using-Sentiment-Analysis.git
cd "Bitcoin Prediction"
```

2. **Create virtual environment**
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1  # Windows PowerShell
# or
source .venv/bin/activate  # Linux/macOS
```

3. **Install dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. **Set up MongoDB**
- Install MongoDB from https://www.mongodb.com/try/download/community
- Start MongoDB service:
  ```bash
  net start MongoDB  # Windows
  # or
  mongod  # Manual start
  ```

5. **Configure environment variables**
```bash
# Copy and edit .env.example
copy .env.example .env

# Add your credentials:
# MONGO_URI=mongodb://localhost:27017/
# REDDIT_CLIENT_ID=your_id
# REDDIT_CLIENT_SECRET=your_secret
```

## Data Flow

```
Reddit Posts     }
TweetEval Data   } --> FinBERT Sentiment Analysis --> MongoDB (Sentiments)
News RSS Feed    }

CoinGecko API --> Bitcoin Prices --> MongoDB (Prices)

Sentiment + Prices --> Merge --> MongoDB (Merged Data)

Merged Data --> Feature Engineering --> XGBoost/Prophet/LSTM --> Predictions
```

## Usage

### Option 1: Using Jupyter Notebooks (Recommended for Development)

1. **Start Jupyter**
```bash
jupyter notebook
```

2. **Run Predictor/Data.ipynb**
   - Cell 1: Collect sentiments from Reddit, TweetEval, News
   - Cell 2: Update timestamp formats
   - Cell 3: Merge price and sentiment data
   - Visualize results

3. **Run Predictor/Model.ipynb**
   - Load merged data
   - Train XGBoost classifier & regressor
   - Train Prophet forecasting model
   - Evaluate predictions
   - Generate reports

### Option 2: Using Python Scripts

```bash
# Collect data
python DataCollection.py

# Run sentiment pipeline
python sentiments_pipeline.py

# Collect Bitcoin prices
python bitcoinDataCollection.py
```

### Option 3: Real-time Trading Engine

```bash
# Traditional System - run in background
python "Traditional System/Continuous_Stream_Data.py" &
python "Traditional System/Continuous_Stream_Sentiment.py" &
python "Traditional System/engine.py"
```

## Data Sources

| Source | Type | API/Library |
|--------|------|------------|
| **Reddit** | Posts from r/Bitcoin | PRAW |
| **TweetEval** | Tweet sentiment dataset | Hugging Face Datasets |
| **News** | Google News Bitcoin feed | feedparser |
| **Bitcoin Prices** | Hourly market data | CoinGecko API |

## Models & Algorithms

### 1. **FinBERT Sentiment Analysis**
- Pre-trained transformer model for financial text
- Outputs: Positive/Negative/Neutral with confidence scores

### 2. **XGBoost Classification**
- Predicts price direction (up/down)
- Features: sentiment score, hour, day of week, price change
- Uses SMOTE for class balance

### 3. **XGBoost Regression**
- Predicts actual Bitcoin price
- Handles feature importance analysis

### 4. **Prophet (Time-Series)**
- Facebook's time-series forecasting library
- Captures trends and seasonality

### 5. **LSTM (Sequence Model)**
- Available in Traditional System folder
- For sequential price predictions

## Results & Metrics

The models are evaluated using:
- **Classification Metrics**: Accuracy, Precision, Recall, F1-Score
- **Regression Metrics**: MAE, MSE, RMSE
- **Visualization**: Price vs Sentiment correlation plots

## MongoDB Collections

```javascript
// bitcoin_predictor database

// Sentiments
db.sentiments.find()
{
  "_id": ObjectId,
  "source": "reddit|tweet_eval|news_rss",
  "sentiment_score": -1.0 to 1.0,
  "label": "positive|negative|neutral",
  "created_at": ISODate
}

// Prices
db.prices.find()
{
  "_id": ObjectId,
  "created_at": ISODate,
  "price": number
}

// Merged Data
db.merged_data.find()
{
  "_id": ObjectId,
  "created_at": ISODate,
  "price": number,
  "sentiment_score": number,
  "source": string,
  "label": string
}
```

## Environment Variables

Create a `.env` file with:

```env
# MongoDB
MONGO_URI=mongodb://localhost:27017/

# Reddit API
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=BitcoinSentimentApp

# Optional: Cloud services
# MONGODB_ATLAS_URI=your_atlas_connection_string
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| MongoDB connection error | Ensure MongoDB is running: `net start MongoDB` |
| SSL certificate error | Already handled in code with certifi |
| Reddit API rate limit | Increase wait times between requests |
| FinBERT model download | Check internet, model caches locally (~1GB) |
| Memory issues | Reduce batch sizes in sentiment analysis |

## Performance Considerations

- **Data Collection**: ~5-10 minutes for initial setup
- **Model Training**: ~15-30 minutes depending on data size
- **Predictions**: Real-time (<1 second per prediction)
- **Storage**: MongoDB stores indexed data for fast queries

## Future Enhancements

- [ ] Integration with more news sources
- [ ] Advanced NLP models (GPT-based sentiment)
- [ ] Real-time prediction API (FastAPI)
- [ ] Docker containerization
- [ ] Dashboard UI (Streamlit/Plotly)
- [ ] Trading bot integration
- [ ] Backtesting framework
- [ ] Portfolio optimization

## Team & Contributors

Original project team from Columbia University BDA course

## License

MIT License - See LICENSE file for details

## References

- [FinBERT Paper](https://arxiv.org/abs/1908.10063)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Prophet Documentation](https://facebook.github.io/prophet/)
- [PRAW Documentation](https://praw.readthedocs.io/)
- [CoinGecko API](https://www.coingecko.com/en/api)

## Contact & Support

For issues, questions, or contributions, please open an issue on GitHub.

---

**Last Updated**: January 31, 2026
