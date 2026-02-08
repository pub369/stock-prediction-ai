# Stock Price Prediction AI

A machine learning application that predicts stock prices using historical data from Yahoo Finance API.

## 🎯 Features

- **Real-time Data Fetching**: Downloads stock data directly from Yahoo Finance
- **Multiple ML Models**: Linear Regression and Random Forest algorithms
- **Data Preprocessing**: Automatic normalization and sequence creation
- **Technical Indicators**: RSI, MACD, Bollinger Bands, SMA, EMA, ATR, Momentum
- **Model Evaluation**: RMSE, MAE, and R² metrics
- **Visualization**: Plots predictions vs actual prices
- **Model Comparison**: Side-by-side comparison with/without indicators
- **Model Persistence**: Save and load trained models

## 📋 Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Prediction Pipeline (with Technical Indicators)

```bash
python main.py  # Uses technical indicators by default
```

Edit `main.py` to disable indicators:
```python
USE_INDICATORS = False  # Change to True for enhanced predictions
```

### 3. Compare Models (with vs without indicators)

```bash
python compare_models.py  # Side-by-side comparison
```

### 3. Customize Configuration

Edit `main.py` to change:
- `TICKER`: Stock symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
- `PERIOD`: Historical data period (e.g., '1y', '2y', '5y')
- `MODEL_TYPE`: Algorithm to use ('linear' or 'random_forest')
- `LOOKBACK_DAYS`: Number of days for feature window

## 📊 Project Structure

```
stock-prediction-ai/
├── main.py                 # Main pipeline script (with indicators support)
├── compare_models.py       # Compare with vs without indicators
├── data_fetcher.py         # Yahoo Finance data fetcher class
├── stock_predictor.py      # ML model and prediction class
├── technical_indicators.py # Technical indicators library
├── requirements.txt        # Python dependencies
├── data/                   # Data and visualization outputs
│   ├── prediction_plot.png
│   └── comparison_plot.png
├── models/                 # Saved trained models
│   └── stock_model.pkl
└── README.md              # This file
```

## 📈 How It Works

1. **Data Fetching**: Downloads historical OHLCV data for a stock
2. **Data Preparation**: Normalizes prices and creates time sequences
3. **Model Training**: Trains on 80% of data
4. **Evaluation**: Tests on 20% of data with performance metrics
5. **Prediction**: Makes predictions on test set
6. **Visualization**: Plots actual vs predicted prices

## 🧠 Available Models

### Linear Regression
- Fast training
- Good for linear trends
- Lower accuracy on complex patterns

### Random Forest
- Handles non-linear patterns
- More accurate generally
- Slightly slower training

## 📊 Technical Indicators

The model can optionally use 9 technical indicators to improve predictions:

| Indicator | Purpose | Default Period |
|-----------|---------|-----------------|
| **RSI** | Momentum (Overbought/Oversold) | 14 |
| **MACD** | Trend changes detection | 12, 26, 9 |
| **Bollinger Bands** | Volatility & extremes | 20, 2σ |
| **SMA20** | Short-term trend | 20 |
| **SMA50** | Long-term trend | 50 |
| **EMA** | Exponential smoothing | 20 |
| **ATR** | Average True Range | 14 |
| **Momentum** | Price changes | 10 |

**Usage:**
```python
# Enable indicators in main.py
USE_INDICATORS = True

# Or manually calculate
from technical_indicators import TechnicalIndicators as TI

rsi = TI.calculate_rsi(prices, period=14)
macd, signal, hist = TI.calculate_macd(prices)
upper_bb, middle_bb, lower_bb = TI.calculate_bollinger_bands(prices)
```

## 📊 Output Metrics

- **RMSE**: Root Mean Squared Error (lower is better)
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination (closer to 1 is better)

## 💡 Example Usage

```python
from data_fetcher import StockDataFetcher
from stock_predictor import StockPredictor

# Fetch data
fetcher = StockDataFetcher("TSLA", period="1y")
X_train, X_test, y_train, y_test, scaler = fetcher.prepare_data()

# Train model
predictor = StockPredictor(model_type="random_forest")
predictor.train(X_train, y_train)

# Evaluate and predict
metrics = predictor.evaluate(X_test, y_test)
predictions = predictor.predict(X_test)
```

## ⚠️ Disclaimer

This model is for educational purposes. Stock market predictions are inherently uncertain. Do not use this for real investment decisions without consulting financial professionals.

## 🤝 Contributing

Feel free to extend this project with:
- LSTM/GRU neural networks
- More sophisticated features (technical indicators, sentiment analysis)
- Ensemble methods
- Real-time prediction API

## 📝 License

Open source for educational use.
