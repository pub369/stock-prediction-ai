# Stock Price Prediction AI - Project Instructions

This is a machine learning project for predicting stock prices using historical data from Yahoo Finance.

## Project Overview

- **Type**: Python Machine Learning Application
- **Language**: Python 3.8+
- **Framework**: scikit-learn, TensorFlow
- **Data Source**: Yahoo Finance API (yfinance)

## Key Files

- `main.py` - Main pipeline script
- `data_fetcher.py` - StockDataFetcher class for Yahoo Finance integration
- `stock_predictor.py` - StockPredictor class with ML models
- `requirements.txt` - Project dependencies
- `README.md` - Full documentation

## Running the Project

1. Install dependencies: `pip install -r requirements.txt`
2. Run pipeline: `python main.py`
3. Change stock ticker and parameters in main.py as needed

## Key Components

### StockDataFetcher
Handles data fetching and preprocessing:
- `fetch_data()` - Downloads historical data
- `prepare_data()` - Creates sequences for ML model

### StockPredictor
ML model wrapper:
- `train()` - Trains on prepared data
- `evaluate()` - Computes performance metrics
- `predict()` - Makes price predictions
- `save_model()` / `load_model()` - Model persistence

## Available Models

- Linear Regression (fast, simple)
- Random Forest (more accurate, handles non-linearity)

## Customization Ideas

- Add LSTM neural networks for better time-series predictions
- Implement technical indicators (RSI, MACD, etc.)
- Add sentiment analysis from news/social media
- Create ensemble of multiple models
- Build REST API for real-time predictions
- Add backtesting functionality

## To-Do

- [ ] Install dependencies
- [ ] Run initial prediction pipeline
- [ ] Validate model accuracy on different stocks
- [ ] Fine-tune hyperparameters
- [ ] Extend with additional features
