#!/usr/bin/env python3
"""
Stock Price Prediction AI
A machine learning model that predicts stock prices using historical data from Yahoo Finance
With optional technical indicators (RSI, MACD, Bollinger Bands, SMA)
"""

import numpy as np
import matplotlib.pyplot as plt
from data_fetcher import StockDataFetcher
from stock_predictor import StockPredictor

def main():
    print("=" * 60)
    print("Stock Price Prediction AI")
    print("=" * 60)
    
    # Configuration
    TICKER = "AAPL"  # Change to any stock ticker
    PERIOD = "2y"    # 2 years of historical data
    MODEL_TYPE = "random_forest"  # 'linear' or 'random_forest'
    LOOKBACK_DAYS = 60  # Use 60 days to predict next day
    USE_INDICATORS = True  # Enable technical indicators (improves accuracy)
    
    # Step 1: Fetch data
    print(f"\n[1] Fetching data for {TICKER}...")
    fetcher = StockDataFetcher(TICKER, period=PERIOD)
    data = fetcher.fetch_data()
    
    if data is None:
        print("Failed to fetch data. Exiting.")
        return
    
    # Step 2: Prepare data
    print("\n[2] Preparing data...")
    if USE_INDICATORS:
        X_train, X_test, y_train, y_test, scaler = fetcher.prepare_data_with_indicators(LOOKBACK_DAYS)
        # Flatten 3D data to 2D for sklearn models
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)
        print(f"   Features flattened to 2D: {X_train.shape[1]} total features")
    else:
        X_train, X_test, y_train, y_test, scaler = fetcher.prepare_data(LOOKBACK_DAYS)
    
    # Step 3: Create and train model
    print(f"\n[3] Creating {MODEL_TYPE} model...")
    predictor = StockPredictor(model_type=MODEL_TYPE)
    predictor.train(X_train, y_train)
    
    # Step 4: Evaluate model
    print("\n[4] Evaluating model...")
    metrics = predictor.evaluate(X_test, y_test)
    
    # Step 5: Make predictions
    print("\n[5] Making predictions...")
    predictions = predictor.predict(X_test)
    
    # Inverse transform to get actual prices
    # Need to create dummy arrays with all features for proper inverse transform
    n_features = 10 if USE_INDICATORS else 1
    
    if USE_INDICATORS:
        # Create dummy arrays with 10 features (only first column matters for price)
        dummy_pred = np.zeros((len(predictions), n_features))
        dummy_pred[:, 0] = predictions
        predictions_actual = scaler.inverse_transform(dummy_pred)[:, 0]
        
        dummy_test = np.zeros((len(y_test), n_features))
        dummy_test[:, 0] = y_test
        y_test_actual = scaler.inverse_transform(dummy_test)[:, 0]
    else:
        predictions_actual = scaler.inverse_transform(predictions.reshape(-1, 1))
        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    # Print sample predictions
    print(f"\nSample Predictions (first 5 days):")
    print(f"{'Actual':<12} | {'Predicted':<12} | {'Error %':<10}")
    print("-" * 37)
    for i in range(min(5, len(predictions_actual))):
        if USE_INDICATORS:
            actual = y_test_actual[i]
            pred = predictions_actual[i]
        else:
            actual = y_test_actual[i, 0]
            pred = predictions_actual[i, 0]
        error_pct = abs((actual - pred) / actual) * 100
        print(f"${actual:<11.2f} | ${pred:<11.2f} | {error_pct:<9.2f}%")
    
    # Step 6: Save model
    print("\n[6] Saving model...")
    predictor.save_model()
    
    # Step 7: Visualize results
    print("\n[7] Creating visualization...")
    plt.figure(figsize=(14, 6))
    
    # Plot test predictions
    test_dates = range(len(y_test_actual))
    plt.plot(test_dates, y_test_actual, label='Actual Price', linewidth=2, marker='o', markersize=3)
    plt.plot(test_dates, predictions_actual, label='Predicted Price', linewidth=2, marker='s', markersize=3)
    
    plt.xlabel('Days', fontsize=12)
    plt.ylabel('Price ($)', fontsize=12)
    indicator_text = " (With Indicators)" if USE_INDICATORS else ""
    plt.title(f'{TICKER} Stock Price Prediction{indicator_text}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('data/prediction_plot.png', dpi=150)
    print("✓ Plot saved to data/prediction_plot.png")
    plt.show()
    
    print("\n" + "=" * 60)
    print("✓ Stock prediction pipeline completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    main()
