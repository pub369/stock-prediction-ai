#!/usr/bin/env python3
"""
Comparison: Stock Price Prediction with vs without Technical Indicators
This script compares the performance of the model with and without indicators
"""

import numpy as np
import pandas as pd
from data_fetcher import StockDataFetcher
from stock_predictor import StockPredictor
import matplotlib.pyplot as plt

def compare_models(ticker="AAPL", period="2y", lookback_days=60):
    """Compare model performance with and without indicators"""
    
    print("=" * 70)
    print("COMPARISON: With vs Without Technical Indicators")
    print("=" * 70)
    
    # Fetch data
    print(f"\n[1] Fetching data for {ticker}...")
    fetcher = StockDataFetcher(ticker, period=period)
    data = fetcher.fetch_data()
    
    if data is None:
        print("Failed to fetch data. Exiting.")
        return
    
    results = {}
    
    # ============ WITHOUT INDICATORS ============
    print("\n" + "="*70)
    print("MODEL 1: WITHOUT Technical Indicators (Baseline)")
    print("="*70)
    print(f"\n[2a] Preparing data (baseline)...")
    X_train_baseline, X_test_baseline, y_train_baseline, y_test_baseline, scaler_baseline = \
        fetcher.prepare_data(lookback_days)
    
    print(f"\n[3a] Training model (baseline)...")
    predictor_baseline = StockPredictor(model_type="random_forest")
    predictor_baseline.train(X_train_baseline, y_train_baseline)
    
    print(f"\n[4a] Evaluating model (baseline)...")
    metrics_baseline = predictor_baseline.evaluate(X_test_baseline, y_test_baseline)
    
    # Get predictions
    predictions_baseline = predictor_baseline.predict(X_test_baseline)
    dummy_pred = np.zeros((len(predictions_baseline), 1))
    dummy_pred[:, 0] = predictions_baseline
    predictions_actual_baseline = scaler_baseline.inverse_transform(dummy_pred)
    
    dummy_test = np.zeros((len(y_test_baseline), 1))
    dummy_test[:, 0] = y_test_baseline
    y_test_actual_baseline = scaler_baseline.inverse_transform(dummy_test)
    
    results['baseline'] = {
        'metrics': metrics_baseline,
        'predictions': predictions_actual_baseline.flatten(),
        'actual': y_test_actual_baseline.flatten(),
        'scaler': scaler_baseline
    }
    
    # ============ WITH INDICATORS ============
    print("\n" + "="*70)
    print("MODEL 2: WITH Technical Indicators (Enhanced)")
    print("="*70)
    print(f"\n[2b] Preparing data with indicators...")
    X_train_enhanced, X_test_enhanced, y_train_enhanced, y_test_enhanced, scaler_enhanced = \
        fetcher.prepare_data_with_indicators(lookback_days)
    
    # Flatten data for sklearn
    X_train_enhanced = X_train_enhanced.reshape(X_train_enhanced.shape[0], -1)
    X_test_enhanced = X_test_enhanced.reshape(X_test_enhanced.shape[0], -1)
    
    print(f"\n[3b] Training model (with indicators)...")
    predictor_enhanced = StockPredictor(model_type="random_forest")
    predictor_enhanced.train(X_train_enhanced, y_train_enhanced)
    
    print(f"\n[4b] Evaluating model (with indicators)...")
    metrics_enhanced = predictor_enhanced.evaluate(X_test_enhanced, y_test_enhanced)
    
    # Get predictions
    predictions_enhanced = predictor_enhanced.predict(X_test_enhanced)
    dummy_pred = np.zeros((len(predictions_enhanced), 10))
    dummy_pred[:, 0] = predictions_enhanced
    predictions_actual_enhanced = scaler_enhanced.inverse_transform(dummy_pred)[:, 0]
    
    dummy_test = np.zeros((len(y_test_enhanced), 10))
    dummy_test[:, 0] = y_test_enhanced
    y_test_actual_enhanced = scaler_enhanced.inverse_transform(dummy_test)[:, 0]
    
    results['enhanced'] = {
        'metrics': metrics_enhanced,
        'predictions': predictions_actual_enhanced,
        'actual': y_test_actual_enhanced,
        'scaler': scaler_enhanced
    }
    
    # ============ COMPARISON ============
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    print(f"\n{'Metric':<20} {'Without Indicators':<25} {'With Indicators':<25} {'Improvement':<15}")
    print("-" * 85)
    
    # RMSE
    rmse_baseline = metrics_baseline['RMSE']
    rmse_enhanced = metrics_enhanced['RMSE']
    rmse_improvement = ((rmse_baseline - rmse_enhanced) / rmse_baseline) * 100
    print(f"{'RMSE':<20} {rmse_baseline:<25.6f} {rmse_enhanced:<25.6f} {rmse_improvement:>13.2f}%")
    
    # MAE
    mae_baseline = metrics_baseline['MAE']
    mae_enhanced = metrics_enhanced['MAE']
    mae_improvement = ((mae_baseline - mae_enhanced) / mae_baseline) * 100
    print(f"{'MAE':<20} {mae_baseline:<25.6f} {mae_enhanced:<25.6f} {mae_improvement:>13.2f}%")
    
    # R²
    r2_baseline = metrics_baseline['R2']
    r2_enhanced = metrics_enhanced['R2']
    print(f"{'R² Score':<20} {r2_baseline:<25.6f} {r2_enhanced:<25.6f}")
    
    # MSE
    mse_baseline = metrics_baseline['MSE']
    mse_enhanced = metrics_enhanced['MSE']
    mse_improvement = ((mse_baseline - mse_enhanced) / mse_baseline) * 100
    print(f"{'MSE':<20} {mse_baseline:<25.6f} {mse_enhanced:<25.6f} {mse_improvement:>13.2f}%")
    
    print("\n" + "="*70)
    
    # Calculate average prediction error
    error_baseline = np.mean(np.abs((results['baseline']['actual'] - results['baseline']['predictions']) / 
                                    results['baseline']['actual']) * 100)
    error_enhanced = np.mean(np.abs((results['enhanced']['actual'] - results['enhanced']['predictions']) / 
                                    results['enhanced']['actual']) * 100)
    
    print(f"\nAverage Prediction Error:")
    print(f"  Without Indicators: {error_baseline:.2f}%")
    print(f"  With Indicators:    {error_enhanced:.2f}%")
    print(f"  Improvement:        {error_baseline - error_enhanced:.2f}%")
    
    # Visualization
    print("\n[5] Creating comparison visualization...")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    
    # Baseline
    days = range(len(results['baseline']['actual']))
    axes[0].plot(days, results['baseline']['actual'], label='Actual Price', linewidth=2, marker='o', markersize=3)
    axes[0].plot(days, results['baseline']['predictions'], label='Predicted Price', linewidth=2, marker='s', markersize=3)
    axes[0].set_xlabel('Days', fontsize=11)
    axes[0].set_ylabel('Price ($)', fontsize=11)
    axes[0].set_title(f'{ticker} - WITHOUT Indicators\nRMSE: {rmse_baseline:.6f}, MAE: {mae_baseline:.6f}', 
                      fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Enhanced
    days = range(len(results['enhanced']['actual']))
    axes[1].plot(days, results['enhanced']['actual'], label='Actual Price', linewidth=2, marker='o', markersize=3)
    axes[1].plot(days, results['enhanced']['predictions'], label='Predicted Price', linewidth=2, marker='s', markersize=3)
    axes[1].set_xlabel('Days', fontsize=11)
    axes[1].set_ylabel('Price ($)', fontsize=11)
    axes[1].set_title(f'{ticker} - WITH Indicators (RSI, MACD, BB, SMA)\nRMSE: {rmse_enhanced:.6f}, MAE: {mae_enhanced:.6f}', 
                      fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('data/comparison_plot.png', dpi=150)
    print("✓ Comparison plot saved to data/comparison_plot.png")
    plt.show()
    
    print("\n" + "="*70)
    print("✓ Comparison completed successfully!")
    print("="*70)

if __name__ == "__main__":
    compare_models(ticker="AAPL", period="2y", lookback_days=60)
