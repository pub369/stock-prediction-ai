import yfinance as yf
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import MACD
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from technical_indicators import calculate_rsi, calculate_macd

class StockDataFetcher:
    """Fetches stock data from Yahoo Finance API"""
    
    def __init__(self, ticker: str, period: str = "1y"):
        """
        Initialize the data fetcher
        
        Args:
            ticker (str): Stock ticker symbol (e.g., 'AAPL', 'MSFT')
            period (str): Time period for data (default: '1y')
        """
        self.ticker = ticker
        self.period = period
        self.data = None
    
    def fetch_data(self) -> pd.DataFrame:
        """Fetch stock data from Yahoo Finance"""
        print(f"Fetching data for {self.ticker}...")
        try:
            self.data = yf.download(
                self.ticker, 
                period=self.period, 
                progress=False
            )
            print(f"✓ Data fetched successfully. Shape: {self.data.shape}")
            return self.data
        except Exception as e:
            print(f"✗ Error fetching data: {e}")
            return None
    
    def prepare_data(self, lookback_days: int = 60) -> tuple:
        """
        Prepare data for model training
        
        Args:
            lookback_days (int): Number of previous days to use as features
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test, scaler)
        """
        if self.data is None:
            self.fetch_data()
        
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.model_selection import train_test_split
        
        # Use closing price
        data = self.data['Close'].values.reshape(-1, 1)
        
        # Normalize data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        # Create sequences
        X, y = [], []
        for i in range(lookback_days, len(scaled_data)):
            X.append(scaled_data[i-lookback_days:i, 0])
            y.append(scaled_data[i, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Split data (80-20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        print(f"✓ Data prepared. Training: {X_train.shape}, Testing: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test, scaler
    
    def prepare_data_with_indicators(self, lookback_days: int = 60) -> tuple:
        """
        Prepare data with technical indicators for better predictions
        
        Uses: RSI, MACD, Bollinger Bands, SMA, EMA
        
        Args:
            lookback_days (int): Number of previous days to use as features
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test, scaler)
        """
        if self.data is None:
            self.fetch_data()
        
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.model_selection import train_test_split
        
        print("📊 Calculating technical indicators...")
        
        # Get closing prices as a clean series
        close_prices = self.data['Close'].copy()
        close_prices = pd.Series(close_prices.values.flatten())
        
        # Calculate indicators
        rsi = TechnicalIndicators.calculate_rsi(close_prices, period=14)
        macd, signal, histogram = TechnicalIndicators.calculate_macd(close_prices)
        upper_bb, middle_bb, lower_bb = TechnicalIndicators.calculate_bollinger_bands(close_prices, period=20)
        sma20 = TechnicalIndicators.calculate_sma(close_prices, period=20)
        sma50 = TechnicalIndicators.calculate_sma(close_prices, period=50)
        
        # Combine into dataframe
        data_dict = {
            'price': close_prices.values.flatten(),
            'rsi': rsi.values.flatten(),
            'macd': macd.values.flatten(),
            'macd_signal': signal.values.flatten(),
            'macd_histogram': histogram.values.flatten(),
            'bb_upper': upper_bb.values.flatten(),
            'bb_middle': middle_bb.values.flatten(),
            'bb_lower': lower_bb.values.flatten(),
            'sma20': sma20.values.flatten(),
            'sma50': sma50.values.flatten()
        }
        
        # Create DataFrame
        features_df = pd.DataFrame(data_dict)
        
        # Fill NaN values (backward fill then forward fill)
        features_df = features_df.bfill().ffill()
        
        # Drop rows with remaining NaN
        features_df = features_df.dropna()
        
        print(f"✓ Features shape: {features_df.shape}")
        print(f"  Indicators: {', '.join(features_df.columns[1:])}")
        
        # Normalize data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(features_df)
        
        # Create sequences
        X, y = [], []
        for i in range(lookback_days, len(scaled_data)):
            X.append(scaled_data[i-lookback_days:i, :])  # All features
            y.append(scaled_data[i, 0])  # Close price only
        
        X = np.array(X)
        y = np.array(y)
        
        # Reshape X for multi-feature input
        # X shape: (samples, lookback_days, num_features)
        
        # Split data (80-20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        print(f"✓ Data prepared with indicators!")
        print(f"  Training: {X_train.shape}, Testing: {X_test.shape}")
        print(f"  Features per sample: {X_train.shape[-1]}")
        
        return X_train, X_test, y_train, y_test, scaler
def fetch_stock_data(ticker, start="2023-01-01", end="2024-01-01"):
    df = yf.download(ticker, start=start, end=end)

    if df.empty:
        raise ValueError("No se pudieron obtener datos")

    # Ensure Close prices are 1-dimensional numpy array
    close_prices = df["Close"].to_numpy().flatten()
    # Convert back to Series with original index for ta library
    close_prices = pd.Series(close_prices, index=df.index)

    # ===== RSI =====
    rsi = RSIIndicator(close=close_prices, window=14)
    df["RSI"] = rsi.rsi()

    # ===== MACD =====
    macd = MACD(
        close=close_prices,
        window_fast=12,
        window_slow=26,
        window_sign=9
    )

    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()

    return df