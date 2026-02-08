import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os

class StockPredictor:
    """AI model for stock price prediction"""
    
    def __init__(self, model_type: str = "linear"):
        """
        Initialize the predictor
        
        Args:
            model_type (str): 'linear' or 'random_forest'
        """
        self.model_type = model_type
        if model_type == "linear":
            self.model = LinearRegression()
        elif model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError("model_type must be 'linear' or 'random_forest'")
        
        self.scaler = None
        self.is_trained = False
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Train the model
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training targets
        """
        print(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print("✓ Model trained successfully")
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model performance
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test targets
            
        Returns:
            dict: Performance metrics
        """
        if not self.is_trained:
            print("✗ Model not trained yet")
            return None
        
        predictions = self.model.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)
        
        metrics = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2
        }
        
        print(f"\n✓ Model Evaluation Metrics:")
        print(f"  - RMSE: {rmse:.6f}")
        print(f"  - MAE: {mae:.6f}")
        print(f"  - R²: {r2:.4f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X (np.ndarray): Input features
            
        Returns:
            np.ndarray: Predictions
        """
        if not self.is_trained:
            print("✗ Model not trained yet")
            return None
        
        return self.model.predict(X)
    
    def save_model(self, filepath: str = "models/stock_model.pkl"):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: str = "models/stock_model.pkl"):
        """Load model from disk"""
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"✓ Model loaded from {filepath}")
