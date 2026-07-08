"""
Prepares raw synthetic traffic data for machine learning.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import logging

from src.config import DATA_DIR, MODELS_DIR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TrafficDataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        # Features that need scaling
        self.num_features = ['vehicles_arriving', 'prev_15m_traffic', 'moving_avg_1h']
        self.feature_columns = None # To enforce column order during inference

    def _cyclic_encode(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms cyclical time features into sine and cosine components."""
        df = df.copy()
        
        # Hour encoding (24 hours)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Minute encoding (60 minutes)
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
        
        # Day of week encoding (7 days)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Drop the original cyclic columns to avoid redundancy
        df.drop(columns=['hour', 'minute', 'day_of_week'], inplace=True)
        return df

    def preprocess_training_data(self, df: pd.DataFrame, test_size: float = 0.2):
        """Full pipeline for training: encodes, chronologically splits, and scales."""
        logging.info("Starting preprocessing pipeline...")
        
        # 1. Sort chronologically (CRITICAL for time-series)
        df = df.sort_values(by=['timestamp', 'lane']).reset_index(drop=True)
        
        # 2. Cyclic Encoding
        df = self._cyclic_encode(df)
        
        # 3. One-Hot Encoding for 'lane'
        # We explicitly define the categories so the columns are always the same
        df = pd.get_dummies(df, columns=['lane'], prefix='lane', dtype=int)
        
        # Ensure all 4 lane columns exist even if one was missing in a subset
        for l in ['lane_North', 'lane_South', 'lane_East', 'lane_West']:
            if l not in df.columns:
                df[l] = 0
                
        # 4. Drop non-predictive columns
        # We drop timestamp because the model only needs the cyclical math, not the exact date
        df.drop(columns=['timestamp'], inplace=True)

        # 5. Chronological Train/Test Split
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        # Separate Features (X) and Target (y)
        X_train = train_df.drop(columns=['target_next_15m'])
        y_train = train_df['target_next_15m']
        X_test = test_df.drop(columns=['target_next_15m'])
        y_test = test_df['target_next_15m']
        
        # Store expected feature order for production inference
        self.feature_columns = X_train.columns.tolist()

        # 6. Feature Scaling (Fit on Train, Transform on Train AND Test)
        X_train[self.num_features] = self.scaler.fit_transform(X_train[self.num_features])
        X_test[self.num_features] = self.scaler.transform(X_test[self.num_features])
        
        logging.info(f"Train set size: {X_train.shape}")
        logging.info(f"Test set size: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test

    def save_artifacts(self):
        """Saves the scaler and feature names for live inference."""
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(self.scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
        joblib.dump(self.feature_columns, os.path.join(MODELS_DIR, "feature_columns.joblib"))
        logging.info("Saved scaler and feature artifacts to disk.")

if __name__ == "__main__":
    # Load raw data
    raw_data_path = os.path.join(DATA_DIR, "raw", "synthetic_traffic.csv")
    df_raw = pd.read_csv(raw_data_path, parse_dates=['timestamp'])
    
    # Preprocess
    preprocessor = TrafficDataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_training_data(df_raw)
    preprocessor.save_artifacts()
    
    # Save processed data for the training script
    os.makedirs(os.path.join(DATA_DIR, "processed"), exist_ok=True)
    X_train['target'] = y_train
    X_test['target'] = y_test
    X_train.to_csv(os.path.join(DATA_DIR, "processed", "train.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_DIR, "processed", "test.csv"), index=False)
    
    logging.info("Preprocessed data saved successfully.")