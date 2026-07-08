"""
Simulates realistic historical traffic data for a 4-way intersection.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from src.config import DATA_DIR, DAYS_TO_SIMULATE, INTERVAL_MINUTES, RANDOM_STATE

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TrafficDataGenerator:
    def __init__(self, start_date: str = "2026-01-01"):
        self.start_date = pd.to_datetime(start_date)
        self.intervals = (24 * 60 // INTERVAL_MINUTES) * DAYS_TO_SIMULATE
        self.lanes = ['North', 'South', 'East', 'West']
        np.random.seed(RANDOM_STATE)
        
        # Base volume multipliers to simulate main vs cross streets
        self.lane_multipliers = {'North': 1.2, 'South': 1.2, 'East': 0.8, 'West': 0.8}

    def _get_time_features(self, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
        """Extracts time-based features from timestamps."""
        df = pd.DataFrame({'timestamp': timestamps})
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Define rush hours (7-9 AM, 4-6 PM) on weekdays
        df['is_rush_hour'] = (
            (~df['is_weekend'].astype(bool)) & 
            (((df['hour'] >= 7) & (df['hour'] <= 9)) | 
             ((df['hour'] >= 16) & (df['hour'] <= 18)))
        ).astype(int)
        
        return df

    def _generate_base_volume(self, hour: int, is_weekend: int) -> float:
        """Mathematically models human traffic patterns using Gaussian peaks."""
        if is_weekend:
            # Smooth peak around 1 PM (13:00)
            return 20 + 40 * np.exp(-0.5 * ((hour - 13) / 4) ** 2)
        else:
            # Morning peak (8 AM), Lunch (12 PM), Evening peak (17:30)
            morning = 80 * np.exp(-0.5 * ((hour - 8) / 1.5) ** 2)
            lunch = 30 * np.exp(-0.5 * ((hour - 12) / 1.0) ** 2)
            evening = 90 * np.exp(-0.5 * ((hour - 17.5) / 2.0) ** 2)
            base = 10 # late night traffic
            return base + morning + lunch + evening

    def generate_data(self) -> pd.DataFrame:
        """Generates the full synthetic dataset."""
        logging.info(f"Generating {DAYS_TO_SIMULATE} days of traffic data...")
        
        timestamps = pd.date_range(
            start=self.start_date, 
            periods=self.intervals, 
            freq=f'{INTERVAL_MINUTES}min'
        )
        
        time_df = self._get_time_features(timestamps)
        all_data = []

        for lane in self.lanes:
            lane_df = time_df.copy()
            lane_df['lane'] = lane
            
            # 1. Generate Arrivals based on time of day
            base_vols = lane_df.apply(
                lambda row: self._generate_base_volume(row['hour'] + row['minute']/60, row['is_weekend']), 
                axis=1
            )
            
            # Apply lane multiplier and add Poisson noise for realistic vehicle counts
            lane_df['vehicles_arriving'] = np.random.poisson(base_vols * self.lane_multipliers[lane])
            
            # 2. Add Weather (0 = Clear, 1 = Rain, 2 = Snow)
            # Weather events last for a few hours. We simplify by random generation here.
            lane_df['weather'] = np.random.choice([0, 1, 2], size=len(lane_df), p=[0.85, 0.10, 0.05])
            
            # 3. Add Special Events (e.g., sports game ending)
            lane_df['special_event'] = np.random.choice([0, 1], size=len(lane_df), p=[0.99, 0.01])
            lane_df.loc[lane_df['special_event'] == 1, 'vehicles_arriving'] += np.random.randint(30, 80)
            
            # 4. Feature Engineering: Lags & Moving Averages (Autoregressive features)
            lane_df['prev_15m_traffic'] = lane_df['vehicles_arriving'].shift(1).fillna(0)
            lane_df['moving_avg_1h'] = lane_df['vehicles_arriving'].rolling(window=4, min_periods=1).mean()
            
            # 5. Define the Target Variable (What we want to predict!)
            # The target is the number of vehicles arriving in the *next* 15 minutes
            lane_df['target_next_15m'] = lane_df['vehicles_arriving'].shift(-1)
            
            all_data.append(lane_df)

        # Combine all lanes
        final_df = pd.concat(all_data, ignore_index=True)
        
        # Drop the last row of each lane since it has no target (NaN)
        final_df.dropna(inplace=True)
        
        return final_df

if __name__ == "__main__":
    generator = TrafficDataGenerator()
    dataset = generator.generate_data()
    
    # Save to disk
    os.makedirs(os.path.join(DATA_DIR, "raw"), exist_ok=True)
    save_path = os.path.join(DATA_DIR, "raw", "synthetic_traffic.csv")
    dataset.to_csv(save_path, index=False)
    
    logging.info(f"Dataset generated successfully! Shape: {dataset.shape}")
    logging.info(f"Saved to: {save_path}")
    print("\nSample Data:\n", dataset.head())