"""
The master simulation loop integrating the environment, ML model, Smart Controller, and FSM.
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
import logging
from datetime import datetime, timedelta

from src.config import MODELS_DIR, SECONDS_PER_CAR, MIN_GREEN_TIME, MAX_GREEN_TIME
from src.fsm import TrafficFSM
from src.controller import SmartTrafficController

logging.basicConfig(level=logging.INFO, format='%(message)s')

class TrafficSimulator:
    def __init__(self, start_time: str = "2023-10-24 08:00:00"):
        self.current_time = pd.to_datetime(start_time)
        
        # Load ML Artifacts
        self.model = joblib.load(os.path.join(MODELS_DIR, "rf_traffic_model.joblib"))
        self.scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
        self.feature_columns = joblib.load(os.path.join(MODELS_DIR, "feature_columns.joblib"))
        
        # Initialize Hardware/Control Modules
        self.fsm = TrafficFSM()
        self.controller = SmartTrafficController(seconds_per_car=SECONDS_PER_CAR)
        
        # Environment State
        self.lanes = ['North', 'South', 'East', 'West']
        self.queues = {lane: 0 for lane in self.lanes}
        
        # Mock historical data for live feature construction
        self.history = {lane: {'prev_vol': 10, 'moving_avg': 15} for lane in self.lanes}

        # Metrics for visualization
        self.history_metrics = []
        self.green_allocations = [] # Tracks what the ML model decided

    def _prepare_live_features(self, lane: str, current_vol: int) -> pd.DataFrame:
        """Constructs a single row of data exactly as the ML model expects it."""
        # 1. Base Features
        data = {
            'is_weekend': int(self.current_time.dayofweek in [5, 6]),
            'is_rush_hour': int(self.current_time.hour in [7, 8, 16, 17]),
            'weather': 0,
            'special_event': 0,
            'vehicles_arriving': current_vol,
            'prev_15m_traffic': self.history[lane]['prev_vol'],
            'moving_avg_1h': self.history[lane]['moving_avg'],
            # Cyclic Time
            'hour_sin': np.sin(2 * np.pi * self.current_time.hour / 24),
            'hour_cos': np.cos(2 * np.pi * self.current_time.hour / 24),
            'minute_sin': np.sin(2 * np.pi * self.current_time.minute / 60),
            'minute_cos': np.cos(2 * np.pi * self.current_time.minute / 60),
            'day_of_week_sin': np.sin(2 * np.pi * self.current_time.dayofweek / 7),
            'day_of_week_cos': np.cos(2 * np.pi * self.current_time.dayofweek / 7)
        }
        
        # 2. One-Hot Lane Encoding
        for l in self.lanes:
            data[f'lane_{l}'] = 1 if l == lane else 0
            
        df = pd.DataFrame([data])
        
        # 3. Enforce Column Order (Crucial for Scikit-Learn)
        df = df[self.feature_columns]
        
        # 4. Scale Numeric Features
        num_features = ['vehicles_arriving', 'prev_15m_traffic', 'moving_avg_1h']
        df[num_features] = self.scaler.transform(df[num_features])
        
        return df

    def run(self, simulate_seconds: int = 3600):
        """Runs the discrete-time simulation loop."""
        logging.info(f"--- Starting Simulation at {self.current_time} ---")
        
        for tick in range(simulate_seconds):
            # 1. Simulate Random Arrivals (Poisson distribution mapped to seconds)
            for lane in self.lanes:
                # 0.05 prob = ~45 cars per 15 minutes (Rush hour simulation)
                if np.random.random() < 0.05: 
                    self.queues[lane] += 1
            
            # 2. Simulate Departures (If light is Green)
            active_lane = self.fsm.get_active_green_lane()
            if active_lane and self.queues[active_lane] > 0:
                # Clear 1 car every 2 seconds (0.5 cars per tick)
                # We use a probabilistic approach to simulate real-world hesitation
                if tick % 2 == 0:
                    self.queues[active_lane] -= 1

            # 3. Check if FSM needs to transition
            # We predict the next green time BEFORE the FSM actually shifts into it
            next_green_time = 0.0
            
            # Peek at the next state to see if it's a GREEN state
            next_state_name = self.fsm._get_next_state().name
            if self.fsm.time_remaining <= 1.0 and "GREEN" in next_state_name:
                upcoming_lane = next_state_name.split("_")[0].capitalize()
                
                # RUN ML INFERENCE
                features = self._prepare_live_features(upcoming_lane, current_vol=self.queues[upcoming_lane])
                predicted_15m = max(0, int(self.model.predict(features)[0]))
                
                # Scale 15-minute prediction down to expected arrivals during this green phase.
                # A typical full cycle is ~4 phases × (green + yellow + all_red) ≈ 260s.
                # One phase fraction of 900s (15 min) ≈ green_avg / 900.
                min_g = getattr(self.controller, 'min_green', MIN_GREEN_TIME)
                max_g = getattr(self.controller, 'max_green', MAX_GREEN_TIME)
                avg_green = (min_g + max_g) / 2
                predicted_incoming = int(predicted_15m * (avg_green / 900))
                
                # RUN SMART CONTROLLER
                next_green_time = self.controller.compute_green_duration(
                    current_queue=self.queues[upcoming_lane], 
                    predicted_arrivals=predicted_incoming
                )

            # 4. Tick the FSM
            transitioned = self.fsm.tick(delta_time=1.0, next_green_duration=next_green_time)
            
            # 5. Advance Time
            self.current_time += timedelta(seconds=1)
            
            # Console Output every 30 seconds to visualize
            if tick % 30 == 0 or transitioned:
                q_str = f"N:{self.queues['North']:02} S:{self.queues['South']:02} E:{self.queues['East']:02} W:{self.queues['West']:02}"
                state_str = f"[{self.current_time.strftime('%H:%M:%S')}] {self.fsm.current_state.name:<12}"
                logging.info(f"{state_str} | Timer: {max(0, self.fsm.time_remaining):>4.1f}s | Queues: {q_str}")
            
            # Record queue sizes every second
            self.history_metrics.append({
                'time': self.current_time,
                'North_Queue': self.queues['North'],
                'South_Queue': self.queues['South'],
                'East_Queue': self.queues['East'],
                'West_Queue': self.queues['West']
            })
            
            # Record the ML controller's decision when a transition happens
            if transitioned and "GREEN" in next_state_name:
                self.green_allocations.append({
                    'time': self.current_time,
                    'lane': upcoming_lane,
                    'assigned_duration': next_green_time
                })
                
        # Return the collected data as pandas DataFrames when the loop finishes
        return pd.DataFrame(self.history_metrics), pd.DataFrame(self.green_allocations)

if __name__ == "__main__":
    simulator = TrafficSimulator()
    # Simulate 15 minutes (900 seconds) of live traffic
    simulator.run(simulate_seconds=900)