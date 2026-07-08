"""
Centralized configuration parameters for the Predictive Traffic System.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")

# Traffic Simulation Parameters
DAYS_TO_SIMULATE = 90  # 3 months of data
INTERVAL_MINUTES = 15
TOTAL_INTERVALS = (24 * 60 // INTERVAL_MINUTES) * DAYS_TO_SIMULATE

# FSM Controller Parameters
MIN_GREEN_TIME = 10   # Minimum seconds a light stays green
MAX_GREEN_TIME = 60   # Maximum seconds to prevent starvation
YELLOW_TIME = 3       # Standard yellow light duration
ALL_RED_TIME = 2      # Mandatory clearance between phase shifts
SECONDS_PER_CAR = 2.0 # Seconds needed per vehicle to depart

# Machine Learning Parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2