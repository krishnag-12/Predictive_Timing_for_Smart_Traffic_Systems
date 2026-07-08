"""
Benchmarks multiple regression models to select the best one for traffic prediction.
"""

import os
import time
import pandas as pd
import logging
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, 
    GradientBoostingRegressor, 
    ExtraTreesRegressor
)
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from src.config import DATA_DIR, RANDOM_STATE

logging.basicConfig(level=logging.INFO, format='%(message)s')

def evaluate_models():
    # 1. Load the preprocessed data
    train_path = os.path.join(DATA_DIR, "processed", "train.csv")
    test_path = os.path.join(DATA_DIR, "processed", "test.csv")
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']
    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']

    # 2. Define the models to test
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(n_estimators=50, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=50, random_state=RANDOM_STATE)
    }

    results = []

    # 3. Train and evaluate each model
    logging.info("Starting model benchmarking...\n")
    logging.info(f"{'Model Name':<20} | {'MAE':<7} | {'RMSE':<7} | {'R2 Score':<8} | {'Train Time (s)':<14}")
    logging.info("-" * 65)

    for name, model in models.items():
        # Track training time
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Predict on unseen test data
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results.append((name, mae, rmse, r2, train_time))
        
        logging.info(f"{name:<20} | {mae:<7.2f} | {rmse:<7.2f} | {r2:<8.4f} | {train_time:<14.2f}")

    return pd.DataFrame(results, columns=['Model', 'MAE', 'RMSE', 'R2', 'Train Time'])

if __name__ == "__main__":
    results_df = evaluate_models()