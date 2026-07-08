"""
Trains the final Random Forest model, extracts feature importances, and saves artifacts.
"""

import os
import pandas as pd
import numpy as np
import joblib
import logging
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.config import DATA_DIR, MODELS_DIR, RANDOM_STATE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_production_model():
    # 1. Load Preprocessed Data
    train_path = os.path.join(DATA_DIR, "processed", "train.csv")
    test_path = os.path.join(DATA_DIR, "processed", "test.csv")
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    X_train = train_df.drop(columns=['target'])
    y_train = train_df['target']
    X_test = test_df.drop(columns=['target'])
    y_test = test_df['target']

    logging.info(f"Training on {X_train.shape[0]} samples...")

    # 2. Define the Model and Hyperparameter Grid
    # We keep the grid small for fast execution, but in practice, this can be much larger.
    rf = RandomForestRegressor(random_state=RANDOM_STATE)
    param_grid = {
        'n_estimators': [50, 100],          # Number of trees
        'max_depth': [10, 15, None],        # Maximum depth of each tree
        'min_samples_split': [2, 5]         # Minimum samples required to split a node
    }

    # 3. Grid Search with Cross-Validation (cv=3)
    logging.info("Starting Grid Search for Hyperparameter Tuning...")
    grid_search = GridSearchCV(
        estimator=rf, 
        param_grid=param_grid, 
        cv=3, 
        scoring='neg_mean_absolute_error',
        n_jobs=-1 # Uses all available CPU cores
    )
    
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    logging.info(f"Best Hyperparameters: {grid_search.best_params_}")

    # 4. Evaluate on Unseen Test Data
    y_pred = best_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    logging.info(f"--- Final Test Performance ---")
    logging.info(f"MAE:  {mae:.2f} cars")
    logging.info(f"RMSE: {rmse:.2f} cars")
    logging.info(f"R2:   {r2:.4f}")

    # 5. Extract and Plot Feature Importances
    importances = best_model.feature_importances_
    feature_names = X_train.columns
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    # Save the plot
    plt.figure(figsize=(10, 6))
    plt.title("Random Forest Feature Importances")
    plt.bar(range(X_train.shape[1]), sorted_importances, align="center")
    plt.xticks(range(X_train.shape[1]), sorted_features, rotation=45, ha='right')
    plt.tight_layout()
    
    plot_path = os.path.join(MODELS_DIR, "feature_importance.png")
    plt.savefig(plot_path)
    logging.info(f"Feature importance chart saved to {plot_path}")

    # 6. Save the Production Model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "rf_traffic_model.joblib")
    joblib.dump(best_model, model_path)
    logging.info(f"Model saved successfully to {model_path}")

if __name__ == "__main__":
    train_production_model()