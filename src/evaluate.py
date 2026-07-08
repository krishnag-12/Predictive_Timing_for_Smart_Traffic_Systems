"""
Conducts an A/B test comparing the ML Controller against a legacy Static Controller.
"""

import numpy as np
import pandas as pd
import logging
from src.simulator import TrafficSimulator

logging.basicConfig(level=logging.INFO, format='%(message)s')

class StaticController:
    """A legacy controller that blindly assigns 30 seconds to every green light."""
    def compute_green_duration(self, current_queue: int, predicted_arrivals: int) -> float:
        return 30.0

def calculate_metrics(df_queues: pd.DataFrame, df_allocations: pd.DataFrame) -> dict:
    """Calculates KPIs from the simulation output."""
    # Summing the queues across all lanes for every second gives total wait seconds
    df_queues['Total_Queue'] = df_queues['North_Queue'] + df_queues['South_Queue'] + df_queues['East_Queue'] + df_queues['West_Queue']
    
    total_wait_time = df_queues['Total_Queue'].sum()
    max_queue = df_queues['Total_Queue'].max()
    
    return {
        'total_wait_seconds': total_wait_time,
        'max_queue_at_once': max_queue,
        'green_cycles': len(df_allocations)
    }

def run_ab_test():
    simulate_time = 3600 # 1 hour
    
    # ---------------------------------------------------------
    # RUN 1: LEGACY STATIC CONTROLLER
    # ---------------------------------------------------------
    logging.info("--- RUNNING LEGACY STATIC CONTROLLER ---")
    np.random.seed(42) # Lock the traffic patterns
    
    sim_static = TrafficSimulator(start_time="2023-10-24 17:00:00")
    # Inject the dummy static controller
    sim_static.controller = StaticController()
    
    static_queues, static_alloc = sim_static.run(simulate_seconds=simulate_time)
    static_metrics = calculate_metrics(static_queues, static_alloc)

    # ---------------------------------------------------------
    # RUN 2: AI DYNAMIC CONTROLLER
    # ---------------------------------------------------------
    logging.info("\n--- RUNNING ML DYNAMIC CONTROLLER ---")
    np.random.seed(42) # Reset the seed to generate the EXACT same traffic
    
    sim_ai = TrafficSimulator(start_time="2023-10-24 17:00:00")
    # Uses the default SmartTrafficController
    
    ai_queues, ai_alloc = sim_ai.run(simulate_seconds=simulate_time)
    ai_metrics = calculate_metrics(ai_queues, ai_alloc)

    # ---------------------------------------------------------
    # COMPARE AND OUTPUT
    # ---------------------------------------------------------
    wait_improvement = ((static_metrics['total_wait_seconds'] - ai_metrics['total_wait_seconds']) / static_metrics['total_wait_seconds']) * 100
    queue_improvement = ((static_metrics['max_queue_at_once'] - ai_metrics['max_queue_at_once']) / static_metrics['max_queue_at_once']) * 100
    
    print("\n==================================================")
    print("              A/B TEST RESULTS (1 HOUR)           ")
    print("==================================================")
    print(f"{'Metric':<25} | {'Static (30s)':<12} | {'AI Controller':<15} | {'Improvement'}")
    print("-" * 75)
    print(f"{'Total Wait Time (s)':<25} | {static_metrics['total_wait_seconds']:<12} | {ai_metrics['total_wait_seconds']:<15} | {wait_improvement:.1f}%")
    print(f"{'Max Queue Length (Cars)':<25} | {static_metrics['max_queue_at_once']:<12} | {ai_metrics['max_queue_at_once']:<15} | {queue_improvement:.1f}%")
    print(f"{'Signal Cycles Executed':<25} | {static_metrics['green_cycles']:<12} | {ai_metrics['green_cycles']:<15} | Dynamic Adaptive")
    print("==================================================\n")

if __name__ == "__main__":
    # Suppress noisy FSM transition logs from the simulator
    logging.getLogger().setLevel(logging.WARNING)

    # Run the A/B test (uses print() for the results table)
    run_ab_test()