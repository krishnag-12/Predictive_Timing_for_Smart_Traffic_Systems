"""
Runs the simulation and generates professional charts for the project portfolio.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import logging

from src.simulator import TrafficSimulator
from src.config import PLOTS_DIR

logging.basicConfig(level=logging.INFO, format='%(message)s')

def generate_visualizations():
    # 1. Run the simulator to gather data
    logging.info("Running simulator to gather metrics (1 hour of traffic)...")
    sim = TrafficSimulator(start_time="2023-10-24 17:00:00") # Evening rush hour
    
    # Run for 1 hour (3600 seconds)
    df_queues, df_allocations = sim.run(simulate_seconds=3600) 
    
    # Ensure output directory exists
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # 2. Set the visual style for professional plots
    sns.set_theme(style="whitegrid")
    
    # ==========================================
    # PLOT 1: Queue Lengths Over Time (Sawtooth)
    # ==========================================
    logging.info("Generating Queue Length Plot...")
    plt.figure(figsize=(14, 6))
    
    # Plot North and East lanes as a representative cross-section
    sns.lineplot(x='time', y='North_Queue', data=df_queues, label='North Lane Queue', color='#1f77b4', linewidth=1.5)
    sns.lineplot(x='time', y='East_Queue', data=df_queues, label='East Lane Queue', color='#d62728', linewidth=1.5, alpha=0.7)
    
    plt.title('Real-Time Queue Lengths During Evening Rush Hour', fontsize=16, fontweight='bold')
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Number of Waiting Vehicles', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "queue_lengths.png"), dpi=300)
    plt.close()
    
    # ==========================================
    # PLOT 2: Dynamic Green Light Allocations
    # ==========================================
    logging.info("Generating Green Light Allocation Plot...")
    plt.figure(figsize=(12, 6))
    
    # We want to see how much time the AI gave to each lane during the hour
    sns.scatterplot(
        x='time', 
        y='assigned_duration', 
        hue='lane', 
        style='lane',
        data=df_allocations, 
        s=100, 
        palette='Set2'
    )
    
    # Add min/max limit lines to show the FSM safety bounds
    plt.axhline(10, color='red', linestyle='--', alpha=0.5, label='Min Green Time Bound')
    plt.axhline(60, color='red', linestyle='--', alpha=0.5, label='Max Green Time Bound')
    
    plt.title('AI Controller: Dynamic Green Time Allocation', fontsize=16, fontweight='bold')
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Assigned Green Duration (Seconds)', fontsize=12)
    
    # Fix legend positioning
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "green_allocations.png"), dpi=300)
    plt.close()

    logging.info(f"Visualizations saved successfully to {PLOTS_DIR}/")

if __name__ == "__main__":
    generate_visualizations()