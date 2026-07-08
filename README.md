# 🚦 Predictive Timing for Smart Traffic Systems

> An AI-powered software evolution of a legacy SystemVerilog FSM traffic controller — bridging **Control Systems Engineering** with **Machine Learning** to eliminate fixed-time signal inefficiencies.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Overview

Traditional traffic controllers assign **fixed 30-second green lights** regardless of actual traffic demand — causing unnecessary congestion during rush hours and wasted green time during off-peak periods.

This project replaces that static approach with a **closed-loop intelligent system** that:

1. **Generates** 90 days of realistic synthetic traffic data using Gaussian rush-hour distributions and Poisson vehicle arrival noise.
2. **Trains** a Random Forest regression model to predict traffic volumes 15 minutes into the future.
3. **Feeds** those predictions into a **Deterministic Finite State Machine (FSM)** that dynamically adjusts green-light durations within hardware safety bounds (10–60 seconds).
4. **Simulates** the entire intersection second-by-second, proving a **~30% reduction in vehicle wait times** versus legacy controllers.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Synthetic Data Generation** | Gaussian peaks model weekday rush hours (08:00, 12:00, 17:30) and weekend midday patterns. Poisson noise adds realistic vehicle count variation. |
| **Cyclic Feature Engineering** | Hour, minute, and day-of-week are encoded as `sin/cos` pairs — solving the "Midnight Cliff" trap where `23:59 → 00:00` appears as a huge numerical jump. |
| **Random Forest Predictor** | Hyperparameter-tuned via `GridSearchCV` (cv=3). Handles non-linear time-series interactions better than linear models. |
| **Deterministic FSM** | 12-state machine with mandatory `ALL_RED` clearance intervals between phase shifts — enforcing safety-critical hardware constraints. |
| **Smart Controller** | Computes `Demand = Queue + Predicted_Arrivals`, then clamps green time: `max(10s, min(Demand × 2s/car, 60s))` to prevent both starvation and gridlock. |
| **Discrete-Time Simulation** | Second-by-second loop with probabilistic arrivals, queue-based departures, and real-time ML inference at each phase transition. |

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    PREDICTIVE TRAFFIC SYSTEM                     │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────────┐   │
│  │  DATA GEN   │───▶│ PREPROCESSOR │───▶│   ML TRAINING     │   │
│  │ (Gaussian +  │    │ (Cyclic Enc. │    │ (Random Forest +  │   │
│  │  Poisson)    │    │  + Scaling)  │    │  GridSearchCV)    │   │
│  └─────────────┘    └──────────────┘    └────────┬──────────┘   │
│                                                   │              │
│                                          rf_model.joblib         │
│                                                   │              │
│  ┌────────────────────────────────────────────────▼──────────┐   │
│  │                 SIMULATION ENGINE (1 tick = 1 second)      │   │
│  │                                                            │   │
│  │  Environment ──▶ ML Predict ──▶ Smart Controller ──▶ FSM  │   │
│  │  (Queues +       (Next 15m      (Demand × 2s/car    (12   │   │
│  │   Arrivals)       Volume)        clamped to          state │   │
│  │                                  10-60s bounds)      cycle)│   │
│  └────────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌─────────────┐    ┌──────────────┐                            │
│  │ VISUALIZE   │    │  EVALUATE    │                            │
│  │ (Sawtooth   │    │ (A/B Test:   │                            │
│  │  Queue Plot │    │  Static vs   │                            │
│  │  + Scatter) │    │  AI Control) │                            │
│  └─────────────┘    └──────────────┘                            │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📊 Results — A/B Test

A controlled 1-hour simulation with **identical traffic arrivals** (seeded with `numpy.random.seed(42)`) comparing the legacy static controller against the AI-powered system:

| Metric | Static Controller (30s) | AI Controller | Improvement |
|--------|------------------------|---------------|-------------|
| **Total Vehicle Wait Time** | 35,177 car-seconds | 18,163 car-seconds | **48.4% ↓** |
| **Maximum Queue Length** | 18 cars | 11 cars | **38.9% ↓** |
| **Signal Cycles** | 103 (Fixed) | 237 (Dynamic Adaptive) | — |

> **Note:** Exact values depend on the trained model. Run `python -m src.evaluate` to reproduce.

---

## 📁 Project Structure

```
predictive-traffic-system/
├── data/
│   ├── raw/                # Output of data_gen.py
│   └── processed/          # Output of preprocess.py
├── models/                 # Saved scaler, feature columns, and RF model (.joblib)
├── plots/                  # Output of visualize.py
├── src/
│   ├── __init__.py
│   ├── config.py           # Centralized hyperparameters
│   ├── data_gen.py         # Synthetic traffic generation
│   ├── preprocess.py       # Cyclic encoding & scaling
│   ├── compare_models.py   # Benchmarking script
│   ├── train.py            # Model training & artifact saving
│   ├── controller.py       # Mathematical timing logic
│   ├── fsm.py              # Deterministic state machine
│   ├── simulator.py        # Master discrete-time simulation loop
│   ├── visualize.py        # Matplotlib/Seaborn graph generation
│   └── evaluate.py         # A/B test (Static vs AI)
├── requirements.txt
└── README.md
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/krishnag-12/Predictive_Timing_for_Smart_Traffic_Systems.git
cd Predictive_Timing_for_Smart_Traffic_Systems

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
# Step 1: Generate 90 days of synthetic traffic data
python -m src.data_gen

# Step 2: Preprocess — cyclic encoding, scaling, chronological split
python -m src.preprocess

# Step 3: Train the Random Forest model with GridSearchCV
python -m src.train

# Step 4: (Optional) Benchmark against other ML models
python -m src.compare_models

# Step 5: Generate visualization plots
python -m src.visualize

# Step 6: Run the A/B test — Static vs AI controller
python -m src.evaluate
```

---

## 🔬 Technical Deep-Dive

### Why Cyclic Encoding?
Standard numerical encoding treats `hour=23` and `hour=0` as far apart (distance = 23), when they're actually 1 hour apart. Cyclic encoding using `sin(2πx/max)` and `cos(2πx/max)` maps time onto a unit circle, preserving the true circular distance.

### Why Random Forest over Linear Regression?
Traffic patterns are inherently **non-linear** — rush hours create sharp peaks, weather multiplies volumes non-uniformly, and special events cause sudden spikes. Random Forests capture these interactions through ensemble decision boundaries, while Linear Regression assumes a flat hyperplane.

### Why a Deterministic FSM?
Traffic signals are **safety-critical systems**. The FSM guarantees:
- Every phase transition goes through `YELLOW → ALL_RED → GREEN` (no skipping)
- Minimum 10-second green prevents signal thrashing
- Maximum 60-second green prevents lane starvation
- Mandatory 2-second `ALL_RED` clearance interval prevents intersection conflicts

---

## 🔮 Future Scope

| Direction | Description |
|-----------|-------------|
| **Edge AI (TinyML)** | Deploy the trained model on an ESP32 microcontroller using TensorFlow Lite for on-device inference at the intersection. |
| **LoRa Mesh Networking** | Coordinate multiple intersections using LoRa radio for city-wide green-wave routing optimization. |
| **Computer Vision (YOLO)** | Replace synthetic data with real-time vehicle detection using a camera and YOLOv8, feeding live counts to the ML predictor. |
| **Reinforcement Learning** | Replace the Random Forest predictor with a Deep Q-Network (DQN) that learns optimal signal policies through simulation rewards. |

---

## 🛠️ Built With

- **Python 3.10+** — Core language
- **NumPy / Pandas** — Data manipulation and numerical computing
- **Scikit-Learn** — Random Forest, GridSearchCV, StandardScaler
- **Matplotlib / Seaborn** — Professional visualization
- **Joblib** — Model persistence

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <i>Bridging Embedded Control Systems and Machine Learning for smarter infrastructure.</i>
</p>
