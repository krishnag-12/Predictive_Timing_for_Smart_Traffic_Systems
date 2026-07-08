"""
The mathematical engine that translates ML predictions into actionable traffic signal timings.
"""

import logging
from src.config import MIN_GREEN_TIME, MAX_GREEN_TIME, SECONDS_PER_CAR

logging.basicConfig(level=logging.INFO, format='%(message)s')

class SmartTrafficController:
    def __init__(self, seconds_per_car: float = SECONDS_PER_CAR):
        self.seconds_per_car = seconds_per_car
        self.min_green = MIN_GREEN_TIME
        self.max_green = MAX_GREEN_TIME

    def compute_green_duration(self, current_queue: int, predicted_arrivals: int) -> float:
        """
        Calculates the optimal green-light duration for a single phase.
        
        Args:
            current_queue (int): Number of cars currently waiting at the red light.
            predicted_arrivals (int): ML model's prediction of incoming cars.
            
        Returns:
            float: Assigned green time in seconds.
        """
        if current_queue < 0 or predicted_arrivals < 0:
            raise ValueError("Queue and predictions cannot be negative.")

        # 1. Total demand is the backlog plus expected new volume
        total_demand = current_queue + predicted_arrivals
        
        # 2. Calculate raw time to clear all vehicles
        raw_time = total_demand * self.seconds_per_car
        
        # 3. Clamp the time within safety boundaries (Starvation / Gridlock prevention)
        final_time = max(self.min_green, min(raw_time, self.max_green))
        
        return final_time

    def allocate_cycle_timings(self, state_dict: dict) -> dict:
        """
        Processes all lanes and returns a dictionary of green times.
        
        Args:
            state_dict (dict): Nested dictionary with 'queue' and 'prediction' for each lane.
                               Example: {'North': {'queue': 5, 'prediction': 20}, ...}
        
        Returns:
            dict: Assigned times. Example: {'North': 50.0, 'South': 35.0, ...}
        """
        timings = {}
        logging.info("--- Dynamic Timing Allocation ---")
        
        for lane, data in state_dict.items():
            queue = data.get('queue', 0)
            prediction = data.get('prediction', 0)
            
            allocated_time = self.compute_green_duration(queue, prediction)
            timings[lane] = allocated_time
            
            # Log the decision-making process
            demand = queue + prediction
            status = ""
            if allocated_time == self.min_green and demand * self.seconds_per_car < self.min_green:
                status = "(Clamped to MIN)"
            elif allocated_time == self.max_green and demand * self.seconds_per_car > self.max_green:
                status = "(Clamped to MAX)"
                
            logging.info(f"{lane:<5} | Queue: {queue:>2} | Pred: {prediction:>2} | Demand: {demand:>3} -> Time: {allocated_time:>4.1f}s {status}")
            
        return timings

if __name__ == "__main__":
    # Test the controller logic manually
    test_state = {
        'North': {'queue': 10, 'prediction': 45}, # High traffic (Should hit MAX)
        'South': {'queue': 5,  'prediction': 15}, # Medium traffic (Dynamic scaling)
        'East':  {'queue': 0,  'prediction': 2},  # Low traffic (Should hit MIN)
        'West':  {'queue': 20, 'prediction': 5}   # High queue, low incoming
    }
    
    controller = SmartTrafficController()
    timings = controller.allocate_cycle_timings(test_state)