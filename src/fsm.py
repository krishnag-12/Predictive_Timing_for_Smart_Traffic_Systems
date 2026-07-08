"""
Deterministic Finite State Machine managing traffic light transitions.
"""

from enum import Enum
import logging
from src.config import YELLOW_TIME, ALL_RED_TIME

logging.basicConfig(level=logging.INFO, format='%(message)s')

class TrafficState(Enum):
    NORTH_GREEN = 0
    NORTH_YELLOW = 1
    ALL_RED_1 = 2
    
    EAST_GREEN = 3
    EAST_YELLOW = 4
    ALL_RED_2 = 5
    
    SOUTH_GREEN = 6
    SOUTH_YELLOW = 7
    ALL_RED_3 = 8
    
    WEST_GREEN = 9
    WEST_YELLOW = 10
    ALL_RED_4 = 11

class TrafficFSM:
    def __init__(self, yellow_time: float = YELLOW_TIME, all_red_time: float = ALL_RED_TIME):
        # Configuration
        self.yellow_time = yellow_time
        self.all_red_time = all_red_time
        
        # State tracking (Standard Array mapping technique used in embedded C)
        self.state_sequence = list(TrafficState)
        self.current_state_index = 0
        
        self.current_state = self.state_sequence[self.current_state_index]
        self.time_remaining = 0.0 # Will be populated immediately on first run
        
    def _get_next_state(self) -> TrafficState:
        """Calculates the next state in the cyclic sequence."""
        next_index = (self.current_state_index + 1) % len(self.state_sequence)
        return self.state_sequence[next_index]

    def tick(self, delta_time: float, next_green_duration: float = 0.0) -> bool:
        """
        Advances the FSM timer.
        
        Args:
            delta_time (float): Seconds passed since last tick.
            next_green_duration (float): Time to apply if transitioning to a Green state.
            
        Returns:
            bool: True if a state transition occurred, False otherwise.
        """
        self.time_remaining -= delta_time
        
        if self.time_remaining <= 0:
            # Transition to the next state
            self.current_state_index = (self.current_state_index + 1) % len(self.state_sequence)
            self.current_state = self.state_sequence[self.current_state_index]
            
            # Apply the appropriate timer for the new state
            name = self.current_state.name
            if "GREEN" in name:
                self.time_remaining = next_green_duration
            elif "YELLOW" in name:
                self.time_remaining = self.yellow_time
            elif "RED" in name:
                self.time_remaining = self.all_red_time
                
            logging.info(f"[FSM TRANSITION] -> {name} (Timer set to {self.time_remaining:.1f}s)")
            return True # Transition occurred
            
        return False # Still in current state

    def get_active_green_lane(self) -> str:
        """Returns the name of the lane that currently has a green light, or None."""
        if "NORTH_GREEN" in self.current_state.name: return "North"
        if "EAST_GREEN" in self.current_state.name: return "East"
        if "SOUTH_GREEN" in self.current_state.name: return "South"
        if "WEST_GREEN" in self.current_state.name: return "West"
        return None

if __name__ == "__main__":
    # Test the FSM transitions manually
    fsm = TrafficFSM()
    
    # Initialize the first state timer
    fsm.time_remaining = 10.0 
    logging.info(f"Initial State: {fsm.current_state.name} ({fsm.time_remaining}s)")
    
    # Simulate time passing in 1-second chunks
    for time_step in range(15):
        # We pass 25.0 as a mock ML prediction for the next green light
        transitioned = fsm.tick(delta_time=1.0, next_green_duration=25.0)