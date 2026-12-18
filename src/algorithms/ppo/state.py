"""

State representation for the PPO algorithm.

"""

import numpy as np
from dataclasses import dataclass
from typing import List , Tuple ,Dict , Optional
from src.algorithms.astar.heuristics import haversine_distance

@dataclass
class BinState:
    bin_id: int
    lat: float
    lon: float
    fill_level: float
    priority: float
    distance_from_current: float
    is_visited: bool = False

@dataclass
class VehicleState:
    current_lat: float
    current_lon: float
    current_load: float
    capacity: float
    time_elapsed: float
    bins_collected: int

@dataclass
class EnvironmentState:

    vehicle : VehicleState
    current_bin: Optional[BinState]
    candidate_bins: List[BinState]

    total_bins: int
    bins_remaining: int
    traffic_level: float
    time_of_day: float

    def to_vector(self) -> np.ndarray:

        features = []
        features.extend([
             self.vehicle.current_lat / 90.0,
             self.vehicle.current_lon / 180.0,
             self.vehicle.current_load / max(self.vehicle.capacity , 1),
             self.vehicle.time_elapsed / 480.0,
             self.vehicle.bins_collected / max(self.total_bins , 1),
             self.vehicle.capacity / 10000.0,
         ])

        if self.current_bin:
             features.extend([
                 self.current_bin.fill_level / 100.0,
                 self.current_bin.priority,
                 self.current_bin.distance_from_current / 10.0,
                 self.current_bin.lat / 90.0,
                 self.current_bin.lon / 180.0,
             ])
        else:
            features.extend([0.0] * 5)

        for i in range(3):
             if i < len(self.candidate_bins):
                 bin_state = self.candidate_bins[i]
                 features.extend([
                     bin_state.fill_level / 100.0,
                     bin_state.priority,
                     bin_state.distance_from_current / 10.0,
                     bin_state.lat / 90.0,
                     bin_state.lon / 180.0,
                 ])
             else:
                    features.extend([0.0] * 5)
        
        features.extend([
             self.bins_remaining / max(self.total_bins , 1),
             self.traffic_level,
             self.time_of_day / 24.0,
             1.0 if self.bins_remaining == 0 else 0.0,
        ])

        return np.array(features , dtype=np.float32)
    
    @staticmethod
    def get_state_dim() -> int:
         return 6 + 5 + 15 + 4
    
class StateBuilder:
     
    def __init__(self , bin_locations: Dict[int , Tuple[float , float]] , vehicle_capacity: float = 5000.0):
         
         self.bin_locations = bin_locations
         self.vehicle_capacity = vehicle_capacity

    def build_state(self , current_position: Tuple[float , float],
                    current_load: float,
                    time_elapsed: float,
                    bins_collected: int,
                    fill_levels: Dict[int , float],
                    priorities: Dict[int , float],
                    visited_bins: set,
                    traffic_level: float = 0.3,
                    time_of_day: float = 9.0) -> EnvironmentState:
        
        candidate_bins = []
        for bin_id , (lat , lon) in self.bin_locations.items():
            if bin_id in visited_bins:
                continue

            dist = haversine_distance(current_position[0] , current_position[1] , lat , lon)

            bin_state = BinState(
                bin_id=bin_id,
                lat=lat,
                lon=lon,
                fill_level=fill_levels.get(bin_id , 50.0),
                priority=priorities.get(bin_id , 0.5),
                distance_from_current=dist,
                is_visited=False
            )
            candidate_bins.append(bin_state)

        candidate_bins.sort(key=lambda b : (b.priority * b.fill_level) / max(b.distance_from_current , 0.1),
                            reverse=True)
        
        current_bin = candidate_bins[0] if candidate_bins else None

        vehicle = VehicleState(
            current_lat=current_position[0],
            current_lon=current_position[1],
            current_load=current_load,
            capacity=self.vehicle_capacity,
            time_elapsed=time_elapsed,
            bins_collected=bins_collected
        )

        return EnvironmentState(
            vehicle=vehicle,
            current_bin=current_bin,
            candidate_bins=candidate_bins[:5],
            total_bins=len(self.bin_locations),
            bins_remaining=len(candidate_bins),
            traffic_level=traffic_level,
            time_of_day=time_of_day 
        )
    