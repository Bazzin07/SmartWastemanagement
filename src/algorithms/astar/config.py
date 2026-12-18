from dataclasses import dataclass
from typing import Optional

@dataclass
class AStarConfig:
    heuristic: str = 'haversine' 
    weight: float = 1.0
    max_iterations: int = 100000
    use_cache: bool = True
    verbose: bool = False

    def __post_init__(self):
        valid_heuristics = ['haversine', 'euclidean', 'manhattan']
        if self.heuristic not in valid_heuristics:
            raise ValueError(f"Heuristic must be one of {valid_heuristics}, got '{self.heuristic}' instead.")
        
        if self.weight < 1.0:
            raise ValueError("Weight must be greater than 1.0 for A* search.")
        
        