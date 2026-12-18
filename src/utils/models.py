from dataclasses import dataclass
from typing import List

@dataclass
class Bin:
    id: int
    lat: float
    lon: float
    fill_level: float
    priority: float
    bin_type: str

@dataclass
class RouteResult:
    algorithm: str
    sequence: List[int]
    total_distance: float
    total_load: float
    execution_time: float
    vehicle_capacity_used: float