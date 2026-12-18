import math
from typing import Tuple


def euclidean_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.sqrt((lat2 - lat1) ** 2 + (lon2 - lon1) ** 2)


def manhattan_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return abs(lat2 - lat1) + abs(lon2 - lon1)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371  # Earth's radius in kilometers

    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)

    a = (math.sin(delta_lat / 2) ** 2 +
         math.cos(lat1_rad) * math.cos(lat2_rad) *
         math.sin(delta_lon / 2) ** 2)

    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c


def get_heuristic(name: str):

    heuristics = {
        'euclidean': euclidean_distance,
        'manhattan': manhattan_distance,
        'haversine': haversine_distance
    }

    if name not in heuristics:
        raise ValueError(f"Unknown heuristic: {name}. Choose from {list(heuristics.keys())}")

    return heuristics[name]