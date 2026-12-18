"""

Helper Function which will be used across the project

"""

import os 
import pandas as pd
import numpy as np
import random
from typing import Any , Union ,List , Dict , Optional , Tuple
import json
import pickle
from pathlib import Path
from datetime import datetime

def save_pickle(obj : Any , filepath : Union[str,Path]) -> None:

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True , exist_ok=True)

    with open(filepath , 'wb') as f:
        pickle.dump(obj , f)

    print(f"Object saved to {filepath}")

def load_pickle(filepath : Union[str,Path]) -> Any:

    with open(filepath , 'rb') as f:
        return pickle.load(f)

def save_json(data: Dict , filepath : Union[str , Path] , indent: int = 2) -> None:

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True , exist_ok=True)

    with open(filepath , 'w') as f:
        json.dump(data , f , indent=indent)

    print(f"JSON data saved to {filepath}")

def load_json(filepath : Union[str , Path]) -> Dict:
    
    with open(filepath , 'r') as f:
        return json.load(f)
    
def save_numpy(array : np.ndarray , filepath: Union[str , Path]) -> None:

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True , exist_ok=True)

    np.save(filepath , array)
    print(f"Numpy array saved to {filepath}")

def load_numpy(filepath : Union[str , Path]) -> np.ndarray:

    return np.load(filepath)

# DATA VALIDATION

def validate_coordinates(lat: float , lon: float , lat_bounds : tuple = (12.8 , 13.3) , lon_bounds : tuple = (80.0 , 80.4)) -> bool:

    return lat_bounds[0] <= lat <= lat_bounds[1] and lon_bounds[0] <= lon <= lon_bounds[1]

def validate_route(route: List[int] , num_nodes: int , must_start_end_at_depot : bool = True) -> tuple: 

    if len(route) < 2 :
        return False , "Route must contain at least two nodes."
    
    if must_start_end_at_depot:
        if route[0] != 0 or route[-1] != 0:
            return False , "Route must start and end at the depot (node 0)."
        
    for idx in route : 
        if idx < 0 or idx >= num_nodes:
            return False , f"Node index {idx} is out of bounds."
        
    non_depot = [n for n in route if n != 0]
    if len(non_depot) != len(set(non_depot)):
        return False , "Route contains duplicate nodes."
    return True , "Route is valid."

# FORMATTING & DISPLAY 

def format_time(minutes : float) -> str :

    if minutes < 60:
        return f"{minutes:.0f}m"
    
    hours = int(minutes // 60)
    mins = int(minutes % 60)
    
    if mins == 0:
        return f"{hours}h"
    return f"{hours}h {mins}m"

def format_distance(km: float) -> str:

    if km < 1:
        return f"{km * 1000:.0f} m"
    return f"{km:.1f} km"

def print_route_summary(route: List[int] , distance_km : float , time_minutes : float , num_bins : int) -> None:

    print(f" {'ROUTE SUMMARY':^38} ")
    print(f" Bins visited: {num_bins:<24} ")
    print(f" Total distance: {format_distance(distance_km):<22} ")
    print(f" Total time: {format_time(time_minutes):<26} ")
    print(f" Route length: {len(route):<24} ")


# LOGGING

def get_timestamp() -> str:

    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_experiment_dir(base_dir : Union[str , Path] , experiment_name : str) -> Path:

    timestamp = get_timestamp()
    exp_dir = Path(base_dir) / f"{experiment_name}_{timestamp}"
    exp_dir.mkdir(parents=True , exist_ok=True)

    print(f"Experiment directory created at {exp_dir}")
    return exp_dir

# RANDOM SEED

def sert_seed(seed: int = 42) -> None:

    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    print(f"Random seed set to: {seed}")



