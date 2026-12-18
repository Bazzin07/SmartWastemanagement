"""
Utility Functions Module
========================
Common functions used across GA, A*, and PPO modules.

Usage
-----
>>> from utils import haversine, create_distance_matrix
>>> from utils import calculate_urgency_score, get_critical_bins
>>> from utils import save_pickle, load_pickle
"""

from .distance import (
    haversine_distance as haversine,
    calculate_route_distance,
    calculate_route_distances_batch,
    get_distance_matrix,
    Earth_radius_km as EARTH_RADIUS_KM
)

from .priority import (
    calculate_urgency_score,
    get_critical_bins,
    get_bins_to_collect,
    calculate_bin_demand,
    calculate_total_demand,
    estimate_vehicles_needed,
    assign_bins_to_vehicles,
    get_bins_by_zone,
    create_grid_zones
)

from .helpers import (
    save_pickle,
    load_pickle,
    save_json,
    load_json,
    save_numpy,
    load_numpy,
    validate_coordinates,
    validate_route,
    format_time,
    format_distance,
    print_route_summary,
    get_timestamp,
    create_experiment_dir,
    sert_seed
)

__all__ = [
    # Distance functions
    'haversine_distance',
    'calculate_route_distance',
    'calculate_route_distances_batch',
    'get_distance_matrix',
    'EARTH_RADIUS_KM',
    
    # Priority functions
    'calculate_urgency_score',
    'get_critical_bins',
    'get_bins_to_collect',
    'calculate_bin_demand',
    'calculate_total_demand',
    'estimate_vehicles_needed',
    'assign_bins_to_vehicles',
    'get_bins_by_zone',
    'create_grid_zones',
    
    # Helper functions
    'save_pickle',
    'load_pickle',
    'save_json',
    'load_json',
    'save_numpy',
    'load_numpy',
    'validate_coordinates',
    'validate_route',
    'format_time',
    'format_distance',
    'print_route_summary',
    'get_timestamp',
    'create_experiment_dir',
    'set_seed'
]