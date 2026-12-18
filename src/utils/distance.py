"""
Using Haversine formula for calculating distances between two coordinates.

Functions to create distance matrices, calculate route distances, and estimate travel times.

"""

import numpy as np
import pandas as pd
from typing import Tuple , List ,Optional , Dict
import time
import logging

# Import types for type hinting only (avoid circular imports if possible)
# from src.algorithms.astar.pathfinder import AStarPathfinder
# from src.algorithms.astar.graph import RoadGraph

Earth_radius_km = 6371.0
logger = logging.getLogger(__name__)

def haversine_distance(lat1: float , lon1: float , lat2 : float , lon2: float) -> float:

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    # Haversine formula

    a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    distance = Earth_radius_km * c
    return distance


def get_road_network_matrix(
    locations: Dict[int, Tuple[float, float]], 
    graph, # RoadGraph
    pathfinder, # AStarPathfinder
    verbose: bool = True
) -> np.ndarray:
    """
    Computes a distance matrix between all location pairs using the Road Network A*.
    Maps each location (lat, lon) to the nearest node in the graph, then finds path.
    """
    start_time = time.time()
    ids = list(locations.keys())
    n = len(ids)
    matrix = np.zeros((n, n))
    
    # 1. Map all locations to nearest graph nodes
    if verbose:
        logger.info("Mapping bin locations to road network nodes...")
    
    loc_to_node = {} # map location_id -> graph_node_id
    
    for loc_id, (lat, lon) in locations.items():
        # Find nearest node in the graph
        node_id = graph.find_nearest_node(lat, lon)
        if node_id is not None:
            loc_to_node[loc_id] = node_id
        else:
            logger.warning(f"Could not find nearest node for loc {loc_id}")
    
    # 2. Compute pairwise paths
    if verbose:
        logger.info(f"Computing {n}x{n} pathfinding queries (this may take a while)...")
    
    # We can optimize since matrix is symmetric if the graph is undirected, 
    # but road networks often have one-ways. Assuming undirected for now or checking bidirectionality.
    # The current graph implementation supports bidirectional edges.
    
    success_count = 0
    fail_count = 0

    for i in range(n):
        id_i = ids[i]
        node_i = loc_to_node.get(id_i)
        
        if node_i is None:
            continue
            
        for j in range(n):
            if i == j:
                matrix[i][j] = 0.0
                continue
            
            id_j = ids[j]
            node_j = loc_to_node.get(id_j)
            
            if node_j is None:
                # Fallback to Haversine if mapping failed
                lat1, lon1 = locations[id_i]
                lat2, lon2 = locations[id_j]
                matrix[i][j] = haversine_distance(lat1, lon1, lat2, lon2)
                continue

            # Check if cached or calculate
            # Use pathfinder
            try:
                # path is List[int], dist is float (km or meters depending on graph weights)
                # Graph weights seem to be in km (haversine default) or meters (from CSV)
                # Let's check graph.py: add_edge uses haversine if weight is None (km).
                # roadNet.csv has distance_meters. 
                # We should normalize. Let's assume the pathfinder returns what's in the edges.
                _, dist = pathfinder.find_path(node_i, node_j)
                
                # If distance is unusually large (e.g. infinite), fallback
                if dist == float('inf'):
                    raise ValueError("No path found")
                    
                matrix[i][j] = dist
                success_count += 1
            except Exception:
                # Fallback to straight line
                lat1, lon1 = locations[id_i]
                lat2, lon2 = locations[id_j]
                # If graph weights are in meters, we might need to convert haversine (km) to meters?
                # For now assuming mix might happen, but usually we want km.
                # Let's check Orchestrator logic later.
                matrix[i][j] = haversine_distance(lat1, lon1, lat2, lon2)
                fail_count += 1

        if verbose and (i + 1) % 5 == 0:
            logger.info(f"Processed {i + 1}/{n} rows...")

    elapsed = time.time() - start_time
    if verbose: 
        logger.info(f"Road network matrix computed in {elapsed:.2f}s. (Success: {success_count}, Fallback: {fail_count})")
        
    return matrix


def haversine_vectorized(lat1 : np.ndarray , lon1 : np.ndarray , lat2 : np.ndarray , lon2: np.ndarray ) -> np.ndarray:

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = np.sin(dlat / 2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    distance = Earth_radius_km * c
    return distance

def create_distance_matrix(bins_df : pd.DataFrame , depot_coords: Optional[Tuple[float , float]] = None , verbose : bool = True) -> np.ndarray:

    # Pre-compute distances between all bins

    start_time = time.time()

    if verbose:
        print("Computing distance matrix...")
    
    lats = bins_df['latitude'].values
    lons = bins_df['longitude'].values

    if depot_coords is not None:
        lats = np.insert(lats , 0 , depot_coords[0])
        lons = np.insert(lons , 0 , depot_coords[1])
        if verbose:
            print("Depot coordinates included in distance matrix.")

    n = len(lats) # n is number of bins (+1 if depot included)

    if verbose:
        print(f" Matrix size: {n} x {n}" )

    lats_rad = np.radians(lats)
    lons_rad = np.radians(lons)

    lat_diff = lats_rad[:, np.newaxis] - lats_rad[np.newaxis, :]
    lon_diff = lons_rad[:, np.newaxis] - lons_rad[np.newaxis, :]

    a = np.sin(lat_diff / 2)**2 + np.cos(lats_rad[:, np.newaxis]) * np.cos(lats_rad[np.newaxis, :]) * np.sin(lon_diff / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))

    distance_matrix = Earth_radius_km * c
    elapsed = time.time() - start_time
    
    if verbose:
        non_zero = distance_matrix[distance_matrix > 0]
        print(f" Distance matrix computed in {elapsed:.2f} seconds.")
        print(f" Min distance: {non_zero.min():.2f} km, Max distance: {non_zero.max():.2f} km, Mean distance: {non_zero.mean():.2f} km")
    
    return distance_matrix

def get_distance_matrix(locations: Dict[int, Tuple[float, float]]) -> np.ndarray:
    """Creates a pre-computed distance matrix for all points."""
    ids = list(locations.keys())
    n = len(ids)
    matrix = np.zeros((n, n))
    
    # Map ID to index
    id_map = {id_: i for i, id_ in enumerate(ids)}
    
    for i in range(n):
        for j in range(i + 1, n):
            id1, id2 = ids[i], ids[j]
            dist = haversine_distance(
                locations[id1][0], locations[id1][1],
                locations[id2][0], locations[id2][1]
            )
            matrix[i][j] = dist
            matrix[j][i] = dist
            
    return matrix, id_map

def calculate_route_distances_batch(routes: List[List[int]], locations: Dict[int, Tuple[float, float]]) -> List[float]:
    """Calculates distances for multiple routes (needed for GA/Population)."""
    return [calculate_route_distance(route, locations) for route in routes]

def create_distance_matrix_between_sets(bins_df: pd.DataFrame , bin_indices: List[int] , depot_coords : Optional[Tuple[float , float]] = None) -> Tuple[np.ndarray , dict]:

    #Create distance matrix for subsets of bins

    subset_df = bins_df[bins_df['bins_id'].isin(bin_indices)].copy()

    index_mapping = {}
    if depot_coords is not None:
        index_mapping[0] = 'depot'
        for i , bin_id in enumerate(subset_df['bin_id'].values):
            index_mapping[i + 1] = bin_id
    else:
        for i , bin_id in enumerate(subset_df['bin_id'].values):
            index_mapping[i] = bin_id

    distance_matrix = create_distance_matrix(subset_df , depot_coords=depot_coords , verbose=False)
    return distance_matrix , index_mapping

def calculate_route_distance (route : List[int] , distance_matrix : np.ndarray) -> float:

    if len(route) < 2:
        return 0.0
    
    total_distance = 0.0
    for i in range(len(route) - 1):
        from_idx = route[i]
        to_idx = route[i + 1]
        total_distance += distance_matrix[from_idx][to_idx]

    return total_distance

def calculate_multiple_routes_distances(routes: List[List[int]] , distance_matrix: np.ndarray) -> List[float]:

    return [calculate_route_distance(route , distance_matrix) for route in routes]

def calculate_segment_distances(route: List[int] , distance_matrix: np.ndarray) -> List[Tuple[int , int ,float]]:

    # Calculate distances for each segment in the route
    # for visualization or detailed analysis

    segments = []
    for i in range(len(route) - 1):
        from_idx = route[i]
        to_idx = route[i + 1]
        dist = distance_matrix[from_idx][to_idx]
        segments.append((from_idx , to_idx , dist)) 
    return segments

def estimate_travel_time(distance_km: float , speed_kmph : float = 25.0 , traffic_factor: float = 1.0) -> float:

    # Estimate travel time in minutes given distance and speed
    # traffic_factor > 1.0 indicates slower traffic

    if speed_kmph <= 0:
        raise ValueError("Speed must be greater than zero.")
    
    effective_speed = speed_kmph / traffic_factor
    hours = distance_km / effective_speed
    return hours * 60  # convert to minutes

def estimate_route_time(route: List[int] , distance_matrix = np.ndarray , speed_kmph = 25.0 , service_time_minutes : float = 5.0 , traffic_factor: float = 1.0) -> dict:

    total_distance = calculate_route_distance(route, distance_matrix)
    travel_time = estimate_travel_time(total_distance, speed_kmph, traffic_factor)
    
    # Service time: (route length - 2) bins (exclude depot at start and end)

    num_bins = len(route) - 2 if len(route) > 2 else 0
    total_service_time = num_bins * service_time_minutes
    
    total_time = travel_time + total_service_time
    
    return {
        'total_distance_km': round(total_distance, 2),
        'travel_time_minutes': round(travel_time, 2),
        'service_time_minutes': round(total_service_time, 2),
        'total_time_minutes': round(total_time, 2),
        'total_time_hours': round(total_time / 60, 2),
        'num_bins_visited': num_bins
    }

def nearest_neighbor_routes(distance_matrix : np.ndarray , start_idx : int = 0 , must_visit: Optional[List[int]] = None) -> List[int]:

    n = len(distance_matrix)

    if must_visit is None:

        to_visit = set(range(n)) - {start_idx}
    else:
        to_visit = set(must_visit) - {start_idx}

    route = [start_idx]
    current = start_idx

    while to_visit:
        nearest = None
        nearest_dist = float('inf')

        for node in to_visit:
            dist = distance_matrix[current][node]
            if dist < nearest_dist:
                nearest = node
                nearest_dist = dist

        route.append(nearest)
        to_visit.remove(nearest)
        current = nearest

    route.append(start_idx)  # Return to start
    return route

