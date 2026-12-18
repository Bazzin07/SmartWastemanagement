"""

Priority & Utility Functions
Functions to manage and calculate priority scores for bins based on various criteria.
Helps to determine which bins should be serviced first in routing algorithms.

"""

import pandas as pd
import numpy as np
from typing import List , Dict , Optional , Tuple

def calculate_urgency_score(bins_df: pd.DataFrame , fill_history_df: pd.DataFrame , weights : Optional[Dict[str,float]] =None) -> pd.DataFrame:

    # Calculate urgency score for each bin 

    if weights is None:

        weights = {
            'current_fill' : 0.4,
            'avg_fill' : 0.2,
            'priority_bonus' : 10,
            'type_bonus' : 5 ,
            'trend_bonus' : 0.3
        }

    fill_wide = fill_history_df.pivot(
        index='bin_id',
        columns='day',
        values='fill_percentage'
    )

    day_cols = [col for col in fill_wide.columns if 'day' in str(col).lower()]
    day_cols_sorted = sorted(day_cols , key=lambda x: int(x.split('_')[1]) if '_' in x else 0)

    fill_stats = pd.DataFrame({
        'bin_id': fill_wide.index,
        'current_fill': fill_wide[day_cols_sorted[-1]].values,  # Latest day
        'avg_fill': fill_wide[day_cols_sorted].mean(axis=1).values,
        'fill_trend': (fill_wide[day_cols_sorted[-1]] - fill_wide[day_cols_sorted[0]]).values,
        'fill_volatility': fill_wide[day_cols_sorted].std(axis=1).values,
        'max_fill': fill_wide[day_cols_sorted].max(axis=1).values
    }).reset_index(drop=True)

    result = bins_df.merge(fill_stats , on='bin_id' , how='left')

    priority_map = {'low' : 1 , 'medium' : 2 , 'high' : 3}
    result['priority_score'] = result['priority'].map(priority_map).fillna(1)

    type_map = {'residential' : 1 , 'commercial' : 2 , 'industrial' : 3}
    result['type_score'] = result['bin_type'].map(type_map).fillna(1)

    result['urgency_score'] = (
        result['current_fill'] * weights['current_fill'] +
        result['avg_fill'] * weights['avg_fill'] +
        result['priority_score'] * weights['priority_bonus'] +
        result['type_score'] * weights['type_bonus'] +
        result['fill_trend'].clip(lower=0) * weights['trend_bonus']
    )

    result['is_critical'] = (result['current_fill'] >= 85).astype(int)

    result = result.sort_values(by='urgency_score' , ascending=False).reset_index(drop=True)

    return result

#BIN FILTERING FUNCTION

def get_critical_bins(bins_with_urgency: pd.DataFrame , threshold : float = 85.0) -> pd.DataFrame:

    critical_bins = bins_with_urgency[bins_with_urgency['current_fill'] >= threshold].copy()
    return critical_bins.sort_values('urgency_score' , ascending=False)

# List of Bins to be collected today

def get_bins_to_collect(bins_with_urgency : pd.DataFrame , min_fill : float = 60.0 , max_bins : Optional[int] = None , include_critical = True) -> pd.DataFrame:
    
    to_collect = bins_with_urgency[bins_with_urgency['current_fill'] >= min_fill].copy()

    to_collect = to_collect.sort_values('urgency_score' , ascending=False)

    if max_bins is not None and len(to_collect) > max_bins:
        if include_critical:
            critical_bins = to_collect[to_collect['is_critical'] == 1]
            non_critical_bins = to_collect[to_collect['is_critical'] == 0]

            remaining_slots = max_bins - len(critical_bins)
            if remaining_slots > 0:
                to_collect = pd.concat([
                    critical_bins ,
                    non_critical_bins.head(remaining_slots)
                ])
            else:
                to_collect = critical_bins.head(max_bins)
        else:
            to_collect = to_collect.head(max_bins)

    return to_collect.reset_index(drop=True)

# Calculate waste volume demand for each bin

def calculate_bin_demand(bins_df : pd.DataFrame , bin_capacity_liters : float = 120.0) -> pd.DataFrame:

    result = bins_df.copy()
    result['demand_liters'] = (result['current_fill'] / 100.0) * bin_capacity_liters
    return result

def calculate_total_demand(bins_df : pd.DataFrame) -> Dict[str , float]:

    return {
        'total_demand_liters': bins_df['demand_liters'].sum(),
        'avg_demand_liters': bins_df['demand_liters'].mean(),
        'max_demand_liters': bins_df['demand_liters'].max(),
        'num_bins': len(bins_df)
    }

# Number of vehicles needed for collection

def estimate_vehicles_needed(total_demand_liters : float , vehicle_capacity_liters : float = 8000.0 , buffer_factor : float = 1.2) -> int:

    effective_capacity = vehicle_capacity_liters / buffer_factor
    vehicles_needed = int(np.ceil(total_demand_liters / effective_capacity))
    return max(1 , vehicles_needed)

def assign_bins_to_vehicles(bins_df : pd.DataFrame , vehicle_capacity_liters : float = 8000.0 , max_bins_per_vehicle : int = 100) -> Dict[int , List[int]]:

    sorted_bins = bins_df.sort_values('urgency_score' , ascending=False)

    vehicles = {}
    current_vehicles = 0
    current_load = 0.0
    current_bins = []

    for _ , row in sorted_bins.iterrows():
        bin_id = row['bin_id']
        demand = row['demand_liters']

        if(current_load + demand <= vehicle_capacity_liters and len(current_bins) < max_bins_per_vehicle):
            current_bins.append(bin_id)
            current_load += demand
        else:
            vehicles[current_vehicles] = current_bins
            current_vehicles += 1
            current_bins = [bin_id]
            current_load = demand

    if current_bins:
        vehicles[current_vehicles] = current_bins

    return vehicles

# Filter bins based on location

def get_bins_by_zone(bins_df: pd.DataFrame , lat_bounds: Tuple[float,float] , lon_bounds: Tuple[float,float]) -> pd.DataFrame:

    return bins_df[
        (bins_df['latitude'] >= lat_bounds[0]) &
        (bins_df['latitude'] <= lat_bounds[1]) &
        (bins_df['longitude'] >= lon_bounds[0]) &
        (bins_df['longitude'] <= lon_bounds[1])
    ].copy()

def create_grid_zones(bins_df: pd.DataFrame , n_lat_divisions: int = 3 , n_lon_divisions: int = 3) -> Dict[str , pd.DataFrame]:

    lat_min , lat_max = bins_df['latitude'].min() , bins_df['latitude'].max()
    lon_min , lon_max = bins_df['longitude'].min() , bins_df['longitude'].max()

    lat_step = (lat_max - lat_min) / n_lat_divisions
    lon_step = (lon_max - lon_min) / n_lon_divisions

    zones = {}

    for i in range(n_lat_divisions):
        for j in range(n_lon_divisions):
            zone_name = f"zone_{i}_{j}"
            lat_bounds = (lat_min + i * lat_step , lat_min + (i + 1) * lat_step)
            lon_bounds = (lon_min + j * lon_step , lon_min + (j + 1) * lon_step)

            zone_bins = get_bins_by_zone(bins_df , lat_bounds , lon_bounds)
            if len(zone_bins) > 0:
                zones[zone_name] = zone_bins
    
    return zones