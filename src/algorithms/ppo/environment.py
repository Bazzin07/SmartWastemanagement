import numpy as np
import csv
import os
import math
from typing import List, Tuple, Dict, Optional

# Import Graph and Pathfinder
from src.algorithms.astar.graph import RoadGraph
from src.algorithms.astar.pathfinder import AStarPathfinder
from src.algorithms.astar.config import AStarConfig

from .state import EnvironmentState, StateBuilder
from .reward import RewardCalculator

class DiscreteSpace:
    """Gym-compatible discrete action space."""
    def __init__(self, n: int):
        self.n = n
    def sample(self) -> int:
        return np.random.randint(0, self.n)

class BoxSpace:
    """Gym-compatible continuous observation space."""
    def __init__(self, shape: Tuple[int, ...]):
        self.shape = shape

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in km."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

class WasteCollectionEnv:
    def __init__(
        self,
        bin_locations_file: Optional[str] = None,
        fill_history_file: Optional[str] = None,
        max_bins_per_episode: int = 100,
        vehicle_capacity: float = 5000.0,
        max_time_minutes: float = 480.0,
        seed: Optional[int] = None,
        distance_matrix: Optional[np.ndarray] = None,
        location_id_map: Optional[Dict[int, int]] = None,  # maps bin_id to matrix index
        is_training: bool = False,
        initial_fill_levels: Optional[Dict[int, float]] = None
    ):
        self.max_bins_per_episode = max_bins_per_episode
        self.vehicle_capacity = vehicle_capacity
        self.max_time_minutes = max_time_minutes
        self.is_training = is_training
        
        # Pre-computed distances
        self.distance_matrix = distance_matrix
        self.location_id_map = location_id_map
        
        if seed is not None:
            np.random.seed(seed)

        # 1. Load Bin Locations
        if bin_locations_file and os.path.exists(bin_locations_file):
            self._load_bin_data(bin_locations_file)
        else:
            raise FileNotFoundError(f"Bin locations file not found: {bin_locations_file}")

        # 2. Load Fill History
        # If initial_fill_levels is provided (e.g. from Inference pipeline), use it directly.
        if initial_fill_levels is not None:
            self.fill_levels = initial_fill_levels.copy()
            print(f"✅ Loaded {len(self.fill_levels)} fill levels from provided dictionary.")
        elif fill_history_file and os.path.exists(fill_history_file):
            self._load_fill_history(fill_history_file)
        else:
            print("⚠️ Warning: Fill history not found, generating random levels.")
            self._generate_random_fill_levels()

        # Configuration
        self.depot_location = (13.0827, 80.2707) # Chennai default
        self.depot_id = -1 # specific internal ID for depot
        
        # If we have a matrix, we need to ensure the depot is in it
        # Usually depot is index 0 or similar.
        
        self.avg_speed_kmph = 25.0
        self.reward_calculator = RewardCalculator()
        self.state_builder = StateBuilder(self.bin_locations, vehicle_capacity)

        # State Init
        self.current_position = self.depot_location
        self.current_node_id = self.depot_id # Track current "logical" location
        
        self.current_load = 0.0
        self.time_elapsed = 0.0
        self.bins_collected = 0
        self.visited_bins = set()
        self.episode_bins = []
        self.current_bin_idx = 0
        self.traffic_level = 0.3
        self.time_of_day = 8.0

        # Spaces
        self.action_dim = 2
        self.state_dim = 26 # Fixed dimension
        self.action_space = DiscreteSpace(self.action_dim)
        self.observation_space = BoxSpace(shape=(self.state_dim,))

    def _load_bin_data(self, filepath: str):
        """Load bins from CSV matching your format."""
        self.bin_locations = {}
        self.bin_types = {}
        self.bin_priorities_base = {}
        
        print(f"📂 Loading bins from: {filepath}")
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    b_id = int(row['bin_id'])
                    self.bin_locations[b_id] = (float(row['latitude']), float(row['longitude']))
                    self.bin_types[b_id] = row.get('bin_type', 'residential')
                    
                    p_str = row.get('priority', 'medium').lower()
                    self.bin_priorities_base[b_id] = 0.8 if p_str == 'high' else 0.3 if p_str == 'low' else 0.5
                except ValueError as e:
                    print(f"❌ Error parsing row: {row} -> {e}")
                    continue
                    
        print(f"✅ Loaded {len(self.bin_locations)} bins.")

    def _load_fill_history(self, filepath: str):
        """Load fill history matching your format."""
        self.fill_levels = {}
        print(f"📂 Loading history from: {filepath}")
        
        # In the training loop, we load ALL history for consistent environment resetting.
        # But `data_loader.py` only grabs the LAST DAY.
        # This mismatch might cause the PPO agent to see fill levels = 0.0 or default 50.0 
        # if the IDs don't align perfectly or if logic differs.
        
        # Let's align with data_loader.py: Use the latest entry for each bin.
        # Also ensure we fallback gracefully.
        
        temp_history = {}
        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    b_id = int(row['bin_id'])
                    fill = float(row['fill_percentage'])
                    # Store only latest; file usually sorted by day but we overwrite to be safe
                    # Actually, we should just overwrite.
                    temp_history[b_id] = fill
                except ValueError:
                    continue
        
        self.fill_levels = temp_history
            
        # Fill missing bins with a high-variance default to force learning
        for b_id in self.bin_locations:
            if b_id not in self.fill_levels:
                # If missing, random between 40-90 to ensure some are pickup-worthy
                self.fill_levels[b_id] = np.random.uniform(40.0, 90.0)
                
        print(f"✅ Loaded recent fill levels for {len(self.fill_levels)} bins.")

    def _generate_random_fill_levels(self):
        self.fill_levels = {b_id: np.random.uniform(0.0, 100.0) for b_id in self.bin_locations}

    def reset(self) -> np.ndarray:
        self.current_position = self.depot_location
        self.current_node_id = self.depot_id
        self.current_load = 0.0
        self.time_elapsed = 0.0
        self.bins_collected = 0
        self.visited_bins = set()
        self.current_bin_idx = 0
        self.traffic_level = np.random.uniform(0.1, 0.6)
        self.time_of_day = np.random.uniform(6.0, 10.0)

        # Select bins for the episode
        # If we are in Inference mode (initial_fill_levels provided), we MUST use those exact bins
        # to ensure we are solving the specific problem instance passed by the Orchestrator.
        if not self.is_training and hasattr(self, 'fill_levels') and self.fill_levels:
            # Use the keys from the loaded fill levels as the episode bins
            # Filter to ensure they exist in bin_locations
            valid_keys = [bid for bid in self.fill_levels.keys() if bid in self.bin_locations]
            
            # If we have more than max_bins, we might still need to sample (or just take first N)
            # But usually in inference we want to process the specific set.
            # Assuming max_bins includes the full set size in inference.
            self.episode_bins = valid_keys[:self.max_bins_per_episode]
            
            if len(self.episode_bins) == 0:
                print("⚠️ Warning provided fill_levels keys do not match loaded bin_locations. Falling back to simple random.")
                all_ids = list(self.bin_locations.keys())
                n_select = min(self.max_bins_per_episode, len(all_ids))
                self.episode_bins = np.random.choice(all_ids, n_select, replace=False).tolist()
                
        else:
            # Training Mode or No Init Fills: Random Sampling from ALL bins
            all_ids = list(self.bin_locations.keys())
            n_select = min(self.max_bins_per_episode, len(all_ids))
            self.episode_bins = np.random.choice(all_ids, n_select, replace=False).tolist()
        
        # IMPORTANT: Fix for "Only selecting 0 bins" / Generalization
        # If we are training, we MUST randomize fill levels every episode.
        # Otherwise, the agent memorizes "Bin 12 is always 90%" or "Bin 44 is always 20%".
        # We want it to learn: "If fill > X and nearby, collect."
        
        if self.is_training:
            # Randomize fill levels for ALL bins in the system to ensure state is diverse
            for b_id in self.bin_locations:
                # 30% chance of being very empty (0-30%)
                # 40% chance of being medium (30-70%)
                # 30% chance of being critical (70-100%)
                if np.random.random() < 0.3:
                    self.fill_levels[b_id] = np.random.uniform(0.0, 30.0)
                elif np.random.random() < 0.7:
                    self.fill_levels[b_id] = np.random.uniform(30.0, 70.0)
                else:
                    self.fill_levels[b_id] = np.random.uniform(70.0, 100.0)
        
        self.reward_calculator.reset()
        return self._build_state()

    def step(self, action: int):
        if self.current_bin_idx >= len(self.episode_bins):
            return self._build_state(), 0.0, True, {'reason': 'finished', 'collected': False}

        bin_id = self.episode_bins[self.current_bin_idx]
        bin_loc = self.bin_locations[bin_id]
        
        # Distance Calculation
        dist = 0.0
        
        # Try to use Matrix first
        used_matrix = False
        if self.distance_matrix is not None and self.location_id_map is not None:
            # Check if we have indices for both current and target
            # Note: We need the location_id_map to include the depot!
            
            # Map current node ID to matrix index
            # If current_node_id is depot (-1), we need to check if depot is in map
            if (self.current_node_id in self.location_id_map) and (bin_id in self.location_id_map):
                idx_from = self.location_id_map[self.current_node_id]
                idx_to = self.location_id_map[bin_id]
                dist = self.distance_matrix[idx_from][idx_to]
                used_matrix = True
        
        # Fallback to Haversine
        if not used_matrix:
            dist = haversine_distance(*self.current_position, *bin_loc)
            # If matrix weights were in meters, convert to km? 
            # Assuming matrix is normalized to km as handled in orchestrator.
        
        time_cost = (dist / self.avg_speed_kmph) * 60 * (1 + self.traffic_level)
        
        info = {'bin_id': bin_id, 'distance': dist, 'collected': False, 'waste_volume': 0.0}
        
        if action == 1: # Collect
            self.current_position = bin_loc
            self.current_node_id = bin_id # Update logical location
            
            self.time_elapsed += time_cost + 5.0
            fill = self.fill_levels.get(bin_id, 50.0)
            waste_volume = (fill/100.0) * 240.0
            self.current_load += waste_volume
            self.bins_collected += 1
            self.visited_bins.add(bin_id)
            info['collected'] = True
            info['waste_volume'] = waste_volume
        else: # Skip
            # If skipped, do we move to the bin location? 
            # Logic: "Skip" usually means "Drive past it" or "Don't visit".
            # But the loop iterates through episode_bins sequentially.
            # If we don't visit, we shouldn't incur the travel cost to get there?
            # Or is this a route where we drive by?
            # Current logic: self.time_elapsed += 0.5. WE DO NOT MOVE.
            # So current_position stays same.
            self.time_elapsed += 0.5
            pass

        self.current_bin_idx += 1
        self.time_of_day += time_cost / 60.0
        
        # Done condition
        done = (self.current_bin_idx >= len(self.episode_bins)) or \
               (self.time_elapsed >= self.max_time_minutes) or \
               (self.current_load >= self.vehicle_capacity)

        # Reward
        reward = self.reward_calculator.calculate_reward(
            action, dist, self.fill_levels.get(bin_id, 50), 
            self.bin_priorities_base.get(bin_id, 0.5),
            self.time_elapsed, self.current_load, self.vehicle_capacity,
            len(self.episode_bins) - self.current_bin_idx, done
        )

        return self._build_state(), reward, done, info

    def _build_state(self):
        # Simplified state builder to ensure it works
        # 26 dimensions as promised in __init__
        state = np.zeros(self.state_dim, dtype=np.float32)
        
        # Vehicle (4)
        state[0] = self.current_position[0] / 90.0
        state[1] = self.current_position[1] / 180.0
        state[2] = self.current_load / self.vehicle_capacity
        state[3] = self.time_elapsed / self.max_time_minutes
        
        # Current Bin (4)
        if self.current_bin_idx < len(self.episode_bins):
            bid = self.episode_bins[self.current_bin_idx]
            bloc = self.bin_locations[bid]
            dist = haversine_distance(*self.current_position, *bloc)
            state[4] = self.fill_levels.get(bid, 0)/100.0
            state[5] = self.bin_priorities_base.get(bid, 0.5)
            state[6] = dist / 20.0 # Normalize
            state[7] = 1.0 if self.bin_types.get(bid) == 'commercial' else 0.0
            
        return state

    def render(self):
        print(f"Status: {self.bins_collected}/{len(self.episode_bins)} bins | Load: {self.current_load:.1f}")