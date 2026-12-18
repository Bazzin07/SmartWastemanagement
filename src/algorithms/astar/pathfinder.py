"""
A* Pathfinder Module

Core A* algorithm implementation for finding shortest paths.

"""

import heapq
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field

from .config import AStarConfig
from .graph import RoadGraph
from .heuristics import get_heuristic


@dataclass(order=True)
class SearchNode:
   
    f_score: float
    node_id: int = field(compare=False)
    g_score: float = field(compare=False)


class AStarPathfinder:
    
    def __init__(self, graph: RoadGraph, config: Optional[AStarConfig] = None):
       
        self.graph = graph
        self.config = config or AStarConfig()
        self.heuristic = get_heuristic(self.config.heuristic)
        
        # Path cache for repeated queries
        self._cache: Dict[Tuple[int, int], Tuple[List[int], float]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Statistics
        self._total_iterations = 0
        self._total_paths_found = 0
    
    def find_path(self, start_id: int, goal_id: int) -> Tuple[List[int], float]:
        
        # Check cache first
        if self.config.use_cache:
            cache_key = (start_id, goal_id)
            if cache_key in self._cache:
                self._cache_hits += 1
                return self._cache[cache_key]
            self._cache_misses += 1
        
        # Validate nodes exist
        if not self.graph.has_node(start_id):
            if self.config.verbose:
                print(f"⚠️ Start node {start_id} not found")
            return [], float('inf')
        
        if not self.graph.has_node(goal_id):
            if self.config.verbose:
                print(f"⚠️ Goal node {goal_id} not found")
            return [], float('inf')
        
        # Same node - trivial case
        if start_id == goal_id:
            return [start_id], 0.0
        
        # Get goal coordinates for heuristic
        goal_coords = self.graph.get_node_coords(goal_id)
        if goal_coords is None:
            return [], float('inf')
        goal_lat, goal_lon = goal_coords
        
        # Initialize A* data structures
        open_set: List[SearchNode] = []  # Priority queue (min-heap)
        g_scores: Dict[int, float] = {start_id: 0.0}  # Best known cost to each node
        came_from: Dict[int, int] = {}  # Path reconstruction
        closed_set: Set[int] = set()  # Already processed nodes
        
        # Add start node to open set
        start_coords = self.graph.get_node_coords(start_id)
        h_start = self.heuristic(start_coords[0], start_coords[1], goal_lat, goal_lon)
        heapq.heappush(open_set, SearchNode(h_start, start_id, 0.0))
        
        iterations = 0
        
        # Main A* loop
        while open_set and iterations < self.config.max_iterations:
            iterations += 1
            
            # Get node with lowest f_score
            current = heapq.heappop(open_set)
            current_id = current.node_id
            
            # Skip if already processed (due to duplicate entries)
            if current_id in closed_set:
                continue
            
            closed_set.add(current_id)
            
            # Check if we reached the goal
            if current_id == goal_id:
                path = self._reconstruct_path(came_from, current_id)
                distance = g_scores[current_id]
                
                # Update statistics
                self._total_iterations += iterations
                self._total_paths_found += 1
                
                # Cache result
                if self.config.use_cache:
                    self._cache[cache_key] = (path, distance)
                
                if self.config.verbose:
                    print(f"✅ Path found: {len(path)} nodes, {distance:.2f} km, {iterations} iterations")
                
                return path, distance
            
            # Explore neighbors
            for neighbor_id, edge_weight in self.graph.get_neighbors(current_id):
                # Skip already processed nodes
                if neighbor_id in closed_set:
                    continue
                
                # Calculate tentative g_score
                tentative_g = g_scores[current_id] + edge_weight
                
                # Check if this is a better path
                if neighbor_id not in g_scores or tentative_g < g_scores[neighbor_id]:
                    # Update path
                    came_from[neighbor_id] = current_id
                    g_scores[neighbor_id] = tentative_g
                    
                    # Calculate f_score = g + weighted_h
                    neighbor_coords = self.graph.get_node_coords(neighbor_id)
                    if neighbor_coords:
                        h = self.heuristic(neighbor_coords[0], neighbor_coords[1], goal_lat, goal_lon)
                        f = tentative_g + self.config.weight * h
                        heapq.heappush(open_set, SearchNode(f, neighbor_id, tentative_g))
        
        # No path found
        if self.config.verbose:
            print(f"⚠️ No path found from {start_id} to {goal_id} after {iterations} iterations")
        
        return [], float('inf')
    
    def _reconstruct_path(self, came_from: Dict[int, int], current: int) -> List[int]:
        """Reconstruct path by following came_from pointers."""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path
    
    def find_path_by_coords(self, 
                            start_lat: float, start_lon: float,
                            goal_lat: float, goal_lon: float) -> Tuple[List[int], float]:
       
        start_id = self.graph.find_nearest_node(start_lat, start_lon)
        goal_id = self.graph.find_nearest_node(goal_lat, goal_lon)
        
        if start_id is None or goal_id is None:
            return [], float('inf')
        
        return self.find_path(start_id, goal_id)
    
    def find_multi_waypoint_path(self, waypoints: List[int]) -> Tuple[List[int], float]:
       
        if len(waypoints) < 2:
            return list(waypoints), 0.0
        
        full_path = []
        total_distance = 0.0
        
        for i in range(len(waypoints) - 1):
            start = waypoints[i]
            goal = waypoints[i + 1]
            
            segment_path, segment_dist = self.find_path(start, goal)
            
            if not segment_path:
                if self.config.verbose:
                    print(f"⚠️ No path from {start} to {goal}")
                # Try direct distance as fallback
                start_coords = self.graph.get_node_coords(start)
                goal_coords = self.graph.get_node_coords(goal)
                if start_coords and goal_coords:
                    from .heuristics import haversine_distance
                    direct_dist = haversine_distance(*start_coords, *goal_coords)
                    full_path.extend([start, goal] if not full_path else [goal])
                    total_distance += direct_dist
                    continue
                return [], float('inf')
            
            # Append segment (avoid duplicating connection points)
            if full_path:
                full_path.extend(segment_path[1:])  # Skip first node
            else:
                full_path = segment_path
            
            total_distance += segment_dist
        
        return full_path, total_distance
    
    def get_path_details(self, path: List[int]) -> List[Dict]:
       
        details = []
        
        for i, node_id in enumerate(path):
            node = self.graph.get_node(node_id)
            coords = self.graph.get_node_coords(node_id)
            
            detail = {
                'step': i,
                'node_id': node_id,
                'lat': coords[0] if coords else None,
                'lon': coords[1] if coords else None,
                'type': node.node_type if node else 'unknown'
            }
            
            # Add distance from previous node
            if i > 0:
                prev_id = path[i - 1]
                detail['distance_from_prev'] = self.graph.get_edge_weight(prev_id, node_id)
            else:
                detail['distance_from_prev'] = 0.0
            
            details.append(detail)
        
        return details
    
    def get_cache_stats(self) -> Dict:
        """Get cache performance statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        return {
            'cache_size': len(self._cache),
            'hits': self._cache_hits,
            'misses': self._cache_misses,
            'hit_rate': f"{hit_rate:.2%}"
        }
    
    def get_search_stats(self) -> Dict:
        """Get overall search statistics."""
        avg_iterations = (self._total_iterations / self._total_paths_found 
                         if self._total_paths_found > 0 else 0)
        return {
            'total_paths_found': self._total_paths_found,
            'total_iterations': self._total_iterations,
            'avg_iterations_per_path': f"{avg_iterations:.1f}"
        }
    
    def clear_cache(self):
        """Clear the path cache."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

