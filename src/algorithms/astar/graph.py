"""
Graph Module
============
Road network graph representation for A* pathfinding.

"""

import csv
import json
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from .heuristics import haversine_distance


@dataclass
class Node:
    
    id: int
    lat: float
    lon: float
    node_type: str = "bin"
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other):
        if isinstance(other, Node):
            return self.id == other.id
        return False
    
    def __repr__(self):
        return f"Node(id={self.id}, lat={self.lat:.4f}, lon={self.lon:.4f})"


@dataclass
class Edge:
   
    from_node: int
    to_node: int
    weight: float
    road_type: str = "unknown"
    
    def __repr__(self):
        return f"Edge({self.from_node} -> {self.to_node}, weight={self.weight:.2f})"


class RoadGraph:
   
    
    def __init__(self):
        """Initialize empty graph."""
        self.nodes: Dict[int, Node] = {}
        self.edges: Dict[int, List[Edge]] = {}  # Adjacency list
        self._node_coords: Dict[int, Tuple[float, float]] = {}  # Fast coord lookup
    
    @property
    def num_nodes(self) -> int:
        """Number of nodes in the graph."""
        return len(self.nodes)
    
    @property
    def num_edges(self) -> int:
        """Number of edges in the graph."""
        return sum(len(edges) for edges in self.edges.values())
    
    def add_node(self, node_id: int, lat: float, lon: float, node_type: str = "bin"):
       
        self.nodes[node_id] = Node(id=node_id, lat=lat, lon=lon, node_type=node_type)
        self._node_coords[node_id] = (lat, lon)
        
        # Initialize empty adjacency list
        if node_id not in self.edges:
            self.edges[node_id] = []
    
    def add_edge(self, from_id: int, to_id: int, 
                 weight: Optional[float] = None,
                 road_type: str = "unknown",
                 bidirectional: bool = True):
       
        # Validate nodes exist
        if from_id not in self.nodes:
            raise ValueError(f"Source node {from_id} not found in graph")
        if to_id not in self.nodes:
            raise ValueError(f"Destination node {to_id} not found in graph")
        
        # Calculate weight if not provided
        if weight is None:
            lat1, lon1 = self._node_coords[from_id]
            lat2, lon2 = self._node_coords[to_id]
            weight = haversine_distance(lat1, lon1, lat2, lon2)
        
        # Add forward edge
        edge = Edge(from_node=from_id, to_node=to_id, weight=weight, road_type=road_type)
        self.edges[from_id].append(edge)
        
        # Add reverse edge if bidirectional
        if bidirectional:
            reverse_edge = Edge(from_node=to_id, to_node=from_id, weight=weight, road_type=road_type)
            if to_id not in self.edges:
                self.edges[to_id] = []
            self.edges[to_id].append(reverse_edge)
    
    def get_neighbors(self, node_id: int) -> List[Tuple[int, float]]:
        
        if node_id not in self.edges:
            return []
        return [(edge.to_node, edge.weight) for edge in self.edges[node_id]]
    
    def get_node_coords(self, node_id: int) -> Optional[Tuple[float, float]]:
        """Get (lat, lon) coordinates of a node."""
        return self._node_coords.get(node_id)
    
    def get_node(self, node_id: int) -> Optional[Node]:
        """Get node object by ID."""
        return self.nodes.get(node_id)
    
    def has_node(self, node_id: int) -> bool:
        """Check if node exists in graph."""
        return node_id in self.nodes
    
    def has_edge(self, from_id: int, to_id: int) -> bool:
        """Check if edge exists between two nodes."""
        if from_id not in self.edges:
            return False
        return any(edge.to_node == to_id for edge in self.edges[from_id])
    
    def find_nearest_node(self, lat: float, lon: float) -> Optional[int]:
       
        if not self.nodes:
            return None
        
        nearest_id = None
        min_dist = float('inf')
        
        for node_id, (node_lat, node_lon) in self._node_coords.items():
            dist = haversine_distance(lat, lon, node_lat, node_lon)
            if dist < min_dist:
                min_dist = dist
                nearest_id = node_id
        
        return nearest_id
    
    def get_edge_weight(self, from_id: int, to_id: int) -> float:
        """Get weight of edge between two nodes."""
        if from_id not in self.edges:
            return float('inf')
        
        for edge in self.edges[from_id]:
            if edge.to_node == to_id:
                return edge.weight
        
        return float('inf')
    

    @classmethod
    def from_bin_locations(cls, csv_file: str, 
                           connect_all: bool = False,
                           max_neighbors: int = 10,
                           max_distance_km: float = 5.0) -> 'RoadGraph':
        graph = cls()
        bins_data = []
        
        # Load bin locations
        print(f"Loading bins from {csv_file}...")
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                bin_id = int(row['bin_id'])
                lat = float(row['latitude'])
                lon = float(row['longitude'])
                bin_type = row.get('bin_type', 'residential')
                
                graph.add_node(bin_id, lat, lon, node_type=bin_type)
                bins_data.append((bin_id, lat, lon))
        
        print(f"   Loaded {len(bins_data)} bins")
        
        # Create edges
        if connect_all:
            # Fully connected (O(n^2) - slow for large datasets)
            print(f"   Creating fully connected graph...")
            for i, (id1, lat1, lon1) in enumerate(bins_data):
                for id2, lat2, lon2 in bins_data[i+1:]:
                    dist = haversine_distance(lat1, lon1, lat2, lon2)
                    if dist <= max_distance_km:
                        graph.add_edge(id1, id2, dist, "direct", bidirectional=True)
        else:
            # Sparse: Connect to K nearest neighbors
            print(f"   Connecting each bin to {max_neighbors} nearest neighbors...")
            for bin_id, lat, lon in bins_data:
                # Calculate distances to all other bins
                distances = []
                for other_id, other_lat, other_lon in bins_data:
                    if other_id != bin_id:
                        dist = haversine_distance(lat, lon, other_lat, other_lon)
                        if dist <= max_distance_km:
                            distances.append((other_id, dist))
                
                # Sort by distance and connect to K nearest
                distances.sort(key=lambda x: x[1])
                for neighbor_id, dist in distances[:max_neighbors]:
                    # Add edge only if not already exists
                    if not graph.has_edge(bin_id, neighbor_id):
                        graph.add_edge(bin_id, neighbor_id, dist, "direct", bidirectional=True)
        
        print(f"   Created {graph.num_edges} edges")
        return graph
    
    @classmethod
    def from_csv_files(cls, nodes_file: str, edges_file: str) -> 'RoadGraph':
        """
        Load graph from separate nodes and edges CSV files.
        
        Expected formats:
        - nodes: node_id, latitude, longitude
        - edges: from_node, to_node, weight
        """
        graph = cls()
        
        # Load nodes
        with open(nodes_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                node_id = int(row.get('node_id', row.get('id')))
                lat = float(row.get('latitude', row.get('lat')))
                lon = float(row.get('longitude', row.get('lon', row.get('lng'))))
                graph.add_node(node_id, lat, lon)
        
        # Load edges
        with open(edges_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Handle various column names for source/target
                from_id_raw = row.get('from_node') or row.get('source') or row.get('from') or row.get('source_id')
                to_id_raw = row.get('to_node') or row.get('target') or row.get('to') or row.get('target_id')
                
                # If we still can't find keys, maybe it's unkeyed (unlikely for DictReader unless header is missing)
                # Just skip if missing
                if not from_id_raw or not to_id_raw:
                    continue

                from_id = int(from_id_raw)
                to_id = int(to_id_raw)
                
                weight_raw = row.get('weight') or row.get('distance') or row.get('distance_meters') or 0
                weight = float(weight_raw) or None
                
                road_type = row.get('road_type') or row.get('type') or row.get('speed_limit') or 'unknown'
                
                # Check if nodes exist first (some datasets have edges for missing nodes)
                if graph.has_node(from_id) and graph.has_node(to_id):
                    graph.add_edge(from_id, to_id, weight, road_type, bidirectional=True)
        
        return graph
    
    @classmethod
    def from_json(cls, json_file: str) -> 'RoadGraph':
        """Load graph from JSON file."""
        graph = cls()
        
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        # Load nodes
        for node_data in data.get('nodes', []):
            graph.add_node(
                node_id=node_data['id'],
                lat=node_data['lat'],
                lon=node_data['lon'],
                node_type=node_data.get('type', 'bin')
            )
        
        # Load edges
        for edge_data in data.get('edges', []):
            graph.add_edge(
                from_id=edge_data['from'],
                to_id=edge_data['to'],
                weight=edge_data.get('weight'),
                road_type=edge_data.get('type', 'unknown'),
                bidirectional=edge_data.get('bidirectional', True)
            )
        
        return graph
    
    def to_json(self, filepath: str):
        """Save graph to JSON file."""
        data = {
            'nodes': [
                {
                    'id': node.id,
                    'lat': node.lat,
                    'lon': node.lon,
                    'type': node.node_type
                }
                for node in self.nodes.values()
            ],
            'edges': []
        }
        
        # Collect unique edges (avoid duplicates from bidirectional)
        seen_edges = set()
        for from_id, edge_list in self.edges.items():
            for edge in edge_list:
                edge_key = tuple(sorted([edge.from_node, edge.to_node]))
                if edge_key not in seen_edges:
                    seen_edges.add(edge_key)
                    data['edges'].append({
                        'from': edge.from_node,
                        'to': edge.to_node,
                        'weight': edge.weight,
                        'type': edge.road_type,
                        'bidirectional': True
                    })
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def __repr__(self) -> str:
        return f"RoadGraph(nodes={self.num_nodes}, edges={self.num_edges})"


