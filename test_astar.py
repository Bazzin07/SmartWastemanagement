"""Test A* algorithm with Chennai data."""

from src.algorithms.astar import AStarPathfinder, AStarConfig, RoadGraph

# Load graph
print("📊 Building graph from Chennai bins...")
graph = RoadGraph.from_bin_locations(
    "data/chennai/bin_locations_chennai.csv",
    max_neighbors=10,
    max_distance_km=5.0
)
print(f"   {graph}")

# Create pathfinder
config = AStarConfig(verbose=True)
pathfinder = AStarPathfinder(graph, config)

# Test pathfinding
print("\n🔍 Finding path from Bin 1 to Bin 100...")
path, distance = pathfinder.find_path(1, 100)
print(f"   Result: {len(path)} nodes, {distance:.2f} km")

# Test GA integration
print("\n🔗 Simulating GA output...")
ga_route = [1, 50, 100, 150, 200, 1]  # GA says: visit these bins in order
detailed_path, total_dist = pathfinder.find_multi_waypoint_path(ga_route)
print(f"   GA Route: {ga_route}")
print(f"   Detailed Path: {len(detailed_path)} nodes")
print(f"   Total Distance: {total_dist:.2f} km")

print("\n✅ A* Algorithm working with Chennai data!")