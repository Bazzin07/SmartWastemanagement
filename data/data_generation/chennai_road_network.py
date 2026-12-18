import osmnx as ox
import networkx as nx
from pathlib import Path
import pandas as pd

PLACE_NAME = "Chennai, India"
OUTPUT_DIR = Path("data/kaggle/road_network").resolve()

def fetch_chennai_road_network():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        graph = ox.graph_from_place(PLACE_NAME, network_type='drive')
    except Exception as e:
        print(f"Error fetching road network for {PLACE_NAME}: {e}")
        return None
    
    nodes , edges = ox.graph_to_gdfs(graph)

    nodes_df = nodes[['y' , 'x']].reset_index()
    nodes_df.columns = ['node_id' , 'latitude' , 'longitude']
    nodes_file = OUTPUT_DIR / "nodes_chennai.csv"
    nodes_df.to_csv(nodes_file , index = False)
    print(f"Saved nodes to {nodes_file}")

    edges_df = edges.reset_index()  
    if 'maxspeed' in edges_df.columns:
        edges_df['maxspeed'] = 40

    final_edges = edges_df[['u' , 'v' , 'length' , 'maxspeed']].copy()
    final_edges.columns = ['source_id' , 'target_id' , 'distance_meters' , 'speed_limit']

    edges_file = OUTPUT_DIR / "roadNet.csv"
    final_edges.to_csv(edges_file , index = False)
    print(f"Saved edges to {edges_file}")

if __name__ == "__main__":
    fetch_chennai_road_network()