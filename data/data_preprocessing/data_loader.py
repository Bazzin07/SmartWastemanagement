import json
from pathlib import Path
import pandas as pd
from typing import Dict , Optional , Tuple

class DataLoader:

    def __init__(self , data_dir: str = "data"):
        self.data_dir = Path(data_dir).resolve()
        self.chennai_dir = self.data_dir / "chennai"
        self.kaggle_dir = self.data_dir / "kaggle" 

        self._cache = {}

    def load_bin_locations(self) -> pd.DataFrame:

        cache_key = "bin_locations"
        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = self.chennai_dir / "bin_locations_chennai.csv"
        df = pd.read_csv(filepath)
        self._cache[cache_key] = df
        return df

    def load_fill_history(self) -> pd.DataFrame:

        cache_key = "fill_history"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        filepath = self.chennai_dir / "bin_fill_history_chennai.csv"
        df = pd.read_csv(filepath)
        self._cache[cache_key] = df
        return df
    
    def load_config(self) -> Dict:

        cache_key = "config"

        if cache_key in self._cache:
            return self._cache[cache_key]

        filepath = self.chennai_dir / "config_chennai.json"
        with open(filepath , "r") as f:
            config = json.load(f)
        self._cache[cache_key] = config
        return config
    
    def load_road_network(self) -> Optional[pd.DataFrame]:

        cache_key = "road_network"

        if cache_key in self._cache:
            return self._cache[cache_key]

        possible_paths = [
            self.kaggle_dir / "road_network" / "roadNet.csv",
            self.kaggle_dir / "road_network" / "edges.csv",
            self.kaggle_dir / "road_networks" / "roadNet.csv",
        ]

        for filepath in possible_paths:
            if filepath.exists():
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df         
        print("Road network file not found in expected locations.")
        return None

    def load_traffic_data(self) -> Optional[pd.DataFrame]:

        cache_key = "traffic"

        if cache_key in self._cache:
            return self._cache[cache_key]
        
        possible_paths = [
            self.kaggle_dir / "traffic" / "traffic_data.csv",
            self.kaggle_dir / "traffic" / "traffic.csv",
        ]

        for filepath in possible_paths:
            if filepath.exists():
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df
        print("Traffic data file not found in expected locations.")
        return None
    
    def load_vrp_benchmark(self) -> Optional[pd.DataFrame]:
        
        cache_key = "vrp"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        possible_paths = [
            self.kaggle_dir / "vrp" / "vrp_benchmark.csv",
            self.kaggle_dir / "vrp_benchmark" / "vrp_data.csv",
        ]

        for filepath in possible_paths:
            if filepath.exists():
                df = pd.read_csv(filepath)
                self._cache[cache_key] = df
                return df
        print("VRP benchmark file not found in expected locations.")
        return None
    
    def load_all_data(self) -> Dict[str , any]:
         
        data = {
            'bins': self.load_bin_locations(),
            'fill_history': self.load_fill_history(),
            'config': self.load_config(),
            'road_network': self.load_road_network(),
            'traffic': self.load_traffic_data(),
            'vrp': self.load_vrp_benchmark()
        }
        return data
    
    def clear_cache(self):
        self._cache = {}


def main():
        loader = DataLoader(data_dir="data")
        data = loader.load_all_data()
        
        print("\n" + "="*50)
        print("BINS SAMPLE")
        print("="*50)
        bins = data['bins']
        print(f"Total bins: {len(bins)}")
        print(f"Columns: {list(bins.columns)}")
        print("\nFirst 3 rows:")
        print(bins.head(3))
    
    # Inspect fill history
        print("\n" + "="*50)
        print("FILL HISTORY SAMPLE")
        print("="*50)
        fill = data['fill_history']
        print(f"Total records: {len(fill)}")
        print(f"Columns: {list(fill.columns)}")
        print("\nFirst 3 rows:")
        print(fill.head(3))
    
    # Show config
        print("\n" + "="*50)
        print("CONFIGURATION")
        print("="*50)
        config = data['config']
        for key, value in config.items():
            print(f"  {key}: {value}")
    
        # Summary
        print("\n" + "="*50)
        print("SUMMARY")
        print("="*50)
        print(f"✓ Bin locations: {len(data['bins'])} bins")
        print(f"✓ Fill history: {len(data['fill_history'])} records")
        print(f"✓ Config: {len(data['config'])} settings")
        print(f"{'✓' if data['road_network'] is not None else '⚠'} Road network")
        print(f"{'✓' if data['traffic'] is not None else '⚠'} Traffic data")
        print(f"{'✓' if data['vrp'] is not None else '⚠'} VRP benchmark")

if __name__ == "__main__":
    main()