import csv
import os
import logging
from typing import List, Dict
from src.utils.models import Bin 

logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.bin_file = os.path.join(data_dir, 'bin_locations_chennai.csv')
        self.fill_file = os.path.join(data_dir, 'bin_fill_history_chennai.csv')

    def load_problem_instance(self, max_bins: int = 100) -> List[Bin]:
        if not os.path.exists(self.bin_file):
            raise FileNotFoundError(f"Bin file not found: {self.bin_file}")

        fill_levels = self._load_fill_levels()
        bins = []
        
        with open(self.bin_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if len(bins) >= max_bins: break
                
                b_id = int(row['bin_id'])
                p_str = row.get('priority', 'medium').lower()
                priority = 0.8 if p_str == 'high' else 0.3 if p_str == 'low' else 0.5

                bins.append(Bin(
                    id=b_id,
                    lat=float(row['latitude']),
                    lon=float(row['longitude']),
                    fill_level=fill_levels.get(b_id, 50.0),
                    priority=priority,
                    bin_type=row.get('bin_type', 'residential')
                ))
        return bins

    def _load_fill_levels(self) -> Dict[int, float]:
        levels = {}
        if os.path.exists(self.fill_file):
            with open(self.fill_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    levels[int(row['bin_id'])] = float(row['fill_percentage'])
        return levels