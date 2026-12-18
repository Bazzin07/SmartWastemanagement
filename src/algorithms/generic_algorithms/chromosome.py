"""

Chromosome Module

"""

import numpy as np
from typing import List, Optional
import random
import copy

class Chromosome:
    def __init__(self, genes: List[int] , fitness: Optional[float] = None):
        self.genes = genes
        self.fitness: float = fitness

    def get_bins_only(self) -> List[int]:
        """
        Returns the list of bin IDs (genes). 
        Used by crossover operators that need to ignore potential depot markers 
        if genes contained routing metadata.
        """
        # For now, genes ARE the bins, so we just return them.
        return self.genes

    def copy(self) -> 'Chromosome':
        """Create a deep copy of the chromosome."""
        return Chromosome(self.genes[:], self.fitness)

    def __repr__(self):
        fit_str = f"{self.fitness:.2f}" if self.fitness is not None else "None"
        return f"Chromosome(fitness={fit_str}, len={len(self.genes)})"

    @staticmethod
    def create_random_chromosome(num_bins: int, valid_bins: Optional[List[int]] = None) -> 'Chromosome':
        """Factory function for initialization."""
        if valid_bins is None:
            valid_bins = list(range(num_bins))

        genes = valid_bins[:]
        random.shuffle(genes)
        return Chromosome(genes)

    @property
    def length(self) -> int:
        return len(self.genes)
    
    @property
    def num_bins(self) -> int:
        return self.length - 2  
    
    def get_bins_only(self) -> List[int]:
        return list(self.genes[1:-1])

    def copy(self) -> 'Chromosome' : # Return a deep copy of the chromosome
            return Chromosome(
                genes=copy.deepcopy(self.genes),
                fitness=self.fitness
            )
        
    def __len__(self) -> int:
            return len(self.genes)
        
    def __getitem__(self , idx: int) -> int:
            return self.genes[idx]
        
    def __setitem__(self , idx: int , value: int) -> None:
            self.genes[idx] = value

    def __repr__(self) -> str:

            bins_str = str(self.genes[:5]) + "..." + str(self.genes[-2:]) if len(self.genes) > 7 else str(self.genes)
            fitness_str = f"{self.fitness:.2f}" if self.fitness is not None else "None"
            return f"Chromosome(bins={self.num_bins}, fitness={fitness_str} , route={bins_str})"
        
    def __eq__(self , other: 'Chromosome') -> bool:
            return self.genes == other.genes and self.fitness == other.fitness
        
    def __hash__(self) -> int:
            return hash((tuple(self.genes)))
        
    def __lt__(self , other: 'Chromosome') -> bool:
            if self.fitness is None or other.fitness is None:
                raise ValueError("Cannot compare chromosomes with undefined fitness.")
            return self.fitness < other.fitness
        
def create_random_chromosome(num_bins : int , bins_to_visit: Optional[List[int]] = None , seed: Optional[int] = None) -> Chromosome:

    if seed is not None:
        np.random.seed(seed)

    if bins_to_visit is None:
        bins_to_visit = list(range(1 , num_bins))
    else:
        bins_to_visit = list(bins_to_visit)

    np.random.shuffle(bins_to_visit)

    genes = [0] + bins_to_visit + [0]
    return Chromosome(genes=genes)

def create_neareast_neighbour_chromosome(distance_matrix : np.ndarray , start_idx: int = 0 , bins_to_visit: Optional[List[int]] = None) -> Chromosome:

    n = len(distance_matrix)

    if bins_to_visit is None:
        to_visit = set(range(n)) - {start_idx}
    else:
        to_visit = set(bins_to_visit) - {start_idx}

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

    route.append(start_idx)

    return Chromosome(route)


def chromosome_diversity(population: List[Chromosome]) -> float:

    if len(population) < 2:
        return 0.0

    unique_routes = set()
    for chrome in population:
        bins_tuple = tuple(chrome.get_bins_only())
        unique_routes.add(bins_tuple)

    diversity = len(unique_routes) / len(population)
    return diversity


    
    

