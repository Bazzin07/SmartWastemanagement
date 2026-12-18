import numpy as np
from typing import List, Optional, Dict
from .chromosome import Chromosome , create_random_chromosome
from .fitness import FitnessEvaluator

class Population:
    def __init__(self , chromosomes: List[Chromosome] , generation : int = 0 ):
        self.chromosomes = chromosomes
        self.generation = generation
        self.best_chromosome: Optional[Chromosome] = None
        self.avg_fitness : float = 0.0
        self._update_stats()

    @classmethod
    def initialize(cls , pop_size: int , num_bins : int , bins_to_visit: Optional[List[int]] = None) -> 'Population':
        chromosomes = [create_random_chromosome(num_bins , bins_to_visit) for _ in range(pop_size)]
        return cls(chromosomes)
    
    def evaluate(self , evaluator : FitnessEvaluator) :
        for chrome in self.chromosomes:
            if chrome.fitness is None:
                evaluator.evaluate(chrome)
        self._update_stats()

    def _update_stats(self):
        if not self.chromosomes:
            return
        # Check if any chromosome has None fitness - if so, skip sorting until evaluated
        if any(c.fitness is None for c in self.chromosomes):
            return
        self.chromosomes.sort(key=lambda c: c.fitness)
        self.best_chromosome = self.chromosomes[0].copy()
        self.avg_fitness = np.mean([c.fitness for c in self.chromosomes])

    def get_stats(self) -> Dict:
        return{
            'generation': self.generation,
            'best_fitness': self.best_chromosome.fitness if self.best_chromosome else None,
            'avg_fitness': self.avg_fitness
        }
    
    def __len__(self) -> int:
        """Return population size."""
        return len(self.chromosomes)
    
    def __getitem__(self, idx: int) -> Chromosome:
        """Get chromosome by index."""
        return self.chromosomes[idx]
    
    def __repr__(self) -> str:
        """String representation."""
        best = f"{self.best_chromosome.fitness:.2f}" if self.best_chromosome else "N/A"
        return f"Population(gen={self.generation}, size={len(self.chromosomes)}, best={best})"
        
