"""

Crossover Algorithms Module

This module contains various crossover algorithms used in genetic algorithms to combine the genetic information of parents and produce offspring.

"""


import numpy as np
from typing import List, Tuple, Optional
from .chromosome import Chromosome


class CrossoverOperator:
    
    
    def crossover(self, parent1: Chromosome, 
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        raise NotImplementedError


class OrderCrossover(CrossoverOperator):
    
    def crossover(self, parent1: Chromosome, 
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
       
        p1_bins = parent1.get_bins_only()
        p2_bins = parent2.get_bins_only()
        
        size = len(p1_bins)
        
        # Select crossover points
        point1, point2 = sorted(np.random.choice(size, 2, replace=False))
        
        # Create offspring 1
        child1_bins = self._ox_helper(p1_bins, p2_bins, point1, point2)
        
        # Create offspring 2
        child2_bins = self._ox_helper(p2_bins, p1_bins, point1, point2)
        
        # Create chromosomes with depot
        offspring1 = Chromosome([0] + child1_bins + [0])
        offspring2 = Chromosome([0] + child2_bins + [0])
        
        return offspring1, offspring2
    
    def _ox_helper(self, p1: List[int], p2: List[int], 
                   point1: int, point2: int) -> List[int]:
       # Helper function for Order Crossover
        size = len(p1)
        child = [None] * size
        
        # Copy substring from parent1
        child[point1:point2+1] = p1[point1:point2+1]
        
        # Get remaining genes from parent2
        copied = set(child[point1:point2+1])
        remaining = [g for g in p2 if g not in copied]
        
        # Fill remaining positions
        idx = 0
        for i in range(size):
            if child[i] is None:
                child[i] = remaining[idx]
                idx += 1
        
        return child
    
    def __repr__(self):
        return "OrderCrossover()"


class PMXCrossover(CrossoverOperator):
   
    
    def crossover(self, parent1: Chromosome, 
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
       
        p1_bins = parent1.get_bins_only()
        p2_bins = parent2.get_bins_only()
        
        size = len(p1_bins)
        
        # Select crossover points
        point1, point2 = sorted(np.random.choice(size, 2, replace=False))
        
        # Create offspring
        child1_bins = self._pmx_helper(p1_bins, p2_bins, point1, point2)
        child2_bins = self._pmx_helper(p2_bins, p1_bins, point1, point2)
        
        # Create chromosomes with depot
        offspring1 = Chromosome([0] + child1_bins + [0])
        offspring2 = Chromosome([0] + child2_bins + [0])
        
        return offspring1, offspring2
    
    def _pmx_helper(self, p1: List[int], p2: List[int], 
                    point1: int, point2: int) -> List[int]:
        """Helper function for PMX crossover."""
        size = len(p1)
        child = [None] * size
        
        # Copy substring from parent1
        child[point1:point2+1] = p1[point1:point2+1]
        
        # Create mapping
        mapping = {}
        for i in range(point1, point2 + 1):
            mapping[p1[i]] = p2[i]
        
        # Fill remaining positions from parent2
        for i in range(size):
            if child[i] is None:
                gene = p2[i]
                
                # Follow mapping chain if gene is already used
                while gene in child[point1:point2+1]:
                    gene = mapping.get(gene, gene)
                    if gene == p2[i]:  # Cycle detected
                        break
                
                child[i] = gene
        
        # Fix any remaining duplicates
        used = set(child[point1:point2+1])
        available = [g for g in p2 if g not in used]
        
        for i in range(size):
            if child[i] is None or child[i] in used and i < point1 or i > point2:
                if available:
                    child[i] = available.pop(0)
        
        return child
    
    def __repr__(self):
        return "PMXCrossover()"


class CycleCrossover(CrossoverOperator):
   
    
    def crossover(self, parent1: Chromosome, 
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
       
        p1_bins = parent1.get_bins_only()
        p2_bins = parent2.get_bins_only()
        
        size = len(p1_bins)
        
        # Find cycles
        cycles = self._find_cycles(p1_bins, p2_bins)
        
        # Create offspring by alternating cycles
        child1_bins = [None] * size
        child2_bins = [None] * size
        
        for i, cycle in enumerate(cycles):
            if i % 2 == 0:
                for idx in cycle:
                    child1_bins[idx] = p1_bins[idx]
                    child2_bins[idx] = p2_bins[idx]
            else:
                for idx in cycle:
                    child1_bins[idx] = p2_bins[idx]
                    child2_bins[idx] = p1_bins[idx]
        
        # Create chromosomes with depot
        offspring1 = Chromosome([0] + child1_bins + [0])
        offspring2 = Chromosome([0] + child2_bins + [0])
        
        return offspring1, offspring2
    
    def _find_cycles(self, p1: List[int], p2: List[int]) -> List[List[int]]:
        # Find cycles between two parents
        size = len(p1)
        visited = [False] * size
        cycles = []
        
        # Create mapping from gene to index in p2
        p2_index = {gene: idx for idx, gene in enumerate(p2)}
        
        for start in range(size):
            if visited[start]:
                continue
            
            cycle = []
            idx = start
            
            while not visited[idx]:
                visited[idx] = True
                cycle.append(idx)
                
                # Find where p1[idx] appears in p2
                gene = p1[idx]
                idx = p2_index.get(gene, idx)
                
                if idx == start:
                    break
            
            cycles.append(cycle)
        
        return cycles
    
    def __repr__(self):
        return "CycleCrossover()"


class EdgeRecombinationCrossover(CrossoverOperator):
   
    
    def crossover(self, parent1: Chromosome, 
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        
        p1_bins = parent1.get_bins_only()
        p2_bins = parent2.get_bins_only()
        
        # Build edge table
        edge_table = self._build_edge_table(p1_bins, p2_bins)
        
        # Create offspring using edge table
        child1_bins = self._erx_helper(p1_bins, edge_table.copy())
        child2_bins = self._erx_helper(p2_bins, edge_table.copy())
        
        # Create chromosomes with depot
        offspring1 = Chromosome([0] + child1_bins + [0])
        offspring2 = Chromosome([0] + child2_bins + [0])
        
        return offspring1, offspring2
    
    def _build_edge_table(self, p1: List[int], p2: List[int]) -> dict:
        """Build edge adjacency table from both parents."""
        edge_table = {gene: set() for gene in p1}
        
        for parent in [p1, p2]:
            for i in range(len(parent)):
                gene = parent[i]
                # Add left neighbor
                left = parent[i - 1]
                edge_table[gene].add(left)
                # Add right neighbor
                right = parent[(i + 1) % len(parent)]
                edge_table[gene].add(right)
        
        return edge_table
    
    def _erx_helper(self, start_parent: List[int], edge_table: dict) -> List[int]:
        """Build child using edge recombination."""
        child = []
        current = start_parent[0]
        remaining = set(start_parent)
        
        while remaining:
            child.append(current)
            remaining.discard(current)
            
            # Remove current from all edge lists
            for gene in edge_table:
                edge_table[gene].discard(current)
            
            if not remaining:
                break
            
            # Choose next gene
            neighbors = edge_table.get(current, set()) & remaining
            
            if neighbors:
                # Choose neighbor with fewest connections
                next_gene = min(neighbors, key=lambda g: len(edge_table.get(g, set()) & remaining))
            else:
                # No valid neighbors, pick random remaining
                next_gene = np.random.choice(list(remaining))
            
            current = next_gene
        
        return child
    
    def __repr__(self):
        return "EdgeRecombinationCrossover()"


def perform_crossover(parent1: Chromosome, 
                      parent2: Chromosome,
                      method: str = 'order',
                      crossover_rate: float = 0.8) -> Tuple[Chromosome, Chromosome]:
    # Check if crossover should happen
    if np.random.random() > crossover_rate:
        return parent1.copy(), parent2.copy()
    
    methods = {
        'order': OrderCrossover,
        'ox': OrderCrossover,
        'pmx': PMXCrossover,
        'cycle': CycleCrossover,
        'cx': CycleCrossover,
        'erx': EdgeRecombinationCrossover
    }
    
    if method not in methods:
        raise ValueError(f"Unknown crossover method: {method}")
    
    operator = methods[method]()
    return operator.crossover(parent1, parent2)

