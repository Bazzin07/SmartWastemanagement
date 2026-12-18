"""

Evaluation function for quality of routes

"""

import numpy as np
from typing import List, Optional , Callable , Dict
from .chromosome import Chromosome


class FitnessEvaluator:

    """
    Based on a. total travel distance b. urgency collection c. time constraints d. vehicle capacity
    """

    
class FitnessEvaluator:
    def __init__(self, distance_matrix: np.ndarray):
        self.distance_matrix = distance_matrix

    def evaluate(self, chromosome: Chromosome) -> float:
        """Calculate and Set fitness for a chromosome."""
        genes = chromosome.genes
        total_dist = 0.0
        n = len(genes)
        
        for i in range(n - 1):
            u, v = genes[i], genes[i+1]
            total_dist += self.distance_matrix[u][v]
            
        # Store result in the chromosome
        chromosome.fitness = total_dist
        return total_dist
    
    def _calculate_distance(self , chromosome : Chromosome) -> float:
        total_distance = 0.0
        genes = chromosome.genes
        for i in range(len(genes) - 1):
            from_idx = genes[i]
            to_idx = genes[i + 1]
            total_distance += self.distance_matrix[from_idx][to_idx]

        return total_distance
    
    def _calculate_penalties(self , chromosome : Chromosome) -> float:

        penalty = 0.0

        if self.time_limit is not None : 
            route_time = self._calculate_route_time(chromosome)
            if route_time > self.time_limit:
                overtime = route_time - self.time_limit
                penalty += overtime * self.penalty_weights.get('time_violation')

        if self.vehicle_capacity is not None:
            total_demand  = self._calculate_total_demand(chromosome)
            if total_demand > self.vehicle_capacity:
                overcapacity = total_demand - self.vehicle_capacity
                penalty += overcapacity * self.penalty_weights.get('capacity_violation')

        return penalty
    

    def _calculate_urgency_bonus(self , chromosome : Chromosome) -> float:

        if not self.urgency_score:
            return 0.0
        
        bonus = 0.0
        bins = chromosome.get_bins_only()

        for positions , bin_idx in enumerate(bins):
            if bin_idx in self.urgency_score:
                urgency = self.urgency_score[bin_idx]
                position_factor = 1.0 - (positions / len(bins))
                bonus += urgency * position_factor * self.penalty_weights.get('urgency_bonus')

        return bonus
    
    def _calculate_route_time(self , chromosome : Chromosome) -> float:

        distance = self._calculate_distance(chromosome)
        travel_time = (distance / self.speed_kmh) * 60.0
        num_bins = chromosome.num_bins
        service_time = num_bins * self.service_time

        return travel_time + service_time
    
    def _calculate_total_demand(self , chromosome : Chromosome) -> float:

        total = 0.0
        for bin_idx in chromosome.get_bins_only():
            total += self.bin_demands.get(bin_idx , 0.0)
        return total
    
    def evaluate_population(self , population: List[Chromosome]) -> List[float]:

        return [self.evaluate(chromosome) for chromosome in population]
    
    def get_route_details(self , chromosome : Chromosome) -> Dict:

        distance = self._calculate_distance(chromosome)
        route_time = self._calculate_route_time(chromosome)
        total_demand = self._calculate_total_demand(chromosome) if self.bin_demands else 0.0
        penalties = self._calculate_penalties(chromosome)
        urgency_bonus = self._calculate_urgency_bonus(chromosome)

        return {
            'total_distance_km': round(distance, 2),
            'travel_time_minutes': round((distance / self.speed_kmph) * 60, 2),
            'service_time_minutes': round(chromosome.num_bins * self.service_time, 2),
            'total_time_minutes': round(route_time, 2),
            'total_time_hours': round(route_time / 60, 2),
            'num_bins': chromosome.num_bins,
            'total_demand_liters': round(total_demand, 2),
            'penalties': round(penalties, 2),
            'urgency_bonus': round(urgency_bonus, 2),
            'final_fitness': round(distance + penalties + urgency_bonus, 2),
            'time_limit_violated': route_time > self.time_limit if self.time_limit else False,
            'capacity_violated': total_demand > self.vehicle_capacity if self.vehicle_capacity else False
        }
    
    def get_cache_stats(self) -> Dict:
        
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0
        return {
            'cache_size': len(self._cache),
            'hits': self._cache_hits,
            'misses': self._cache_misses,
            'hit_rate': f"{hit_rate:.2%}"
        }
    
    def clear_cache(self):
        
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0


def simple_distance_fitness(chromosome: Chromosome , distance_matrix : np.ndarray) -> float:

    total = 0.0
    genes = chromosome.genes
    for i in range(len(genes) - 1):
        total += distance_matrix[genes[i]][genes[i + 1]]

    chromosome.fitness = total
    return total
