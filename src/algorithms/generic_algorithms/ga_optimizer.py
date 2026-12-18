import numpy as np
from typing import List, Dict, Any

from .config import GAConfig
from .population import Population
from .fitness import FitnessEvaluator
# IMPORT YOUR ADVANCED FUNCTION
from .selection import select_parents 
from .crossover import perform_crossover
from .mutation import apply_mutation
from .chromosome import Chromosome

class GeneticOptimizer:
    def __init__(self, config: GAConfig, distance_matrix: np.ndarray):
        self.config = config
        self.distance_matrix = distance_matrix
        self.fitness_evaluator = FitnessEvaluator(distance_matrix)

    def solve(self, num_bins: int, bins_to_visit: List[int]) -> Dict[str, Any]:
        print("Starting Genetic Algorithm Optimization...")
        
        # 1. Initialize
        pop = Population.initialize(
            pop_size=self.config.population_size, 
            num_bins=num_bins, 
            bins_to_visit=bins_to_visit
        )
        
        best_route = None
        best_fitness = float('inf')
        generations_without_improvement = 0
        history = []
        
        # 2. Evolution Loop
        for generation in range(self.config.num_generations):
            pop.generation = generation
            
            # Evaluate Fitness
            pop.evaluate(self.fitness_evaluator)
            
            # Track Best
            current_best = pop.best_chromosome
            if current_best and (current_best.fitness < best_fitness):
                best_fitness = current_best.fitness
                best_route = current_best.genes[:]
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1
            
            history.append(best_fitness)
            if generation % 10 == 0:
                print(f"Gen {generation}: Best Dist = {best_fitness:.2f}")

            # Early Stopping
            if generations_without_improvement >= getattr(self.config, 'early_stopping_rounds', 50):
                print(f"Stopping early at generation {generation} due to no improvement.")
                break

            # --- KEY CHANGE: Use your advanced selector correctly ---
            # Your select_parents function expects List[Chromosome], not Population object
            # And it returns a List[Chromosome]
            parents = select_parents(
                population=pop.chromosomes,  # Pass the LIST of chromosomes
                num_parents=self.config.population_size,
                method='tournament',         # You can change to 'rank', 'roulette', etc.
                tournament_size=3
            )
            # --------------------------------------------------------
            
            next_chromosomes = []
            
            # Elitism (Your Selection module handles standard selection, 
            # but we explicitly preserve "best ever" if desired, or rely on EliteSelection)
            
            # If you want to rely purely on your selection module, you can skip manual elitism here.
            # But usually, it's safer to keep explicit elitism in the loop:
            sorted_parents = sorted(parents, key=lambda x: x.fitness if x.fitness else float('inf'))
            if self.config.elite_size > 0:
                next_chromosomes.extend([p.copy() for p in sorted_parents[:self.config.elite_size]])
            
            # Generate Offspring
            while len(next_chromosomes) < self.config.population_size:
                # Pick 2 random parents from the selected pool
                indices = np.random.choice(len(parents), 2, replace=False)
                p1 = parents[indices[0]]
                p2 = parents[indices[1]]
                
                if np.random.random() < self.config.crossover_rate:
                    # perform_crossover returns a tuple of two Chromosome objects
                    child1, child2 = perform_crossover(p1, p2)
                else:
                    child1 = p1.copy()
                    child2 = p2.copy()
                
                # Apply mutation to both children (mutation handles rate internally)
                if np.random.random() < self.config.mutation_rate:
                    child1 = apply_mutation(child1)
                if np.random.random() < self.config.mutation_rate:
                    child2 = apply_mutation(child2)
                
                # Add children to next generation (check population size limit)
                next_chromosomes.append(child1)
                if len(next_chromosomes) < self.config.population_size:
                    next_chromosomes.append(child2)
            
            # Create new generation
            pop = Population(chromosomes=next_chromosomes, generation=generation+1)

        return {
            "route": best_route,
            "distance": best_fitness,  # Map best_fitness to distance for consistency
            "best_fitness": best_fitness,
            "generations": generation + 1,
            "history": history
        }