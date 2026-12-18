"""

Generic Algorithm Configuration

"""

from dataclasses import dataclass
from typing import Optional

@dataclass
class GAConfig:

    # Population parameter
    population_size: int = 500
    num_generations: int = 1000
    elite_size : int = 50

    # Genetic operators
    crossover_rate: float = 0.8
    mutation_rate: float = 0.2
    tournament_size: int = 5

    # Mutation strategy
    mutation_types: dict = None  

    # Convergence
    early_stopping_generations: int = 100
    min_improvement: float = 0.0001

    # Output
    verbose: bool = True
    save_history: bool = True
    plot_convergence: bool = True

    # Reproductivity 

    random_seed: Optional[int] = 42

    def __post__init(self):
        if self.mutation_types is None:
            self.mutation_types = {
                'swap': 0.5,
                'reverse' : 0.3,
                'insert' : 0.2,
                'scramble' : 0.1
            }

        if self.population_size < self.elite_size:
            raise ValueError("Elite size cannot be greater than population size.")
        
        if self.elite_size >= self.population_size:
            raise ValueError("Elite size must be less than population size.")
        
        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("Crossover rate must be between 0 and 1.")
        
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("Mutation rate must be between 0 and 1.")
        
        def __repr__(self):
            return(
                f"GAConfig(\n"
            f"  Population: {self.population_size}\n"
            f"  Generations: {self.num_generations}\n"
            f"  Elite: {self.elite_size}\n"
            f"  Crossover Rate: {self.crossover_rate}\n"
            f"  Mutation Rate: {self.mutation_rate}\n"
            f"  Tournament Size: {self.tournament_size}\n"
            f")"
            )

# Predefined configurations for different scenarios
SMALL_PROBLEM_CONFIG = GAConfig(
    population_size=50,
    num_generations=200,
    elite_size=10,
    crossover_rate=0.8,
    mutation_rate=0.2,
    early_stopping_generations=30
)

MEDIUM_PROBLEM_CONFIG = GAConfig(
    population_size=100,
    num_generations=500,
    elite_size=20,
    crossover_rate=0.85,
    mutation_rate=0.15,
    early_stopping_generations=50
)

LARGE_PROBLEM_CONFIG = GAConfig(
    population_size=200,
    num_generations=1000,
    elite_size=40,
    crossover_rate=0.9,
    mutation_rate=0.1,
    early_stopping_generations=100
)

QUICK_TEST_CONFIG = GAConfig(
    population_size=20,
    num_generations=50,
    elite_size=5,
    crossover_rate=0.8,
    mutation_rate=0.2,
    early_stopping_generations=10,
    verbose=True
)

