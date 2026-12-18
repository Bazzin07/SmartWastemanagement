"""

Selection algorithm for selecting parent chromosomes

"""


import numpy as np
from typing import List , Tuple , Optional
from .chromosome import Chromosome

class SelectionStrategy: 

    def select(self , population: List[Chromosome] , num_parents: int) -> List[Chromosome]:
        raise NotImplementedError("Selection strategy must implement the select method.")
    
class TournamentSelection(SelectionStrategy):

    """Selects k individuals and picks the best one"""

    def __init__(self , tournament_size: int= 5):
        
        self.tournament_size = tournament_size

    def select(self , population  : List[Chromosome] , num_parents: int ) -> List[Chromosome]:

        parents = []

        for _ in range(num_parents):

            tournament_indices = np.random.choice(len(population) , size = min(self.tournament_size , len(population)), replace = False)

            tournament = [population[i] for i in tournament_indices]

            winner = min(tournament , key = lambda c: c.fitness if c.fitness is not None else float('inf'))
            parents.append(winner.copy())

        return parents
    
    def __repr__(self) -> str:
        return f"TournamentSelection(tournament_size={self.tournament_size})"
    
class RouletteWheelSelection(SelectionStrategy):

    """Probabilistic selection based on fitness values"""

    def select(self , population : List[Chromosome] , num_parents: int) -> List[Chromosome]:

        fitness_values = np.array([c.fitness if c.fitness is not None else float('inf') for c in population])

        max_fitness = np.max(fitness_values[fitness_values != float('inf')]) 
        inverted = max_fitness - fitness_values + 1 # Invert fitness values for minimization
        inverted[fitness_values == float('inf')] = 0.001

        probabilities = inverted / np.sum(inverted) # Normalize to probablities

        indices = np.random.choice(len(population) , size = num_parents , replace = True , p = probabilities)

        return [population[i].copy() for i in indices]

class RankSelection(SelectionStrategy):

    def __init__(self , selection_pressure: float = 2.0):
        self.selection_pressure = selection_pressure

    def select(self , population : List[Chromosome] , num_parents: int) -> List[Chromosome]:

        n = len(population)

        sorted_pop = sorted(enumerate(population) , key = lambda x : x[1].fitness if x[1].fitness is not None else float('inf'))
        ranks = np.arange(n , 0 , -1)

        probabilities = ranks ** self.selection_pressure
        probabilities = probabilities / probabilities.sum()

        selection_positions = np.random.choice(n , size=num_parents , replace= True , p = probabilities)

        parents = []
        for pos in selection_positions:
            original_idx = sorted_pop[pos][0]
            parents.append(sorted_pop[original_idx].copy())

        return parents
    
    def __repr__(self) -> str:
        return f"RankSelection(selection_pressure={self.selection_pressure})"
    
class EliteSelection(SelectionStrategy):

    """ Keeps the best K individuals """

    def __init__ (self , elite_size: int = 10 , base_selection : Optional[SelectionStrategy] = None):

        self.elite_size = elite_size
        self.base_selection = base_selection if base_selection is not None else TournamentSelection()

    def select(self , population : List[Chromosome] , num_parents: int) -> List[Chromosome]:

        sorted_population = sorted(population , key = lambda c: c.fitness if c.fitness is not None else float('inf'))

        elite_count = min(self.elite_size , num_parents )
        elite = [c.copy() for c in sorted_population[:elite_count]]

        remaining = num_parents - elite_count
        if remaining > 0:
            others = self.base_selection.select(population , remaining)
            return elite + others
        
        return elite
    
    def get_elite(self , population : List[Chromosome]) -> List[Chromosome]:

        sorted_population = sorted(population , key = lambda c: c.fitness if c.fitness is not None else float('inf'))

        elite = [c.copy() for c in sorted_population[:self.elite_size]]

        return elite
    
    def __repr__(self) -> str:
        return f"EliteSelection(elite_size={self.elite_size} , base_selection={self.base_selection})"
    
def select_parents(population : List[Chromosome] , num_parents: int , method: str = 'tournament' , **kwargs) -> List[Chromosome]:

    methods = {
        'tournament': TournamentSelection,
        'roulette': RouletteWheelSelection,
        'rank': RankSelection,
        'elite': EliteSelection
    }
    
    if method not in methods:
        raise ValueError(f"Unknown selection method: {method}")
    
    selector = methods[method](**kwargs)
    return selector.select(population, num_parents)

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 TESTING SELECTION MODULE")
    print("=" * 60)
    
    # Create test population
    population = []
    for i in range(20):
        genes = [0] + list(np.random.permutation(range(1, 10))) + [0]
        chrome = Chromosome(genes, fitness=np.random.uniform(50, 150))
        population.append(chrome)
    
    print(f"\n📊 Test Population: {len(population)} chromosomes")
    print(f"   Fitness range: {min(c.fitness for c in population):.1f} - {max(c.fitness for c in population):.1f}")
    
    # Test 1: Tournament Selection
    print("\n🏆 Test 1: Tournament Selection")
    tournament = TournamentSelection(tournament_size=5)
    parents = tournament.select(population, num_parents=10)
    avg_fitness = np.mean([p.fitness for p in parents])
    print(f"   Selected: {len(parents)} parents")
    print(f"   Avg fitness: {avg_fitness:.1f}")
    
    # Test 2: Roulette Wheel Selection
    print("\n🎰 Test 2: Roulette Wheel Selection")
    roulette = RouletteWheelSelection()
    parents = roulette.select(population, num_parents=10)
    avg_fitness = np.mean([p.fitness for p in parents])
    print(f"   Selected: {len(parents)} parents")
    print(f"   Avg fitness: {avg_fitness:.1f}")
    
    # Test 3: Rank Selection
    print("\n📈 Test 3: Rank Selection")
    rank = RankSelection(selection_pressure=2.0)
    parents = rank.select(population, num_parents=10)
    avg_fitness = np.mean([p.fitness for p in parents])
    print(f"   Selected: {len(parents)} parents")
    print(f"   Avg fitness: {avg_fitness:.1f}")
    
    # Test 4: Elitist Selection
    print("\n👑 Test 4: Elitist Selection")
    elitist = EliteSelection(elite_size=5)
    parents = elitist.select(population, num_parents=10)
    elite = parents[:5]
    print(f"   Elite (best 5): {[f'{c.fitness:.1f}' for c in elite]}")
    
    # Test 5: Convenience function
    print("\n🔧 Test 5: Convenience Function")
    parents = select_parents(population, num_parents=5, method='tournament', tournament_size=3)
    print(f"   Selected: {len(parents)} parents")
