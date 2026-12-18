"""

Mutation Algorithms Module for introducing variations in chromosomes.

"""

import numpy as np
from typing import List, Optional, Dict
from .chromosome import Chromosome

class MutationOperator:
    def mutate(self , chromosome: Chromosome , mutation_rate: float) -> Chromosome:
        raise NotImplementedError("MutationOperator is an abstract base class.")
    
class SwapMutation(MutationOperator):

    def mutate(self , chromosome: Chromosome , mutation_rate : float) -> Chromosome:
        if np.random.random() > mutation_rate:
            return chromosome
        
        bins = chromosome.get_bins_only()
        if len(bins) < 2:
            return chromosome
        
        idx1 , idx2 = np.random.choice(len(bins) , 2 , replace = False)
        bins[idx1] , bins[idx2] = bins[idx2] , bins[idx1]

        return Chromosome([0] + bins + [0])
    
class InversionMutation(MutationOperator):

    def mutate(self , chromosome: Chromosome , mutation_rate : float) -> Chromosome:
        if np.random.random() > mutation_rate:
            return chromosome
        
        bins = chromosome.get_bins_only()
        if len(bins) < 2:
            return chromosome
        
        idx1 , idx2 = np.random.choice(len(bins) , 2 , replace = False)
        bins[idx1:idx2+1] = reversed(bins[idx1:idx2+1])

        return Chromosome([0] + bins + [0])
    
class ScrambleMutation(MutationOperator):

    def mutate(self , chromosome: Chromosome , mutation_rate : float) -> Chromosome:
        if np.random.random() > mutation_rate:
            return chromosome
        
        bins = chromosome.get_bins_only()
        if len(bins) < 2:
            return chromosome
        
        idx1 , idx2 = np.random.choice(len(bins) , 2 , replace = False)
        segment = bins[idx1:idx2+1]
        np.random.shuffle(segment)
        bins[idx1:idx2+1] = segment

        return Chromosome([0] + bins + [0])
    
def apply_mutation(chromosome: Chromosome , mutaation_rate : float = 0.1 , strategies: Optional[Dict] = None) -> Chromosome:
    if np.random.random() > mutaation_rate:
        return chromosome
    
    if strategies is None:
        strategies = { 'swap' : 0.4 , 'inversion' : 0.4 , 'scramble' : 0.2 }
    
    strategy_name = np.random.choice(list(strategies.keys()) , p = list(strategies.values()))

    operators = {
        'swap' : SwapMutation(),
        'inversion' : InversionMutation(),
        'scramble' : ScrambleMutation()
    }

    return operators[strategy_name].mutate(chromosome , mutation_rate = 1.0)