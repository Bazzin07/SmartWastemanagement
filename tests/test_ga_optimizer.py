import pytest
import numpy as np
from unittest.mock import MagicMock
from src.algorithms.generic_algorithms.ga_optimizer import GeneticOptimizer
from src.algorithms.generic_algorithms.config import GAConfig
from src.algorithms.generic_algorithms.chromosome import Chromosome

class TestGeneticOptimizer:
    @pytest.fixture
    def mock_dist_matrix(self):
        # 3 locations: 0, 1, 2
        # Distances: all 1.0 except diagonal
        d = np.ones((3, 3))
        np.fill_diagonal(d, 0)
        return d
    
    @pytest.fixture
    def ga_config(self):
        c = GAConfig()
        c.population_size = 10
        c.num_generations = 20
        c.early_stopping_rounds = 5  # Test this
        return c

    def test_optimizer_initialization(self, ga_config, mock_dist_matrix):
        optimizer = GeneticOptimizer(ga_config, mock_dist_matrix)
        assert optimizer.config == ga_config
        assert optimizer.fitness_evaluator is not None

    def test_solve_runs_and_returns_valid_structure(self, ga_config, mock_dist_matrix):
        optimizer = GeneticOptimizer(ga_config, mock_dist_matrix)
        
        # Solving for bin indices [1, 2] (bin ID mapped to index 1 and 2 in matrix)
        result = optimizer.solve(num_bins=2, bins_to_visit=[1, 2])
        
        assert "route" in result
        assert "distance" in result
        assert "generations" in result
        assert "history" in result
        
        # Route should contain the visited bins
        route = result["route"]
        assert 1 in route
        assert 2 in route
        # Route includes depot (0) at start and end, so 2 bins + 2 depots = 4
        assert len(route) >= 2 
        assert route[0] == 0
        assert route[-1] == 0

    def test_early_stopping(self, mock_dist_matrix):
        # Config with very strict early stopping
        config = GAConfig()
        config.population_size = 6
        config.num_generations = 100
        config.early_stopping_rounds = 2 
        
        # Mock fitness to be constant so it never improves, triggering early stop
        # But we need to run real code. GA stochasticity might find optimum immediately 
        # for trivial problem, then plateau.
        
        optimizer = GeneticOptimizer(config, mock_dist_matrix)
        
        result = optimizer.solve(num_bins=2, bins_to_visit=[1, 2])
        
        # If it ran full 100 gens, early stopping failed (or it kept improving, which is unlikely for size 2 problem)
        assert result["generations"] < 100
