import numpy as np
from src.algorithms.generic_algorithms import GeneticOptimizer, GAConfig

# 1. Setup Dummy Data
num_bins = 20
coords = np.random.rand(num_bins, 2) * 100
dist_matrix = np.zeros((num_bins, num_bins))
for i in range(num_bins):
    for j in range(num_bins):
        dist_matrix[i][j] = np.linalg.norm(coords[i] - coords[j])

# 2. Configure GA
config = GAConfig(
    population_size=50,
    num_generations=100,
    verbose=True
)

# 3. Run Optimizer
optimizer = GeneticOptimizer(config, dist_matrix)
result = optimizer.solve(num_bins)

print("\n✅ Optimization Complete!")
print(f"Best Distance: {result['best_fitness']:.2f}")
print(f"Best Route: {result['best_route']}")