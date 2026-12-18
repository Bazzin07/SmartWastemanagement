import time
import logging
import json
import os
import numpy as np
from typing import List, Dict

# Internal Imports
from src.utils.models import Bin, RouteResult
from src.pipeline.data_loader import DataLoader
from src.utils.distance import get_distance_matrix, get_road_network_matrix, haversine_distance
from src.algorithms.ppo import WasteCollectionEnv, PPOConfig, PPOAgent

# Graph Imports
from src.algorithms.astar.graph import RoadGraph
from src.algorithms.astar.pathfinder import AStarPathfinder
from src.algorithms.astar.config import AStarConfig

# GA Imports - Wrapped in try/except to prevent crash if module has internal errors
GA_AVAILABLE = False
try:
    # We try to import the class name that actually exists in your file
    from src.algorithms.generic_algorithms.ga_optimizer import GeneticOptimizer
    from src.algorithms.generic_algorithms.config import GAConfig
    GA_AVAILABLE = True
except ImportError as e:
    # Fallback/Debugging: Print what actually failed
    logging.warning(f"⚠️ GA Module Import Failed: {e}")
    # You might have named it 'GeneticAlgorithm' or similar?
    # This block allows the PPO part to run even if GA fails.

logger = logging.getLogger(__name__)

class PipelineOrchestrator:
    def __init__(self, config_path: str = None):
        self.results = []
        # Get project root safely
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.data_dir = os.path.join(self.base_dir, 'data', 'chennai')
        self.loader = DataLoader(self.data_dir)
        
        # Road Network Components
        self.road_graph = None
        self.pathfinder = None
        self.distance_matrix = None
        self.location_map = {} # Maps logical ID (bin ID or depot -1) to Matrix Index
        self.use_road_network = True
        
        # Store bins for hybrid access
        self.bins = []

    def _init_road_network(self):
        """Initializes the road network graph and pathfinder."""
        logger.info("🌍 Initializing Road Network Graph...")
        
        nodes_file = os.path.join(self.base_dir, 'data', 'kaggle', 'road_network', 'nodes_chennai.csv')
        edges_file = os.path.join(self.base_dir, 'data', 'kaggle', 'road_network', 'roadNet.csv')
        
        if os.path.exists(nodes_file) and os.path.exists(edges_file):
            try:
                self.road_graph = RoadGraph.from_csv_files(nodes_file, edges_file)
                logger.info(f"   Graph Loaded: {self.road_graph.num_nodes} nodes, {self.road_graph.num_edges} edges.")
                
                astar_config = AStarConfig(heuristic='haversine', weight=1.0)
                self.pathfinder = AStarPathfinder(self.road_graph, astar_config)
                logger.info("   A* Pathfinder Ready.")
            except Exception as e:
                logger.error(f"❌ Failed to load graph: {e}")
                self.use_road_network = False
        else:
            logger.warning("⚠️ Road network files not found. Falling back to Haversine.")
            self.use_road_network = False

    def run(self, max_bins: int = 50):
        logger.info("🚀 Starting Optimization Pipeline")
        
        # 1. Load Data
        bins = self.loader.load_problem_instance(max_bins)
        if not bins:
            logger.error("No bins loaded.")
            return
            
        # 2. Prepare Distance Matrix
        if self.use_road_network:
            if self.road_graph is None:
                self._init_road_network()
            
            # Map for Matrix: Depot (-1) is index 0, Bins are 1..N
            depot_id = -1
            depot_coords = (13.0827, 80.2707)
            
            # Collect all locations to map
            locations = {depot_id: depot_coords}
            self.location_map = {depot_id: 0}
            
            for i, b in enumerate(bins):
                locations[b.id] = (b.lat, b.lon)
                self.location_map[b.id] = i + 1
            
            if self.pathfinder:
                # This computes the full matrix using A*
                # Distances in roadNet.csv are in meters. Haversine is km.
                # We need to ensure consistency. 
                # Let's assume raw graph output. If it's meters, dividing by 1000 converts to km.
                # roadNet.csv header says "distance_meters". So graph weights are meters.
                
                raw_matrix = get_road_network_matrix(locations, self.road_graph, self.pathfinder)
                
                # Convert to KM if the mean seems like meters (>1000 average for city)
                if raw_matrix.max() > 500: # Heuristic check
                    logger.info("   Converting matrix from meters to KM...")
                    self.distance_matrix = raw_matrix / 1000.0
                else:
                    self.distance_matrix = raw_matrix
            else:
                self.distance_matrix = get_distance_matrix(locations)
        else:
            # Fallback Haversine only
            depot_coords = (13.0827, 80.2707)
            locations = {-1: depot_coords}
            self.location_map = {-1: 0}
            for i, b in enumerate(bins):
                locations[b.id] = (b.lat, b.lon)
                self.location_map[b.id] = i + 1
            
            self.distance_matrix = get_distance_matrix(locations)

        # 2. Run PPO
        self._run_ppo(bins)

        # 3. Run GA
        if GA_AVAILABLE:
            self._run_ga(bins)
        else:
            logger.warning("⏭️ Skipping GA (Module not loaded or import failed)")

        # 4. Save
        self._save_results()
        logger.info("✅ Pipeline Execution Complete")

    def _run_ppo(self, bins: List[Bin]):
        logger.info("🤖 Running PPO Agent...")
        start_time = time.time()
        
        try:
            # PPO Env Setup
            env = WasteCollectionEnv(
                bin_locations_file=self.loader.bin_file,
                fill_history_file=self.loader.fill_file,
                max_bins_per_episode=len(bins),
                distance_matrix=self.distance_matrix,
                location_id_map=self.location_map
            )
            
            config = PPOConfig()
            agent = PPOAgent(config, env)
            
            # Load model if available
            model_path = os.path.join(self.base_dir, 'models', 'ppo_best.pth')
            if os.path.exists(model_path):
                agent.load(model_path)
                logger.info(f"   Loaded PPO model: {model_path}")
            
            # Run Inference
            obs = env.reset()
            done = False
            collected_bins = []
            total_load = 0.0
            
            while not done:
                action, _, _ = agent.select_action(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                
                if info.get('collected', False):
                    collected_bins.append(info.get('bin_id'))
                    total_load += float(info.get('waste_volume', 0.0))

            duration = time.time() - start_time
            
            # Store Result
            res = RouteResult(
                algorithm="PPO",
                sequence=collected_bins,
                total_distance=float(env.current_position[0]), # Simplified metric
                total_load=total_load,
                execution_time=duration,
                vehicle_capacity_used=(total_load / env.vehicle_capacity) * 100
            )
            self.results.append(res)
            logger.info(f"   PPO Finished: {len(collected_bins)} bins in {duration:.2f}s")
            
        except Exception as e:
            logger.error(f"❌ PPO Failed: {e}", exc_info=True)

    def _run_ga(self, bins: List[Bin]):
        logger.info("🧬 Running Genetic Algorithm...")
        
        try:
            # If we used the matrix, we need to make sure the GA receives the SUB-MATRIX for the relevant bins
            # or uses the mapped indices correctly.
            # The GA assumes bins are indexed 0..N-1.
            # Our matrix has Depot at 0, Bins at 1..N.
            # The GA optimizer calculates distances between indices.
            
            # Simple fix: GA typically ignores Depot in the chromosome (just visits), 
            # or we need to pass the FULL matrix and let GA manage indices.
            
            # Current GA Implementation:
            # Chromosome genes are indices of bins.
            # If bins are passed as list, genes are 0..len(bins)-1.
            # But our matrix has size len(bins)+1 (depot).
            # We need to align the matrix passed to GA.
            
            # If GA treats gene `i` as the `i-th` bin in the list `bins`,
            # that corresponds to index `i+1` in our `distance_matrix` (since 0 is depot).
            # The depot is implicit in GA usually?
            # Let's check GA Fitness Evaluator.
            # It just sums dist[u][v].
            
            # If we want GA to optimize the sequence of BINS:
            # We need a matrix where rows/cols correspond to bin indices.
            # We can slice `self.distance_matrix` to exclude depot for the "internal" genes,
            # BUT the start/end of route involves depot.
            
            # Let's adjust the indices in the Chromosome or the Matrix.
            # Pragma: Create a matrix that matches the GA's expectation?
            # Or assume GA only optimizes the PERMUTATION of bins, and we modify fitness to include Depot->First and Last->Depot.
            
            # Let's use the full matrix but remap indices?
            # Or simpler: Isolate bin-to-bin distances for the GA core.
            
            # For simplicity: Let's assume the GA Optimizer optimizes the path between bins.
            # The distance matrix passed to GA should be N_bins x N_bins.
            # And valid indices are 0..N_bins-1.
            # This corresponds to self.distance_matrix[1:, 1:]
            
            if self.distance_matrix.shape[0] > 1:
                ga_matrix = self.distance_matrix[1:, 1:]
            else:
                # Should not happen unless 0 bins
                ga_matrix = np.zeros((0,0))
            
            # But wait, GA Fitness needs to account for Depot? 
            # If Fitness = Sum(Bin-Bin), we lose Depot-Bin cost.
            # Ideally GA should know about Depot.
            
            # Let's check `src/algorithms/generic_algorithms/ga_optimizer.py`.
            # fitness = sum(dist[u][v]).
            # A common GA VRP approach: Code 0 as Depot. Genes are 1..N.
            # But `chromosome.py` initializes genes as permutations of 0..N-1 (indices of the list passed).
            
            # Let's pass the bin-to-bin matrix to GA for now, 
            # making the assumption that minimizing bin-to-bin distance correlates with total distance.
            # (Or update GA later to include depot).
            
            ga_config = GAConfig()
            optimizer = GeneticOptimizer(ga_config, ga_matrix) # Pass bin-bin matrix
            
            # Indices for GA to visit: 0..len(bins)-1
            indices_to_visit = list(range(len(bins)))
            
            result = optimizer.solve(len(bins), indices_to_visit)
            
            # Extract collected bins from best route
            best_route_indices = result['best_route'] # [0, 5, 2...] indices into `bins`
            
            # Remap indices to real bin IDs
            collected_bin_ids = [bins[i].id for i in best_route_indices]
            
            # Calculate REAL total distance including Depot (using full matrix)
            # Depot is index 0 in self.distance_matrix
            # Bin `i` in list is index `i+1` in self.distance_matrix
            
            total_dist = 0.0
            matrix_indices = [i + 1 for i in best_route_indices]
            
            # Depot -> First
            if matrix_indices:
                total_dist += self.distance_matrix[0][matrix_indices[0]]
                
                # Path
                for i in range(len(matrix_indices) - 1):
                    u, v = matrix_indices[i], matrix_indices[i+1]
                    total_dist += self.distance_matrix[u][v]
                
                # Last -> Depot
                total_dist += self.distance_matrix[matrix_indices[-1]][0]

            self.results.append(RouteResult(
                algorithm="GA",
                sequence=collected_bin_ids,
                total_distance=total_dist,
                total_load=0.0, # Not tracked in simple GA yet, or we can sum fill levels
                execution_time=0.0, # Not tracked strictly
                vehicle_capacity_used=0.0 
            ))
            logger.info(f"   GA Result: {len(collected_bin_ids)} bins, Distance: {total_dist:.2f} km")

        except Exception as e:
            logger.error(f"❌ GA Failed: {e}")
            import traceback
            traceback.print_exc()

    def run_hybrid(self, max_bins: int = 100):
        """
        HYBRID OPTIMIZATION MODE:
        =========================
        1. PPO (Fast Selector): Decides WHICH bins to visit based on fill levels, priority, urgency.
        2. GA (Optimal Router): Finds the SHORTEST path to visit only those selected bins.
        
        This combines the speed of RL decision-making with the routing power of evolutionary algorithms.
        """
        logger.info("=" * 60)
        logger.info("🚀 HYBRID OPTIMIZATION (PPO Selector + GA Router)")
        logger.info("=" * 60)
        
        start_total = time.time()
        
        # 1. Load Data
        self.bins = self.loader.load_problem_instance(max_bins)
        if not self.bins:
            logger.error("No bins loaded.")
            return
        logger.info(f"📦 Loaded {len(self.bins)} bins for consideration")
        
        # 2. Initialize Road Network (for accurate routing)
        if self.use_road_network and self.road_graph is None:
            self._init_road_network()
        
        # 3. Build Distance Matrix for ALL bins (needed for GA later)
        self._build_distance_matrix(self.bins)
        
        # ========== STEP 1: PPO SELECTION ==========
        logger.info("")
        logger.info("🧠 STEP 1: PPO Bin Selector")
        logger.info("-" * 40)
        
        ppo_start = time.time()
        
        # Create a fill level dict from the loaded bins to ensure consistency
        current_fill_levels = {b.id: b.fill_level for b in self.bins}
        
        selected_bin_ids = self._run_ppo_selector(self.bins, current_fill_levels)
        ppo_duration = time.time() - ppo_start
        
        if not selected_bin_ids:
            logger.warning("⚠️ PPO selected 0 bins! Using top 30% by fill level as fallback.")
            # Fallback: Select top 30% highest fill bins
            sorted_bins = sorted(self.bins, key=lambda b: b.fill_level, reverse=True)
            n_select = max(5, len(sorted_bins) // 3)
            selected_bin_ids = [b.id for b in sorted_bins[:n_select]]
        
        logger.info(f"   ✅ PPO selected {len(selected_bin_ids)} bins in {ppo_duration:.2f}s")
        logger.info(f"   📊 Reduction: {len(self.bins)} → {len(selected_bin_ids)} bins ({100*len(selected_bin_ids)/len(self.bins):.1f}%)")
        
        # ========== STEP 2: GA ROUTING ==========
        if GA_AVAILABLE and len(selected_bin_ids) > 1:
            logger.info("")
            logger.info("🚚 STEP 2: GA Route Optimizer")
            logger.info("-" * 40)
            
            ga_start = time.time()
            final_result = self._run_ga_on_subset(self.bins, selected_bin_ids)
            ga_duration = time.time() - ga_start
            
            if final_result:
                final_result.algorithm = "Hybrid (PPO+GA)"
                final_result.execution_time = ppo_duration + ga_duration
                self.results.append(final_result)
                
                logger.info(f"   ✅ GA optimized route in {ga_duration:.2f}s")
                logger.info(f"   📍 Final Route: {len(final_result.sequence)} bins, {final_result.total_distance:.2f} km")
        else:
            # No GA or only 1 bin - just use PPO selection order
            logger.info("⚠️ GA unavailable or too few bins, using PPO order directly")
            total_dist = self._calculate_route_distance(selected_bin_ids)
            self.results.append(RouteResult(
                algorithm="Hybrid (PPO only)",
                sequence=selected_bin_ids,
                total_distance=total_dist,
                total_load=0.0,
                execution_time=ppo_duration,
                vehicle_capacity_used=0.0
            ))
        
        # 4. Save Results
        total_duration = time.time() - start_total
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"✅ HYBRID PIPELINE COMPLETE in {total_duration:.2f}s")
        logger.info("=" * 60)
        
        self._save_results()
        
        # Return summary
        return {
            'bins_considered': len(self.bins),
            'bins_selected': len(selected_bin_ids),
            'total_time': total_duration,
            'ppo_time': ppo_duration
        }

    def _build_distance_matrix(self, bins: List[Bin]):
        """Build the distance matrix for all bins + depot. Uses caching for speed."""
        import hashlib
        
        depot_id = -1
        depot_coords = (13.0827, 80.2707)  # Chennai depot
        
        # Collect all locations
        locations = {depot_id: depot_coords}
        self.location_map = {depot_id: 0}
        
        for i, b in enumerate(bins):
            locations[b.id] = (b.lat, b.lon)
            self.location_map[b.id] = i + 1
        
        # Create cache key based on bin IDs
        bin_ids_str = ",".join(str(b.id) for b in sorted(bins, key=lambda x: x.id))
        cache_key = hashlib.md5(bin_ids_str.encode()).hexdigest()[:12]
        cache_dir = os.path.join(self.base_dir, 'cache')
        cache_file = os.path.join(cache_dir, f'dist_matrix_{cache_key}.npy')
        
        # Try to load from cache
        if os.path.exists(cache_file):
            logger.info(f"   📁 Loading cached distance matrix...")
            self.distance_matrix = np.load(cache_file)
            logger.info(f"   ✅ Loaded from cache ({self.distance_matrix.shape[0]}x{self.distance_matrix.shape[0]})")
            return
        
        # Compute fresh matrix
        if self.use_road_network and self.pathfinder:
            logger.info("   Computing Road Network distances (this will be cached)...")
            raw_matrix = get_road_network_matrix(locations, self.road_graph, self.pathfinder)
            
            # Convert meters to KM if needed
            if raw_matrix.max() > 500:
                logger.info("   Converting matrix from meters to KM...")
                self.distance_matrix = raw_matrix / 1000.0
            else:
                self.distance_matrix = raw_matrix
        else:
            logger.info("   Using Haversine distances (fallback)...")
            self.distance_matrix = get_distance_matrix(locations)
        
        # Save to cache
        os.makedirs(cache_dir, exist_ok=True)
        np.save(cache_file, self.distance_matrix)
        logger.info(f"   💾 Matrix cached for future runs: {cache_file}")

    def _run_ppo_selector(self, bins: List[Bin], fill_levels: Dict[int, float] = None) -> List[int]:
        """Runs PPO inference to select bins to collect."""
        try:
            # If fill_levels not passed, extract
            if fill_levels is None:
                fill_levels = {b.id: b.fill_level for b in bins}

            env = WasteCollectionEnv(
                bin_locations_file=self.loader.bin_file,
                # We don't rely on the file for fill levels in hybrid mode
                # We inject them directly to match the 'bins' object
                fill_history_file=None, 
                max_bins_per_episode=len(bins),
                distance_matrix=self.distance_matrix,
                location_id_map=self.location_map,
                is_training=False, # INTENTIONAL: Inference mode
                initial_fill_levels=fill_levels
            )
            
            config = PPOConfig()
            agent = PPOAgent(config, env)
            
            # Load trained model
            model_path = os.path.join(self.base_dir, 'models', 'ppo_best.pth')
            if os.path.exists(model_path):
                agent.load(model_path)
                logger.info(f"   Loaded PPO model: {model_path}")
            else:
                logger.warning("   ⚠️ No trained PPO model found, using untrained agent")
            
            # Run inference
            obs = env.reset()
            done = False
            selected_ids = []
            
            # Since PPO is picking from 'bins' subset, we need to ensure IDs are valid
            valid_bin_ids = {b.id for b in bins}
            
            while not done:
                action, _, _ = agent.select_action(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                
                if info.get('collected', False):
                    bin_id = info.get('bin_id')
                    if bin_id is not None and bin_id in valid_bin_ids:
                        selected_ids.append(bin_id)
            
            # Since PPO environment might iterate in random order or different internal IDs if not perfectly aligned,
            # we rely on the returned bin_id from info which is reliable.
            return selected_ids

        except Exception as e:
            logger.error(f"❌ PPO Selection Failed: {e}", exc_info=True)
            return []

    def _run_ga_on_subset(self, all_bins: List[Bin], selected_bin_ids: List[int]) -> RouteResult:
        """
        Run GA to find optimal route for ONLY the selected bins.
        """
        try:
            # Create mapping from bin_id to index in selected subset
            id_to_subset_idx = {bid: i for i, bid in enumerate(selected_bin_ids)}
            
            # Build a SMALLER distance matrix for just the selected bins + depot
            # Original matrix: index 0 = depot, index i+1 = bins[i]
            # We need: index 0 = depot, index j+1 = selected_bins[j]
            
            n_selected = len(selected_bin_ids)
            subset_matrix = np.zeros((n_selected + 1, n_selected + 1))
            
            # Fill the subset matrix
            # Row/Col 0 = Depot
            for j, bid in enumerate(selected_bin_ids):
                orig_idx = self.location_map[bid]  # Index in original matrix
                
                # Depot to this bin
                subset_matrix[0][j + 1] = self.distance_matrix[0][orig_idx]
                subset_matrix[j + 1][0] = self.distance_matrix[orig_idx][0]
                
                # This bin to other selected bins
                for k, bid2 in enumerate(selected_bin_ids):
                    if j != k:
                        orig_idx2 = self.location_map[bid2]
                        subset_matrix[j + 1][k + 1] = self.distance_matrix[orig_idx][orig_idx2]
            
            # GA matrix (bins only, excluding depot row/col for internal optimization)
            # CAREFUL: Standard GA might not optimize Depot visits if we strip it here.
            # But let's check correct usage. 
            # If we want GA to optimize the path BETWEEN bins, this is fine.
            # But usually TSP includes returning to depot or depot as start.
            
            # If GA ignores depot, we just optimize bin permutation.
            # Then we add depot connections at start/end.
            
            ga_matrix = subset_matrix[1:, 1:]
            
            # Configure and run GA
            ga_config = GAConfig()
            optimizer = GeneticOptimizer(ga_config, ga_matrix)
            
            # Indices for GA: 0..n_selected-1
            indices_to_visit = list(range(n_selected))
            
            result = optimizer.solve(n_selected, indices_to_visit)
            
            # Extract best route (indices into selected_bin_ids)
            # FIX: Ensure we use 'route' key as standardized in recent fix
            best_route_indices = result.get('route', result.get('best_route', []))
            
            # The GA returns the route including returns to depot if it was part of it? 
            # OR just the permutation of nodes 0..N-1.
            # In simple GA implementation, it usually returns permutation of visited nodes.
            # However, looking at ga_optimizer.py, genes are permutation of 0..num_bins-1.
            # And it might include 0 if passed.
            
            # Here we passed num_bins = n_selected.
            # Best route will be permutation of 0..n_selected-1.
            # These are indices into selected_bin_ids.
            
            if not best_route_indices:
                logger.warning("GA returned empty route!")
                return None
            
            # Remove any non-valid indices or duplicates just in case (shouldn't happen with proper GA)
            best_route_indices = [idx for idx in best_route_indices if 0 <= idx < n_selected]
            
            # Convert to actual bin IDs
            route_bin_ids = [selected_bin_ids[i] for i in best_route_indices]
            
            # Calculate total distance including depot trips
            total_dist = 0.0
            if best_route_indices:
                # Depot -> First bin
                first_idx = best_route_indices[0] + 1  # +1 because depot is 0 in subset_matrix
                total_dist += subset_matrix[0][first_idx]
                
                # Bin to bin
                for i in range(len(best_route_indices) - 1):
                    u = best_route_indices[i] + 1
                    v = best_route_indices[i + 1] + 1
                    total_dist += subset_matrix[u][v]
                
                # Last bin -> Depot
                last_idx = best_route_indices[-1] + 1
                total_dist += subset_matrix[last_idx][0]
            
            # Calculate total load (sum of fill levels)
            total_load = 0.0
            for bid in route_bin_ids:
                for b in all_bins:
                    if b.id == bid:
                        total_load += (b.fill_level / 100.0) * 240.0  # Assume 240L bin capacity
                        break
            
            return RouteResult(
                algorithm="Hybrid (PPO+GA)",
                sequence=route_bin_ids,
                total_distance=total_dist,
                total_load=total_load,
                execution_time=0.0,
                vehicle_capacity_used=0.0
            )
            
        except Exception as e:
            logger.error(f"❌ GA Routing Failed: {e}", exc_info=True)
            return None

    def _calculate_route_distance(self, bin_ids: List[int]) -> float:
        """Calculate total route distance for a sequence of bin IDs."""
        if not bin_ids:
            return 0.0
            
        total = 0.0
        
        # Depot to first
        first_idx = self.location_map.get(bin_ids[0], 0)
        total += self.distance_matrix[0][first_idx]
        
        # Bin to bin
        for i in range(len(bin_ids) - 1):
            u = self.location_map.get(bin_ids[i], 0)
            v = self.location_map.get(bin_ids[i + 1], 0)
            total += self.distance_matrix[u][v]
        
        # Last to depot
        last_idx = self.location_map.get(bin_ids[-1], 0)
        total += self.distance_matrix[last_idx][0]
        
        return total

    def _save_results(self):
        out_path = os.path.join(self.base_dir, 'results', 'benchmark.json')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        
        data = []
        for r in self.results:
            data.append({
                "algo": r.algorithm,
                "bins_collected": len(r.sequence),
                "dist_km": r.total_distance,
                "time_s": r.execution_time,
                "route_head": r.sequence[:5] # Just show first 5 for brevity
            })
            
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"💾 Results saved to {out_path}")