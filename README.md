# Smart Waste Management

Smart Waste Management is a Python prototype for planning waste collection routes in Chennai. It uses bin fill levels and priority to decide which bins to collect, then searches for a short route through those stops.

1. **Bin selection.** A Proximal Policy Optimization (PPO) policy chooses which bins to collect in a simulated waste collection environment.
2. **Route optimization.** A genetic algorithm (GA) searches for a short visit order for the selected bins. The pipeline can use A* to estimate distances from a road graph and falls back to straight-line distances when the graph is unavailable.

## Recorded results

| Metric | Recorded value |
| --- | ---: |
| Collection stops reported by the hybrid benchmark | 10 |
| Estimated route distance, including the return to the depot | 133.26 km |
| PPO selection and GA routing time combined | 0.87 s |
| PPO training timesteps | 51,200 |
| PPO training episodes | 5,007 |
| Mean PPO training reward, first to final rollout | 222.41 → 376.77 |
| Best GA objective, first to final logged generation | 607.09 → 187.38 |

The timing covers selection and routing in one saved benchmark run. It excludes data loading, distance-matrix preparation, and model training. The saved route preview repeats a bin ID, so the stop count is a count of route entries. The reward and objective values come from the saved PPO and GA histories. The GA objective decreased by 69.1% over 1,000 logged generations.

## Run locally

Install the Python dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

Supply `data/chennai/bin_locations_chennai.csv` with `bin_id`, `latitude`, and `longitude` columns. The loader also accepts `priority` and `bin_type`. To supply fill levels, add `data/chennai/bin_fill_history_chennai.csv` with `bin_id` and `fill_percentage` columns. To enable road-network routing, provide `nodes_chennai.csv` and `roadNet.csv` under `data/kaggle/road_network/`. The repository ships source code and tests. Obtain input data and generate a model checkpoint locally.

```sh
python scripts/train_ppo.py --timesteps 50000
cp models/ppo/best_model.pt models/ppo_best.pth
python src/main.py
python scripts/visualize.py --benchmark results/benchmark.json --output outputs/dashboard
```

## Author

[Ayush Gourav](https://github.com/Bazzin07)
