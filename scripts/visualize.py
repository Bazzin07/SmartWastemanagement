#!/usr/bin/env python3
"""
Visualization Dashboard for Smart Waste Management

Generates interactive visualizations for:
- Route comparisons (PPO vs GA)
- Performance metrics
- Convergence analysis
"""

import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class Dashboard:
    """Visualization dashboard for waste management results."""
    
    def __init__(self, output_dir: str = None):
        self.project_root = project_root
        
        if output_dir is None:
            self.output_dir = self.project_root / 'outputs' / 'dashboard'
        else:
            self.output_dir = Path(output_dir)
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        
    def load_benchmark_results(self, benchmark_path: str = None) -> List[Dict]:
        """Load benchmark results from JSON."""
        if benchmark_path is None:
            benchmark_path = self.project_root / 'results' / 'benchmark.json'
        
        with open(benchmark_path, 'r') as f:
            return json.load(f)
    
    def load_ga_history(self, history_path: str = None) -> Optional[List[float]]:
        """Load GA convergence history if available."""
        if history_path is None:
            history_path = self.project_root / 'results' / 'ga_history.json'
        
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                return json.load(f)
        return None
    
    def load_ppo_history(self, history_path: str = None) -> Optional[Dict]:
        """Load PPO training history if available."""
        if history_path is None:
            history_path = self.project_root / 'models' / 'ppo' / 'training_history.json'
        
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                return json.load(f)
        return None
    
    def plot_algorithm_comparison(self, results: List[Dict], save: bool = True) -> plt.Figure:
        """
        Create bar chart comparing algorithms.
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Algorithm Comparison: PPO vs Genetic Algorithm', fontsize=14, fontweight='bold')
        
        algos = [r['algo'] for r in results]
        colors = ['#3498db', '#e74c3c']
        
        # Distance comparison
        distances = [r.get('dist_km', 0) for r in results]
        axes[0].bar(algos, distances, color=colors, edgecolor='black', linewidth=1.2)
        axes[0].set_ylabel('Distance (km)', fontsize=11)
        axes[0].set_title('Total Route Distance', fontsize=12)
        for i, v in enumerate(distances):
            axes[0].text(i, v + 0.5, f'{v:.1f}', ha='center', fontweight='bold')
        
        # Bins collected comparison
        bins_collected = [r.get('bins_collected', 0) for r in results]
        axes[1].bar(algos, bins_collected, color=colors, edgecolor='black', linewidth=1.2)
        axes[1].set_ylabel('Number of Bins', fontsize=11)
        axes[1].set_title('Bins Collected', fontsize=12)
        for i, v in enumerate(bins_collected):
            axes[1].text(i, v + 0.5, f'{v}', ha='center', fontweight='bold')
        
        # Execution time comparison
        times = [r.get('time_s', 0) for r in results]
        axes[2].bar(algos, times, color=colors, edgecolor='black', linewidth=1.2)
        axes[2].set_ylabel('Time (seconds)', fontsize=11)
        axes[2].set_title('Execution Time', fontsize=12)
        for i, v in enumerate(times):
            axes[2].text(i, v + 0.1, f'{v:.1f}s', ha='center', fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / 'algorithm_comparison.png'
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"📊 Saved: {filepath}")
        
        return fig
    
    def plot_ga_convergence(self, history: List[float], save: bool = True) -> plt.Figure:
        """
        Plot GA fitness convergence over generations.
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        generations = range(len(history))
        
        ax.plot(generations, history, 'b-', linewidth=2, label='Best Fitness')
        ax.fill_between(generations, history, alpha=0.3)
        
        # Mark improvement points
        improvements = [0]
        for i in range(1, len(history)):
            if history[i] < history[i-1]:
                improvements.append(i)
        
        ax.scatter([improvements[-1]], [history[improvements[-1]]], 
                   color='green', s=100, zorder=5, label=f'Final: {history[-1]:.2f}')
        
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Best Distance (km)', fontsize=12)
        ax.set_title('Genetic Algorithm Convergence', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        # Add annotations
        ax.annotate(f'Start: {history[0]:.1f}', 
                    xy=(0, history[0]), 
                    xytext=(len(history)*0.1, history[0]*1.05),
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=10)
        
        improvement_pct = (history[0] - history[-1]) / history[0] * 100
        ax.text(0.02, 0.02, f'Improvement: {improvement_pct:.1f}%', 
                transform=ax.transAxes, fontsize=11, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / 'ga_convergence.png'
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"📊 Saved: {filepath}")
        
        return fig
    
    def plot_ppo_training(self, history: Dict, save: bool = True) -> plt.Figure:
        """
        Plot PPO training metrics over time.
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('PPO Training Progress', fontsize=14, fontweight='bold')
        
        timesteps = history.get('timesteps', [])
        
        # Reward curve
        rewards = history.get('mean_reward', [])
        if rewards:
            axes[0, 0].plot(timesteps, rewards, 'b-', linewidth=1.5)
            # Rolling average
            window = min(20, len(rewards)//5) if len(rewards) > 5 else 1
            if window > 1:
                rolling = np.convolve(rewards, np.ones(window)/window, mode='valid')
                axes[0, 0].plot(timesteps[window-1:], rolling, 'r-', linewidth=2, label=f'{window}-step avg')
                axes[0, 0].legend()
        axes[0, 0].set_xlabel('Timesteps')
        axes[0, 0].set_ylabel('Mean Reward')
        axes[0, 0].set_title('Episode Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Policy loss
        policy_loss = history.get('policy_loss', [])
        if policy_loss:
            axes[0, 1].plot(timesteps, policy_loss, 'g-', linewidth=1.5)
        axes[0, 1].set_xlabel('Timesteps')
        axes[0, 1].set_ylabel('Policy Loss')
        axes[0, 1].set_title('Policy Loss')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Value loss
        value_loss = history.get('value_loss', [])
        if value_loss:
            axes[1, 0].plot(timesteps, value_loss, 'm-', linewidth=1.5)
        axes[1, 0].set_xlabel('Timesteps')
        axes[1, 0].set_ylabel('Value Loss')
        axes[1, 0].set_title('Value Loss')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Episode length
        lengths = history.get('mean_length', [])
        if lengths:
            axes[1, 1].plot(timesteps, lengths, 'c-', linewidth=1.5)
        axes[1, 1].set_xlabel('Timesteps')
        axes[1, 1].set_ylabel('Episode Length')
        axes[1, 1].set_title('Mean Episode Length')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / 'ppo_training.png'
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"📊 Saved: {filepath}")
        
        return fig
    
    def plot_route_map(self, route: List[int], bin_locations: Dict[int, Tuple[float, float]], save: bool = True) -> plt.Figure:
        """
        Plot route on a map using Folium for interactivity, and fallback to Matplotlib for static image.
        """
        # --- 1. Static Plot (Matplotlib) ---
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Extract coordinates
        lats = []
        lons = []
        valid_route = []
        
        for bid in route:
            if bid in bin_locations:
                lats.append(bin_locations[bid][0])
                lons.append(bin_locations[bid][1])
                valid_route.append(bid)
            elif bid == 0 or bid == -1: # Handle depot ID variants
                # Check for standard depot ID or use a default if known
                # Assuming depot might be mapped to ID 0 or -1 in bin_locations
                if bid in bin_locations:
                   lats.append(bin_locations[bid][0])
                   lons.append(bin_locations[bid][1])
                   valid_route.append(bid)

        if not lats:
            print("⚠️ No valid coordinates for route visualization")
            return fig
        
        # Plot bins
        ax.scatter(lons, lats, c='blue', s=50, alpha=0.6, label='Bins')
        
        # Plot route
        ax.plot(lons, lats, 'r-', linewidth=1.5, alpha=0.7, label='Route')
        
        # Mark start/end
        ax.scatter([lons[0]], [lats[0]], c='green', s=200, marker='*', label='Start', zorder=5)
        ax.scatter([lons[-1]], [lats[-1]], c='red', s=200, marker='s', label='End', zorder=5)
        
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.set_title(f'Optimized Collection Route ({len(valid_route)} stops)', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / 'route_map_static.png'
            fig.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"📊 Saved Static Map: {filepath}")

        # --- 2. Interactive Plot (Folium) ---
        try:
            import folium
            
            # Center map on the first point (usually Depot)
            m = folium.Map(location=[lats[0], lons[0]], zoom_start=13)
            
            # Add route line
            route_coords = list(zip(lats, lons))
            folium.PolyLine(route_coords, weight=5, color='red', opacity=0.8).add_to(m)
            
            # Add markers
            for i, (lat, lon, bid) in enumerate(zip(lats, lons, valid_route)):
                popup_text = f"Stop {i+1}: Bin {bid}"
                icon_color = 'blue'
                icon_type = 'info-sign'
                
                if i == 0:
                    popup_text = "START (Depot)"
                    icon_color = 'green'
                    icon_type = 'play'
                elif i == len(lats) - 1:
                    popup_text = "END (Depot)"
                    icon_color = 'red'
                    icon_type = 'stop'
                
                folium.Marker(
                    [lat, lon],
                    popup=popup_text,
                    icon=folium.Icon(color=icon_color, icon=icon_type)
                ).add_to(m)
                
            if save:
                html_path = self.output_dir / 'route_map_interactive.html'
                m.save(str(html_path))
                print(f"🗺️  Saved Interactive Map: {html_path}")
                
        except ImportError:
            print("⚠️ Folium not installed. Skipping interactive map generation.")
            print("   (Run `pip install folium` to enable this feature)")
        except Exception as e:
             print(f"⚠️ Failed to generate interactive map: {e}")

        return fig
    
    def generate_summary_report(self, results: List[Dict]) -> str:
        """
        Generate a text summary report.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        report = f"""
================================================================================
           SMART WASTE MANAGEMENT - OPTIMIZATION REPORT
================================================================================
Generated: {timestamp}

ALGORITHM COMPARISON
--------------------
"""
        for r in results:
            report += f"""
{r['algo']} Algorithm:
  - Bins Collected:    {r.get('bins_collected', 'N/A')}
  - Total Distance:    {r.get('dist_km', 'N/A'):.2f} km
  - Execution Time:    {r.get('time_s', 'N/A'):.2f} seconds
"""
        
        # Find winner
        if len(results) >= 2:
            ppo = next((r for r in results if r['algo'] == 'PPO'), None)
            ga = next((r for r in results if r['algo'] == 'GA'), None)
            
            if ppo and ga:
                report += f"""
WINNER ANALYSIS
---------------
"""
                if ga.get('bins_collected', 0) > ppo.get('bins_collected', 0):
                    report += f"  🏆 GA collected more bins: {ga['bins_collected']} vs {ppo['bins_collected']}\n"
                elif ppo.get('bins_collected', 0) > ga.get('bins_collected', 0):
                    report += f"  🏆 PPO collected more bins: {ppo['bins_collected']} vs {ga['bins_collected']}\n"
                
                if ga.get('time_s', float('inf')) < ppo.get('time_s', float('inf')):
                    report += f"  ⚡ GA was faster: {ga['time_s']:.2f}s vs {ppo['time_s']:.2f}s\n"
                else:
                    report += f"  ⚡ PPO was faster: {ppo['time_s']:.2f}s vs {ga['time_s']:.2f}s\n"
        
        report += f"""
================================================================================
                           END OF REPORT
================================================================================
"""
        
        # Save report
        report_path = self.output_dir / 'optimization_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"📝 Saved: {report_path}")
        
        return report
    
    def generate_all(self):
        """Generate all visualizations."""
        print("=" * 60)
        print("📊 Generating Dashboard Visualizations")
        print("=" * 60)
        
        # Load data
        try:
            results = self.load_benchmark_results()
            print(f"✅ Loaded benchmark results: {len(results)} algorithms")
        except Exception as e:
            print(f"⚠️ Could not load benchmark results: {e}")
            results = []
        
        ga_history = self.load_ga_history()
        ppo_history = self.load_ppo_history()
        
        # Generate plots
        if results:
            self.plot_algorithm_comparison(results)
            self.generate_summary_report(results)
        
        if ga_history:
            self.plot_ga_convergence(ga_history)
            print(f"✅ GA history: {len(ga_history)} generations")
        else:
            print("⚠️ No GA history found")
        
        if ppo_history:
            self.plot_ppo_training(ppo_history)
            print(f"✅ PPO history loaded")
        else:
            print("⚠️ No PPO training history found")
        
        print("\n" + "=" * 60)
        print(f"✅ Dashboard saved to: {self.output_dir}")
        print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate visualization dashboard")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--benchmark", type=str, default=None, help="Path to benchmark.json")
    
    args = parser.parse_args()
    
    dashboard = Dashboard(output_dir=args.output)
    dashboard.generate_all()
