#!/usr/bin/env python3
"""
PPO Training Script for Smart Waste Collection

This script trains the PPO agent on the waste collection environment
and saves the best model for inference in the main pipeline.
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.algorithms.ppo import WasteCollectionEnv, PPOConfig, PPOAgent


def train_ppo(
    total_timesteps: int = 50000,
    max_bins: int = 100,
    save_dir: str = None,
    verbose: int = 1
):
    """
    Train PPO agent for waste collection.
    
    Args:
        total_timesteps: Total training steps
        max_bins: Maximum bins per episode
        save_dir: Directory to save models
        verbose: Verbosity level (0=silent, 1=normal, 2=detailed)
    """
    
    # Setup paths
    base_dir = project_root
    data_dir = base_dir / 'data' / 'chennai'
    
    if save_dir is None:
        save_dir = base_dir / 'models' / 'ppo'
    else:
        save_dir = Path(save_dir)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("🚀 PPO Training for Smart Waste Collection")
    print("=" * 60)
    print(f"📁 Data directory: {data_dir}")
    print(f"💾 Save directory: {save_dir}")
    print(f"🎯 Total timesteps: {total_timesteps:,}")
    print(f"📦 Max bins per episode: {max_bins}")
    print("=" * 60)
    
    # Create Environment
    print("\n📦 Creating environment...")
    env = WasteCollectionEnv(
        bin_locations_file=str(data_dir / 'bin_locations_chennai.csv'),
        fill_history_file=str(data_dir / 'bin_fill_history_chennai.csv'),
        max_bins_per_episode=max_bins,
        vehicle_capacity=5000.0,
        max_time_minutes=480.0,
        seed=42,
        is_training=True  # ENABLE TRAINING MODE (Randomized Fill Levels)
    )
    print(f"   ✅ Environment created")
    print(f"   State dim: {env.state_dim}")
    print(f"   Action dim: {env.action_dim}")
    print(f"   Total bins: {len(env.bin_locations)}")
    
    # Create Config
    config = PPOConfig(
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        n_epochs=10,
        batch_size=64,
        buffer_size=2048,
        total_timesteps=total_timesteps,
        hidden_dims=[256, 128],
        entropy_coef=0.01,
        value_coef=0.5,
        max_grad_norm=0.5,
        normalize_advantage=True,
        verbose=verbose,
        seed=42
    )
    
    # Create Agent
    print("\n🤖 Creating PPO Agent...")
    agent = PPOAgent(config, env, seed=42)
    print(f"   ✅ Agent created on device: {agent.device}")
    
    # Training
    print("\n🏋️ Starting Training...")
    start_time = time.time()
    
    try:
        history = agent.train(
            total_timesteps=total_timesteps,
            log_interval=5,
            save_interval=20,
            save_path=str(save_dir)
        )
        
        training_time = time.time() - start_time
        
        print("\n" + "=" * 60)
        print("✅ Training Complete!")
        print("=" * 60)
        print(f"⏱️  Total time: {training_time / 60:.1f} minutes")
        print(f"📊 Total episodes: {agent.num_episodes}")
        print(f"📈 Final reward (100 ep avg): {agent.best_reward:.2f}")
        print(f"💾 Best model saved to: {agent.best_model_path}")
        
        # Copy best model to standard location
        import shutil
        best_model_dest = base_dir / 'models' / 'ppo_best.pth'
        if agent.best_model_path and os.path.exists(agent.best_model_path):
            shutil.copy(agent.best_model_path, best_model_dest)
            print(f"📋 Model copied to: {best_model_dest}")
        
        return history
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        # Save current model
        interrupt_path = save_dir / 'interrupted_model.pt'
        agent.save(str(interrupt_path))
        print(f"💾 Model saved to: {interrupt_path}")
        return None


def evaluate_agent(model_path: str, num_episodes: int = 10):
    """Evaluate a trained agent."""
    
    base_dir = project_root
    data_dir = base_dir / 'data' / 'chennai'
    
    print("\n📊 Evaluating trained agent...")
    print(f"   Model: {model_path}")
    
    # Create Environment
    print("\n📦 Creating evaluation environment...")
    env = WasteCollectionEnv(
        bin_locations_file=str(data_dir / 'bin_locations_chennai.csv'),
        fill_history_file=str(data_dir / 'bin_fill_history_chennai.csv'),
        max_bins_per_episode=100,
        seed=123,  # Different seed for evaluation
        is_training=True # Enable randomization for robust evaluation!
    )
    
    # Create Agent and Load Model
    config = PPOConfig()
    agent = PPOAgent(config, env)
    agent.load(model_path)
    
    # Run evaluation episodes
    rewards = []
    bins_collected = []
    
    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        episode_bins = 0
        
        while not done:
            action = agent.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            if info.get('collected', False):
                episode_bins += 1
        
        rewards.append(episode_reward)
        bins_collected.append(episode_bins)
        print(f"   Episode {ep+1}: Reward = {episode_reward:.2f}, Bins = {episode_bins}")
    
    print(f"\n📈 Evaluation Results ({num_episodes} episodes):")
    print(f"   Mean Reward: {sum(rewards)/len(rewards):.2f}")
    print(f"   Mean Bins Collected: {sum(bins_collected)/len(bins_collected):.1f}")
    
    return rewards, bins_collected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO Agent for Waste Collection")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--max-bins", type=int, default=100, help="Max bins per episode")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save models")
    parser.add_argument("--evaluate", type=str, default=None, help="Path to model to evaluate")
    parser.add_argument("--verbose", type=int, default=1, help="Verbosity level (0-2)")
    
    args = parser.parse_args()
    
    if args.evaluate:
        evaluate_agent(args.evaluate, num_episodes=10)
    else:
        train_ppo(
            total_timesteps=args.timesteps,
            max_bins=args.max_bins,
            save_dir=args.save_dir,
            verbose=args.verbose
        )
