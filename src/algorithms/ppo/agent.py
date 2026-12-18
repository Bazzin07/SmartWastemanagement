import os 
import time 
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import Dict , Optional , Tuple , List , Union
from pathlib import Path
from datetime import datetime

from .config import PPOConfig
from .network import ActorCritic
from .buffer import RolloutBuffer
from .environment import WasteCollectionEnv
from .reward import RewardCalculator
from .state import StateBuilder

class PPOAgent :

    """
    Proximal Policy Optimization (PPO) Agent for waste collection routing optimization.
    """

    def __init__(self, config: PPOConfig , env: WasteCollectionEnv , device: Optional[str] = None , seed : Optional[int] =None):

        self.config = config
        self.env = env
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        if seed is not None:
            self._set_seed(seed)

        self.state_dim = env.state_dim
        self.action_dim = env.action_dim

        # Initialize Policy Network

        self.policy = ActorCritic(
            state_dim=self.state_dim ,
            action_dim=self.action_dim ,
            hidden_dims=config.hidden_dims,
            activation=config.activation,
            ortho_init=config.ortho_init
        ).to(self.device)

        #  Initialize Optimizer

        self.optimizer = optim.Adam(
            self.policy.parameters() ,
            lr = config.learning_rate,
            eps = config.adam_epsilon
        )

        # Learning rate scheduler

        if config.lr_schedule == 'linear':
            self.lr_scheduler = optim.lr_scheduler.LambdaLR(
                self.optimizer ,
                lr_lambda = lambda epoch : 1 - epoch / config.total_timesteps
            )
        else:
            self.lr_scheduler = None

        # Initialize Rollout Buffer

        self.buffer = RolloutBuffer(
            buffer_size= config.buffer_size ,
            state_dim= self.state_dim ,
            gamma= config.gamma ,
            gae_lambda= config.gae_lambda ,
            device= str(self.device)
        )

        # Training State

        self.total_timesteps = 0
        self.num_episodes = 0
        self.training_start_time = None

         # Logging
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.training_stats: List[Dict] = []
        
        # Best model tracking
        self.best_reward = float('-inf')
        self.best_model_path: Optional[str] = None
    
    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(self.env, 'seed'):
            self.env.seed(seed)

    def select_action(self, state: np.ndarray, deterministic: bool = False):

        with torch.no_grad():
            if not isinstance(state, torch.Tensor):
                state = torch.FloatTensor(state)
            state = state.to(self.device)
            if state.dim() == 1:
                state = state.unsqueeze(0)
            logits, value = self.policy(state)
            
            # Extract value as float
            value_float = value.squeeze().item() if value is not None else 0.0

            if deterministic:
                action = torch.argmax(logits, dim=1)
                return action.item(), None, value_float
            
            # Stochastic action
            dist = Categorical(logits=logits)
            
            action = dist.sample()
            log_prob = dist.log_prob(action)
            
            return action.item(), log_prob.item(), value_float

    def predict(self , state: np.ndarray , deterministic: bool = True) -> int:

        action , _, _ = self.select_action(state ,deterministic = deterministic)
        return action
    
    def evaluate_actions(self , states: torch.Tensor , actions: torch.Tensor) -> Tuple[torch.Tensor , torch.Tensor , torch.Tensor]:

        action_logits , state_values = self.policy(states)
        dist = Categorical(logits=action_logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs , state_values.squeeze(-1) , entropy
    
    def compute_ppo_loss(self , state: torch.Tensor , action: torch.Tensor , old_log_prob: torch.Tensor , return_: torch.Tensor , advantage: torch.Tensor) -> Tuple[torch.Tensor , Dict[str , float]]:

        log_prob , state_value , entropy = self.evaluate_actions(state , action)

        ratio = torch.exp(log_prob - old_log_prob)
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio , 1.0 - self.config.clip_epsilon , 1.0 + self.config.clip_epsilon) * advantage

        policy_loss = - torch.min(surr1 , surr2).mean()

        if self.config.value_coef :
            value_pred_clipped = old_log_prob + torch.clamp(state_value - old_log_prob , - self.config.clip_epsilon , self.config.clip_epsilon)
            value_loss1 = (state_value - return_).pow(2)
            value_loss2 = (value_pred_clipped - return_).pow(2)
            value_loss = 0.5 * torch.max(value_loss1 , value_loss2).mean()
        else:
            value_loss = 0.5 * (return_ - state_value).pow(2).mean()

        entropy_loss = - entropy.mean()

        total_loss = policy_loss + self.config.value_coef * value_loss + self.config.entropy_coef * entropy_loss

        with torch.no_grad():
            approx_kl = ((ratio - 1) - torch.log(ratio)).mean().item()
            clip_fraction = (torch.abs(ratio - 1.0) > self.config.clip_epsilon).float().mean().item()
        
        loss_info = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy_loss': entropy_loss.item(),
            'total_loss': total_loss.item(),
            'approx_kl': approx_kl,
            'clip_fraction': clip_fraction
        }
        
        return total_loss, loss_info
    
    def update(self) -> Dict[str , float]:

        # Get data from buffer
        states, actions, old_log_probs, advantages, returns = self.buffer.get(
            normalized_advantages=self.config.normalize_advantage
        )
        
        # Track losses across epochs
        all_losses = {
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'total_loss': [],
            'approx_kl': [],
            'clip_fraction': []
        }
        
        # Perform multiple epochs of updates
        for epoch in range(self.config.n_epochs):
            # Mini-batch updates
            for batch_data in self.buffer.get_batches(
                batch_size=self.config.batch_size,
                normalized_advantages=self.config.normalize_advantage
            ):
                batch_states, batch_actions, batch_old_log_probs, batch_advantages, batch_returns = batch_data
                
                # Compute loss
                loss, loss_info = self.compute_ppo_loss(
                    batch_states,
                    batch_actions,
                    batch_old_log_probs,
                    batch_advantages,
                    batch_returns
                )
                
                # Early stopping based on KL divergence
                if self.config.target_kl is not None:
                    if loss_info['approx_kl'] > 1.5 * self.config.target_kl:
                        if self.config.verbose >= 2:
                            print(f"   Early stopping at epoch {epoch} due to KL divergence")
                        break
                
                # Gradient update
                self.optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                if self.config.max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(
                        self.policy.parameters(), 
                        self.config.max_grad_norm
                    )
                
                self.optimizer.step()
                
                # Record losses
                for key in all_losses:
                    all_losses[key].append(loss_info[key])
            
            # Check for early stopping
            if self.config.target_kl is not None:
                if loss_info['approx_kl'] > 1.5 * self.config.target_kl:
                    break
        
        # Update learning rate
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        
        # Clear buffer for next rollout
        self.buffer.clear()
        
        # Return average losses
        return {key: np.mean(val) for key, val in all_losses.items()}
    
    def collect_roolouts(self) -> Dict[str , float]:

        state = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        
        rollout_rewards = []
        rollout_lengths = []
        
        for step in range(self.config.buffer_size):
            # Select action
            action, log_prob, value = self.select_action(state)
            
            # Take step in environment
            next_state, reward, done, info = self.env.step(action)
            
            # Store transition
            self.buffer.add(
                state=state,
                action=action,
                reward=reward,
                value=value,
                log_prob=log_prob,
                done=done
            )
            
            state = next_state
            episode_reward += reward
            episode_length += 1
            self.total_timesteps += 1
            
            if done:
                # Episode finished
                self.buffer.finish_path(last_value=0.0)
                
                rollout_rewards.append(episode_reward)
                rollout_lengths.append(episode_length)
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                self.num_episodes += 1
                
                # IMPORTANT: Reset agent state if needed? No, just env.
                
                # Check for Best Model here, per episode, instead of only at end of rollout loop
                # This ensures we catch high-reward episodes even inside a batch.
                if self.best_reward == float('-inf') or episode_reward > self.best_reward:
                    self.best_reward = episode_reward
                    # Save immediately if path known?
                    # We need access to save_path here, but it's passed in train().
                    # We can store a temp attribute.
                
                # Reset for new episode
                state = self.env.reset()
                episode_reward = 0.0
                episode_length = 0
        
        # If episode didn't finish, bootstrap value
        if episode_length > 0:
            _, _, last_value = self.select_action(state)
            self.buffer.finish_path(last_value=last_value)

        # Aggregate stats from this rollout
        avg_reward = np.mean(rollout_rewards) if rollout_rewards else 0.0
        max_reward = np.max(rollout_rewards) if rollout_rewards else float('-inf')
        
        return {
            'mean_reward': avg_reward,
            'max_reward': max_reward,
            'mean_length': np.mean(rollout_lengths) if rollout_lengths else 0.0,
            'num_episodes': len(rollout_rewards)
        }
    
    def train(self , total_timesteps: Optional[int] = None , callback: Optional[callable] = None , log_interval: int = 10 , save_interval: int = 100 , save_path: Optional[str] = None) -> Dict[str , List]:

        if total_timesteps is not None:
            total_timesteps = self.config.total_timesteps

        self.training_start_time = time.time()

        if save_path is not None:
            save_path = Path(save_path)
            save_path.mkdir(parents=True, exist_ok=True)
            self.best_model_path = str(save_path / "best_model.pt") # Set default best path

        history = {
            'timesteps': [],
            'episodes': [],
            'mean_reward': [],
            'mean_length': [],
            'policy_loss': [],
            'value_loss': [],
            'entropy_loss': [],
            'approx_kl': []
        }
        
        update_count = 0 
        
        print("🚀 Starting PPO Training")
        print(f"   Total timesteps: {total_timesteps:,}")
        print(f"   Buffer size: {self.config.buffer_size}")
        print(f"   Batch size: {self.config.batch_size}")
        print(f"   N epochs: {self.config.n_epochs}")
        print(f"   Device: {self.device}")

        while self.total_timesteps < total_timesteps:

            rollout_stats = self.collect_roolouts()

            # Update Best Model Logic
            current_mean_reward = rollout_stats['mean_reward']
            
            # If this is determining the best model, we should look at Mean Reward over the batch
            if self.best_reward == float('-inf') or current_mean_reward > self.best_reward:
                self.best_reward = current_mean_reward
                if save_path is not None:
                    self.save(self.best_model_path)
                    if self.config.verbose >= 1:
                        print(f"   🔥 New best model! Reward: {self.best_reward:.2f}")

            update_stats = self.update()
            update_count += 1

            history['timesteps'].append(self.total_timesteps)
            history['episodes'].append(self.num_episodes)
            history['mean_reward'].append(rollout_stats['mean_reward'])
            history['mean_length'].append(rollout_stats['mean_length'])
            history['policy_loss'].append(update_stats['policy_loss'])
            history['value_loss'].append(update_stats['value_loss'])
            history['entropy_loss'].append(update_stats['entropy_loss'])
            history['approx_kl'].append(update_stats['approx_kl'])

            if update_count % log_interval == 0:
                elapsed = time.time() - self.training_start_time
                fps = self.total_timesteps / elapsed

                # Get recent average reward
                recent_rewards = self.episode_rewards[-100:]
                avg_reward = np.mean(recent_rewards) if recent_rewards else 0.0

                print(f"   Timesteps: {self.total_timesteps:,} / {total_timesteps:,}")
                print(f"   Episodes: {self.num_episodes}")
                print(f"   Mean Reward (100 ep): {avg_reward:.2f}")
                print(f"   FPS: {fps:.0f}")
                print(f"   Policy Loss: {update_stats['policy_loss']:.4f}")
                print(f"   Value Loss: {update_stats['value_loss']:.4f}")
                print(f"   Entropy: {-update_stats['entropy_loss']:.4f}")
                print(f"   Approx KL: {update_stats['approx_kl']:.4f}")
                print(f"   Clip Fraction: {update_stats['clip_fraction']:.2%}")

            # Save model
            if save_path is not None and update_count % save_interval == 0:
                self.save(save_path / f"model_update_{update_count}.pt")
                
                # Save best model
                recent_rewards = self.episode_rewards[-100:]
                avg_reward = np.mean(recent_rewards) if recent_rewards else 0.0
                if self.best_reward == float('-inf') or rollout_stats['mean_reward'] > self.best_reward:
                    self.best_reward = rollout_stats['mean_reward']
                    if save_path is not None:
                        self.best_model_path = str(save_path / "best_model.pt")
                        self.save(self.best_model_path)
                        if self.config.verbose >= 1:
                            print(f"   🔥 New best model! Reward: {self.best_reward:.2f}")

            # Callback
            if callback is not None:
                callback({
                    'timesteps': self.total_timesteps,
                    'episodes': self.num_episodes,
                    'update': update_count,
                    **rollout_stats,
                    **update_stats
                })

        if save_path is not None:
            self.save(save_path / "final_model.pt")
            self._save_training_history(history, save_path / "training_history.json")
        
        elapsed = time.time() - self.training_start_time    
        print(f"   Total timesteps: {self.total_timesteps:,}")
        print(f"   Total episodes: {self.num_episodes}")
        print(f"   Total time: {elapsed / 60:.1f} minutes")
        print(f"   Best reward: {self.best_reward:.2f}")

    def evaluate(self , n_episodes:int = 10 , deterministic: bool = True , render: bool = False) -> Dict[str , float]:

        episodes_rewards = []
        episodes_lengths = []

        for ep in range(n_episodes):
            state = self.env.reset()
            done = False
            episode_reward = 0.0
            episode_length = 0

            while not done:
                action = self.predict(state , deterministic=deterministic)
                state , reward , done , info = self.env.step(action)
                episode_reward += reward
                episode_length += 1

                if render:
                    self.env.render()

            episodes_rewards.append(episode_reward)
            episodes_lengths.append(episode_length)

        return {
            'mean_reward': np.mean(episodes_rewards),
            'std_reward': np.std(episodes_rewards),
            'min_reward': np.min(episodes_rewards),
            'max_reward': np.max(episodes_rewards),
            'mean_length': np.mean(episodes_lengths),
            'n_episodes': n_episodes
        }
    
    def save(self , path: str):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config.__dict__,
            'total_timesteps': self.total_timesteps,
            'num_episodes': self.num_episodes,
            'best_reward': self.best_reward,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim
        }
        
        if self.lr_scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.lr_scheduler.state_dict()
        
        torch.save(checkpoint, path)
        
        if self.config.verbose >= 1:
            print(f"Model saved to {path}")

    def load(self , path: str, load_optimizer: bool = True):

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.lr_scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.total_timesteps = checkpoint.get('total_timesteps', 0)
        self.num_episodes = checkpoint.get('num_episodes', 0)
        self.best_reward = checkpoint.get('best_reward', float('-inf'))
        
        if self.config.verbose >= 1:
            print(f"📂 Model loaded from {path}")
            print(f"   Timesteps: {self.total_timesteps:,}")
            print(f"   Episodes: {self.num_episodes}")

    @classmethod
    def load_from_checkpoint(cls , path: str , env: WasteCollectionEnv , device: Optional[str] = None) -> 'PPOAgent':

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        # Reconstruct config
        config = PPOConfig(**checkpoint['config'])
        # Create agent
        agent = cls(config, env, device=device)
        # Load weights
        agent.load(path)
        return agent
    
    def _save_training_history(self, history: Dict, path: str):
        with open(path, 'w') as f:
            json.dump(history, f, indent=2)
    
    def get_action_distribution(self, state: np.ndarray) -> np.ndarray:
        """
        Get full action probability distribution for a state.
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action_probs, _ = self.policy(state_tensor)
            return action_probs.cpu().numpy().flatten()
