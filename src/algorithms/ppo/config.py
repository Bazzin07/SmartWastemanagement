"""
Hyperparameters for Proximal Policy Optimization (PPO) algorithm.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class PPOConfig:
    """Configuration parameters for PPO algorithm."""

    # Learning parameters
    learning_rate: float = 3e-4
    adam_epsilon: float = 1e-5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    
    # Training parameters
    n_epochs: int = 10
    batch_size: int = 64
    buffer_size: int = 2048
    total_timesteps: int = 100000
    max_episodes: int = 1000
    max_steps_per_episode: int = 500

    # Network architecture
    hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    activation: str = 'tanh'  
    ortho_init: bool = True
    shared_layers: int = 1

    # Loss coefficients
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    
    # Advanced options
    normalize_advantage: bool = True
    clip_value_loss: bool = True
    target_kl: Optional[float] = 0.03
    lr_schedule: str = 'constant'  
    
    # Logging
    verbose: int = 1  
    seed: int = 42

    def __post_init__(self):
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must be in (0, 1)")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.lr_schedule not in ['constant', 'linear']:
            raise ValueError("lr_schedule must be 'constant' or 'linear'")