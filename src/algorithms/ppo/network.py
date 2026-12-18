"""

Neural network architectures for Proximal Policy Optimization (PPO) agent.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import List , Tuple , Optional
import numpy as np

def layer_init(layer: nn.Linear , std: float = np.sqrt(2) , bia_const: float = 0.0):
    nn.init.orthogonal_(layer.weight , std)
    nn.init.constant_(layer.bias , bia_const)
    return layer

class Actor(nn.Module):

    # Actor network for PPO

    def __init__(self , state_dim: int , action_dim: int , hidden_dims: List[int] = [256 , 128  , 64]):
        super(Actor , self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(layer_init(nn.Linear(prev_dim , hidden_dim)))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.1))
            prev_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.action_head = layer_init(nn.Linear(prev_dim , action_dim) , std=0.01)

    def forward(self , state: torch.Tensor) -> torch.Tensor:

        features = self.feature_extractor(state)
        action_logits = self.action_head(features)
        return action_logits
    
    def get_action_probs(self , state: torch.Tensor) -> torch.Tensor:

        logits = self.forward(state)
        return F.softmax(logits , dim=-1)
    
    def get_distribution(self , state: torch.Tensor) -> Categorical:

        logits = self.forward(state)
        return Categorical(logits=logits)
    
class Critic(nn.Module):

    #Critic network for PPO

    def __init__(self , state_dim: int , hidden_dims: List[int] = [256 , 128 , 64]):

        super(Critic , self).__init__()

        self.state_dim = state_dim

        layers = []
        prev_dim = state_dim

        for hidden_dim in hidden_dims:
            layers.append(layer_init(nn.Linear(prev_dim , hidden_dim)))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.1))
            prev_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.value_head = layer_init(nn.Linear(prev_dim , 1) , std=1.0)

    def forward(self , state: torch.Tensor) -> torch.Tensor:
        
        features = self.feature_extractor(state)
        state_value = self.value_head(features)
        return state_value
    
class ActorCritic(nn.Module):

    #Combined Actor-Critic network for PPO

    def __init__(self , state_dim : int , action_dim: int , hidden_dims: List[int] = [256  , 128], activation: str = 'tanh' , ortho_init: bool = True ,
                 shared_layers : int = 1):
        
        super(ActorCritic , self).__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.activation_name = activation.lower()

        def get_activation():
            if self.activation_name == 'relu': return nn.ReLU()
            if self.activation_name == 'leaky_relu': return nn.LeakyReLU()
            if self.activation_name == 'elu': return nn.ELU()
            if self.activation_name == 'gelu': return nn.GELU()
            return nn.Tanh()  # Default

        shared = []
        prev_dim = state_dim

        for i , hidden_dim in enumerate(hidden_dims[:shared_layers]):
            shared.append(layer_init(nn.Linear(prev_dim , hidden_dim)))
            shared.append(nn.LayerNorm(hidden_dim))
            shared.append(get_activation())
            prev_dim = hidden_dim

        self.shared_net = nn.Sequential(*shared) if shared else nn.Identity()

        # Actor network
        actor_layers = []
        for hidden_dim in hidden_dims[:shared_layers]:
            actor_layers.append(layer_init(nn.Linear(prev_dim , hidden_dim)))
            actor_layers.append(nn.LayerNorm(hidden_dim))
            actor_layers.append(get_activation())
            prev_dim = hidden_dim

        self.actor_net = nn.Sequential(*actor_layers) if actor_layers else nn.Identity()
        self.action_head = layer_init(nn.Linear(prev_dim if actor_layers else hidden_dims[shared_layers - 1] if shared_layers > 0 else state_dim , action_dim ) , std=0.01)

        # Critic network
        prev_dim = hidden_dims[shared_layers - 1] if shared_layers > 0 else state_dim
        critic_layers = []
        for hidden_dim in hidden_dims[shared_layers:]:
            critic_layers.append(layer_init(nn.Linear(prev_dim , hidden_dim)))
            critic_layers.append(nn.LayerNorm(hidden_dim))
            critic_layers.append(nn.ReLU())
            prev_dim = hidden_dim

        self.critic_net = nn.Sequential(*critic_layers) if critic_layers else nn.Identity()
        self.critic_head = layer_init(nn.Linear(prev_dim if critic_layers else hidden_dims[shared_layers - 1] if shared_layers > 0 else state_dim , 1) , std=1.0)


    def forward(self , state: torch.Tensor) -> Tuple[torch.Tensor , torch.Tensor]:

        shared_features = self.shared_net(state)

        # Actor forward
        actor_features = self.actor_net(shared_features)
        action_logits = self.action_head(actor_features)

        # Critic forward
        critic_features = self.critic_net(shared_features)
        state_value = self.critic_head(critic_features)

        return action_logits , state_value
    
    def get_action_and_value(self , state: torch.Tensor , action: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor , torch.Tensor , torch.Tensor]:

        action_logits , state_value = self.forward(state)
        dist = Categorical(logits=action_logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action , log_prob , state_value.squeeze(-1) , entropy
    
    def get_value(self , state: torch.Tensor) -> torch.Tensor:

        _, state_value = self.forward(state)
        return state_value.squeeze(-1)
    
    def get_action_probs(self , state: torch.Tensor) -> torch.Tensor:

        action_logits , _ = self.forward(state)
        return F.softmax(action_logits , dim=-1)
    
