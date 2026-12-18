"""

Defining reward signals for training PPO agent

"""

import numpy as np
from typing import Dict , Optional
from dataclasses import dataclass

from .state import EnvironmentState

@dataclass
class RewardConfig :
    # Configuration for reward components

    # Reduced distance penalty since GA handles fine-grained routing. 
    # We still keep it to discourage selecting far-flung bins that waste time.
    distance_penalty: float = -0.05  
    
    # Increased collection reward to encourage picking up trash
    collection_reward: float = 20.0
    
    # Stronger urgency bonus: (fill/100) * priority * multiplier
    urgency_bonus_multiplier: float = 5.0
    
    time_penalty: float = -0.05
    capacity_violation_penalty: float = -50.0
    
    # Penalize skipping valid bins
    skip_penalty: float = -10.0
    
    completion_bonus: float = 100.0
    efficiency_bonus: float = 50.0  


class RewardCalculator :

    def __init__(self , config: Optional[RewardConfig] = None):
        self.config = config or RewardConfig()
        self.total_rewards = 0.0
        self.episode_rewards = []

    def calculate_reward(self ,
                         action: int,
                         distance_traveled: float,
                         bin_fill_level: float,
                         bin_priority: float,
                         time_elapsed: float,
                         current_load: float,
                         vehicle_capacity: float,
                         bins_remaining: int,
                         is_done: bool) -> float:
        reward = 0.0

        reward += self.config.distance_penalty * distance_traveled
        reward += self.config.time_penalty * (time_elapsed/60.0)

        if action == 1: #Collect bin

            reward += self.config.collection_reward

            urgency_factor = (bin_fill_level / 100.0) * bin_priority
            reward += self.config.collection_reward * urgency_factor * self.config.urgency_bonus_multiplier


            if bin_fill_level > 80:
                reward += 5.0
            
            if current_load > vehicle_capacity:
                reward += self.config.capacity_violation_penalty

        else:
            reward += self.config.skip_penalty

            if bin_priority > 0.7 or bin_fill_level > 85:
                reward += self.config.skip_penalty * 2

        if is_done and bins_remaining == 0:
            reward += self.config.completion_bonus

            if time_elapsed < 360:
                reward += self.config.efficiency_bonus

        self.total_rewards += reward
        return reward
    
    def calculate_step_reward(self,
                              prev_state: 'EnvironmentState',
                              action: int,
                              next_state: 'EnvironmentState',
                              info: Dict) -> float:
        
        return self.calculate_reward(
            action=action,
            distance_traveled=info.get('distance_traveled', 0),
            bin_fill_level=info.get('bin_fill_level', 50),
            bin_priority=info.get('bin_priority', 0.5),
            time_elapsed=next_state.vehicle.time_elapsed,
            current_load=next_state.vehicle.current_load,
            vehicle_capacity=next_state.vehicle.capacity,
            bins_remaining=next_state.bins_remaining,
            is_done=info.get('done', False)
        )
    
    def reset(self):
        if self.total_rewards != 0.0:
            self.episode_rewards.append(self.total_rewards)
        self.total_rewards = 0.0

    def get_stats(self) -> Dict:
        if not self.episode_rewards:
            return{'mean' : 0 , 'std' : 0 , ' max' : 0 , 'min' : 0}
        
        return {
            'mean': np.mean(self.episode_rewards),
            'std': np.std(self.episode_rewards),
            'max': np.max(self.episode_rewards),
            'min': np.min(self.episode_rewards),
            'episodes': len(self.episode_rewards)
        }