import torch
import numpy as np
from typing import Generator , Optional , Tuple

class RolloutBuffer:
    """
    A buffer to store rollouts for reinforcement learning.
    """

    def __init__(self , buffer_size: int , state_dim: int , gamma: float = 0.89 , gae_lambda: float = 0.95 ,device: str= 'cpu'):

        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.gamma = gamma 
        self.gae_lambda = gae_lambda
        self.device = device

        self.ptr = 0
        self.path_start_idx = 0
        self.full = False

        self.states = np.zeros((buffer_size , state_dim) , dtype=np.float32)
        self.actions = np.zeros(buffer_size , dtype=np.int64)
        self.rewards = np.zeros(buffer_size , dtype=np.float32)
        self.values = np.zeros(buffer_size , dtype=np.float32)
        self.log_probs = np.zeros(buffer_size , dtype=np.float32)
        self.dones = np.zeros(buffer_size , dtype=np.float32)

        self.advantages = np.zeros(buffer_size , dtype=np.float32)
        self.returns = np.zeros(buffer_size , dtype=np.float32)

    def add(self , state: np.ndarray , action: int , reward: float , value: float , log_prob: float , done: bool):
            self.states[self.ptr] = state
            self.actions[self.ptr] = action
            self.rewards[self.ptr] = reward
            self.values[self.ptr] = value
            self.log_probs[self.ptr] = log_prob
            self.dones[self.ptr] = float(done)

            self.ptr += 1
            if self.ptr >= self.buffer_size:
                self.full = True

    def finish_path(self , last_value: float = 0.0):

            path_slice = slice(self.path_start_idx , self.ptr)
            rewards = np.append(self.rewards[path_slice] , last_value)
            values = np.append(self.values[path_slice] , last_value)

            deltas = rewards[:-1] + self.gamma * values[1:] - values[:-1]
            advantages = self._discount_cumsum(deltas , self.gamma * self.gae_lambda)

            returns = advantages + values[:-1]

            self.advantages[path_slice] = advantages
            self.returns[path_slice] = returns

            self.path_start_idx = self.ptr

    def _discount_cumsum(self , x: np.ndarray , discount: float) -> np.ndarray:
            """
            Compute discounted cumulative sums of vectors.
            """
            result = np.zeros_like(x)
            running_sum = 0.0
            for t in reversed(range(len(x))):
                running_sum = x[t] + discount * running_sum
                result[t] = running_sum
            return result
        
    def get(self , normalized_advantages: bool = True) -> Tuple[torch.Tensor , ...]:

            size = self.ptr if not self.full else self.buffer_size

            advantages = self.advantages[:size]
            if normalized_advantages:
                advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            return (
            torch.tensor(self.states[:size], dtype=torch.float32, device=self.device),
            torch.tensor(self.actions[:size], dtype=torch.long, device=self.device),
            torch.tensor(self.log_probs[:size], dtype=torch.float32, device=self.device),
            torch.tensor(advantages, dtype=torch.float32, device=self.device),
            torch.tensor(self.returns[:size], dtype=torch.float32, device=self.device),
        )

    def get_batches(self , batch_size: int , normalized_advantages: bool = True) -> Generator[Tuple[torch.Tensor , ...] , None , None]:

            size = self.ptr if not self.full else self.buffer_size
            indices = np.random.permutation(size)

            advantages = self.advantages[:size].copy()
            if normalized_advantages:
                advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            for start in range(0 , size , batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]

                yield (
                    torch.tensor(self.states[batch_indices], dtype=torch.float32, device=self.device),
                    torch.tensor(self.actions[batch_indices], dtype=torch.long, device=self.device),
                    torch.tensor(self.log_probs[batch_indices], dtype=torch.float32, device=self.device),
                    torch.tensor(advantages[batch_indices], dtype=torch.float32, device=self.device),
                    torch.tensor(self.returns[batch_indices], dtype=torch.float32, device=self.device),
                )
        
    def clear(self):
            self.ptr = 0
            self.path_start_idx = 0
            self.full = False

    def __len__(self) -> int:
            return self.ptr if not self.full else self.buffer_size
        

