"""Minimal official GRPO API call after installing and activating the frontend."""
import numpy as np
import torch
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage

rewards = torch.tensor([[1., 0.], [2., 0.], [3., 0.], [4., 0.]])
mask = torch.ones_like(rewards)
advantages, returns = compute_grpo_outcome_advantage(rewards, mask, np.array([0, 0, 0, 0]))
print(advantages)
