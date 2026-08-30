from __future__ import annotations

import torch

from src.policies.ppo import NodeWiseActorCritic
from .ppo_dynamic_trainer import DynamicPPOTrainer
from .ppo_trainer import PPOTrainer


class _NodeWiseInitializeMixin:
    def _initialize(self) -> None:
        node_count = sum(len(center["nodes"])
                         for center in self.config["topology"]["centers"])
        task_count = len(self.config["workload"]["task_mix"])
        center_count = len(self.config["topology"]["centers"])
        gpu_count = len({
            node["gpu_type"] for center in self.config["topology"]["centers"]
            for node in center["nodes"]
        })
        input_size = task_count + 1 + center_count + node_count * (gpu_count + 4)
        self.model = NodeWiseActorCritic(
            self.config, input_size, node_count,
            list(self.params["hidden_sizes"]))
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(self.params["learning_rate"]))


class NodeWisePPOTrainer(_NodeWiseInitializeMixin, PPOTrainer):
    """Unchanged PPO training with only the Actor representation replaced."""


class NodeWiseDynamicPPOTrainer(_NodeWiseInitializeMixin, DynamicPPOTrainer):
    """Unchanged mixed dynamic PPO training with the node-wise Actor."""
