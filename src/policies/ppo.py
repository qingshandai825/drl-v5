from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from src.rl.state_encoder import StateEncoder
from .base import Policy


def _mlp(input_size: int, hidden_sizes: list[int], output_size: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_size
    for width in hidden_sizes:
        layers.extend([nn.Linear(previous, width), nn.ReLU()])
        previous = width
    layers.append(nn.Linear(previous, output_size))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Minimal independent actor and critic MLPs over the existing global state."""

    def __init__(self, input_size: int, action_size: int, hidden_sizes: list[int]):
        super().__init__()
        self.actor = _mlp(input_size, hidden_sizes, action_size)
        self.critic = _mlp(input_size, hidden_sizes, 1)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(states), self.critic(states).squeeze(-1)

    def distribution(self, states: torch.Tensor, action_masks: torch.Tensor) -> Categorical:
        logits = self.actor(states)
        masks = action_masks.to(dtype=torch.bool, device=logits.device)
        if masks.ndim == 1:
            masks = masks.unsqueeze(0)
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("PPO action mask has no valid node")
        return Categorical(logits=logits.masked_fill(~masks, -torch.inf))


class SharedNodeWiseActor(nn.Module):
    """Shared encoder/scorer over node-local views of the unchanged global state."""

    def __init__(self, config: dict, hidden_sizes: list[int]):
        super().__init__()
        self.task_width = len(config["workload"]["task_mix"]) + 1
        self.center_count = len(config["topology"]["centers"])
        self.gpu_count = len({
            str(node["gpu_type"]) for center in config["topology"]["centers"]
            for node in center["nodes"]
        })
        centers = [str(center["center_id"]) for center in config["topology"]["centers"]]
        center_ids = [
            str(center["center_id"]) for center in config["topology"]["centers"]
            for _ in center["nodes"]
        ]
        self.node_count = len(center_ids)
        self.register_buffer("node_center_indices", torch.as_tensor(
            [centers.index(center) for center in center_ids], dtype=torch.long))
        node_input_size = self.task_width + self.gpu_count + 5
        self.shared_encoder = nn.Sequential(
            _mlp(node_input_size, hidden_sizes[:-1], hidden_sizes[-1]),
            nn.ReLU())
        self.shared_scorer = nn.Linear(hidden_sizes[-1], 1)

    def node_inputs(self, states: torch.Tensor) -> torch.Tensor:
        task = states[:, :self.task_width]
        delays = states[:, self.task_width:self.task_width + self.center_count]
        start = self.task_width + self.center_count
        stride = self.gpu_count + 4
        nodes = states[:, start:].reshape(-1, self.node_count, stride)
        task = task.unsqueeze(1).expand(-1, self.node_count, -1)
        gpu = nodes[:, :, :self.gpu_count]
        slowdown = nodes[:, :, self.gpu_count:self.gpu_count + 1]
        queue = nodes[:, :, self.gpu_count + 1:self.gpu_count + 2]
        backlog = nodes[:, :, self.gpu_count + 2:self.gpu_count + 3]
        busy = nodes[:, :, self.gpu_count + 3:self.gpu_count + 4]
        delay = delays[:, self.node_center_indices].unsqueeze(-1)
        return torch.cat([task, gpu, backlog, slowdown, queue, busy, delay], dim=-1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.shared_scorer(
            self.shared_encoder(self.node_inputs(states))).squeeze(-1)


class NodeWiseActorCritic(nn.Module):
    """Node-wise Actor with the unchanged flat Critic."""

    def __init__(self, config: dict, input_size: int, action_size: int,
                 hidden_sizes: list[int]):
        super().__init__()
        self.actor = SharedNodeWiseActor(config, hidden_sizes)
        self.critic = _mlp(input_size, hidden_sizes, 1)

    def forward(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(states), self.critic(states).squeeze(-1)

    def distribution(self, states: torch.Tensor,
                     action_masks: torch.Tensor) -> Categorical:
        logits = self.actor(states)
        masks = action_masks.to(dtype=torch.bool, device=logits.device)
        if masks.ndim == 1:
            masks = masks.unsqueeze(0)
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("PPO action mask has no valid node")
        return Categorical(logits=logits.masked_fill(~masks, -torch.inf))


class PPOPolicy(Policy):
    name = "ppo"

    def __init__(self, config: dict, model: ActorCritic | None = None,
                 checkpoint: str | Path | None = None, deterministic: bool = True):
        self.encoder = StateEncoder(config)
        node_count = sum(len(c["nodes"]) for c in config["topology"]["centers"])
        task_n = len(config["workload"]["task_mix"])
        center_n = len(config["topology"]["centers"])
        gpu_n = len({n["gpu_type"] for c in config["topology"]["centers"] for n in c["nodes"]})
        input_size = task_n + 1 + center_n + node_count * (gpu_n + 4)
        self.model = model or ActorCritic(input_size, node_count,
                                          list(config["ppo"]["hidden_sizes"]))
        if checkpoint and Path(checkpoint).exists():
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        self.deterministic = deterministic
        self.entropies: list[float] = []
        self.model.eval()

    def reset(self) -> None:
        self.entropies = []

    @property
    def mean_policy_entropy(self) -> float:
        return float(np.mean(self.entropies)) if self.entropies else 0.0

    def select_node(self, task, simulator) -> int:
        observation = simulator.observe(task)
        state = torch.as_tensor(self.encoder.encode(observation), dtype=torch.float32).unsqueeze(0)
        mask = torch.as_tensor(observation["action_mask"], dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            distribution = self.model.distribution(state, mask)
            self.entropies.append(float(distribution.entropy().item()))
            if self.deterministic:
                action = distribution.logits.argmax(dim=-1)
            else:
                action = distribution.sample()
        return int(action.item())
