from __future__ import annotations

from pathlib import Path
import torch
from torch import nn

from src.rl.state_encoder import StateEncoder
from .base import Policy


class QNetwork(nn.Module):
    def __init__(self, input_size: int, action_size: int, hidden_sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_size
        for width in hidden_sizes:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, action_size))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DDQNPolicy(Policy):
    name = "ddqn"

    def __init__(self, config: dict, model: QNetwork | None = None, checkpoint: str | Path | None = None):
        self.encoder = StateEncoder(config)
        node_count = sum(len(c["nodes"]) for c in config["topology"]["centers"])
        task_n = len(config["workload"]["task_mix"])
        center_n = len(config["topology"]["centers"])
        gpu_n = len({n["gpu_type"] for c in config["topology"]["centers"] for n in c["nodes"]})
        input_size = task_n + 1 + center_n + node_count * (gpu_n + 4)
        self.model = model or QNetwork(input_size, node_count, list(config["ddqn"]["hidden_sizes"]))
        if checkpoint and Path(checkpoint).exists():
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        self.model.eval()

    def select_node(self, task, simulator) -> int:
        observation = simulator.observe(task)
        state = torch.as_tensor(self.encoder.encode(observation)).unsqueeze(0)
        mask = torch.as_tensor(observation["action_mask"], dtype=torch.bool)
        with torch.no_grad():
            values = self.model(state).squeeze(0)
            values[~mask] = -torch.inf
        return int(values.argmax().item())
