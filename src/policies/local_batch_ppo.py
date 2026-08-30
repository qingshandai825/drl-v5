from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def _mlp(input_size: int, hidden_sizes: list[int], output_size: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_size
    for width in hidden_sizes:
        layers.extend([nn.Linear(previous, width), nn.ReLU()])
        previous = width
    layers.append(nn.Linear(previous, output_size))
    return nn.Sequential(*layers)


class LocalBatchActorCritic(nn.Module):
    """Independent shared-node local Actor and local Critic."""

    def __init__(self, actor_input_size: int, critic_input_size: int,
                 hidden_sizes: list[int]):
        super().__init__()
        self.actor = _mlp(actor_input_size, hidden_sizes, 3)
        self.critic = _mlp(critic_input_size, hidden_sizes, 1)

    def distribution(self, actor_states: torch.Tensor,
                     masks: torch.Tensor) -> Categorical:
        logits = self.actor(actor_states)
        masks = masks.to(dtype=torch.bool, device=logits.device)
        if masks.ndim == 1:
            masks = masks.unsqueeze(0)
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("Local Batch PPO mask has no valid action")
        return Categorical(logits=logits.masked_fill(~masks, -torch.inf))


class LocalObservationEncoder:
    """Flat, physical local state shared by every GPU-ready decision."""

    def __init__(self, config: dict):
        self.config = config
        self.gpu_types = sorted({
            str(node["gpu_type"]) for center in config["topology"]["centers"]
            for node in center["nodes"]
        })
        self.max_slo = max(float(value) for value in config["workload"]["slo_s"].values())
        self.actor_size = 24
        self.critic_context_size = 7
        self.critic_size = self.actor_size + self.critic_context_size

    def encode_actor(self, observation: dict, simulator, node_index: int,
                     episode_horizon_s: float) -> np.ndarray:
        gpu = str(observation["gpu_type"])
        head = observation["fifo_head_type"]
        profile = []
        for task_type in ("resnet", "bert"):
            t1 = float(simulator.base_service_time(task_type, gpu, 1))
            t4 = float(simulator.base_service_time(task_type, gpu, 4))
            profile.extend([t1 / 0.20, t4 / 0.20, (4.0 * t1 - t4) / 0.20])
        values = [
            observation["waiting_resnet_count"] + observation["waiting_bert_count"],
            observation["waiting_resnet_count"], observation["waiting_bert_count"],
        ]
        encoded = [min(float(value) / 32.0, 2.0) for value in values]
        encoded.extend([
            min(float(observation["oldest_resnet_wait"]) / self.max_slo, 3.0),
            min(float(observation["oldest_bert_wait"]) / self.max_slo, 3.0),
            float(np.clip(observation["minimum_resnet_slack"] / self.max_slo, -3.0, 3.0)),
            float(np.clip(observation["minimum_bert_slack"] / self.max_slo, -3.0, 3.0)),
            float(head is None), float(head == "resnet"), float(head == "bert"),
            min(float(observation["fifo_head_wait"]) / self.max_slo, 3.0),
            float(np.clip(observation["fifo_head_slack"] / self.max_slo, -3.0, 3.0)),
            float(observation["resnet_batch_available"]),
            float(observation["bert_batch_available"]),
        ])
        encoded.extend(float(gpu == value) for value in self.gpu_types)
        encoded.extend([
            float(observation["slowdown_factor"]) / 1.5,
            float(np.clip(observation["current_time"] / max(episode_horizon_s, 1e-12), 0.0, 1.5)),
            *profile,
        ])
        result = np.asarray(encoded, dtype=np.float32)
        if len(result) != self.actor_size:
            raise RuntimeError(f"Local actor state width {len(result)} != {self.actor_size}")
        return result

    def encode_critic(self, actor_state: np.ndarray, simulator,
                      scenario: str, arrival_rate: float) -> np.ndarray:
        total_waiting = sum(len(node.queue) for node in simulator.nodes)
        total_backlog = sum(simulator.committed_backlog(i)
                            for i in range(len(simulator.nodes)))
        recent_miss = simulator.deadline_misses / max(len(simulator.tasks), 1)
        context = np.asarray([
            simulator.unfinished_measurement / 100.0,
            total_waiting / 100.0,
            total_backlog / 2.0,
            recent_miss,
            float(scenario == "static"), float(scenario == "combined"),
            float(arrival_rate) / 320.0,
        ], dtype=np.float32)
        return np.concatenate([actor_state, context]).astype(np.float32)


@dataclass
class LocalActionRecord:
    time: float
    node_id: str
    gpu_type: str
    action: int
    action_mask: list[bool]
    probabilities: list[float]
    invalid_action_probability_before_mask: float


class LocalBatchPPOController:
    def __init__(self, config: dict, model: LocalBatchActorCritic,
                 deterministic: bool = False, sampling_seed: int = 0,
                 episode_horizon_s: float = 25.0):
        self.encoder = LocalObservationEncoder(config)
        self.model = model
        self.deterministic = deterministic
        self.episode_horizon_s = float(episode_horizon_s)
        self.generator = torch.Generator().manual_seed(int(sampling_seed))
        self.records: list[LocalActionRecord] = []
        self.decision_trace: list[dict] = []

    def reset(self) -> None:
        self.records = []
        self.decision_trace = []

    def select_action(self, simulator, node_index: int) -> int:
        observation = simulator.local_observation(node_index)
        mask = simulator.local_action_mask(node_index)
        actor_state = self.encoder.encode_actor(
            observation, simulator, node_index, self.episode_horizon_s)
        state = torch.as_tensor(actor_state).unsqueeze(0)
        mask_tensor = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            logits = self.model.actor(state)
            raw = torch.softmax(logits, dim=-1)
            distribution = self.model.distribution(state, mask_tensor)
            probabilities = distribution.probs.squeeze(0)
            if self.deterministic:
                action = int(probabilities.argmax().item())
            else:
                action = int(torch.multinomial(
                    probabilities, 1, generator=self.generator).item())
        invalid_mass = float(raw.squeeze(0)[~torch.as_tensor(mask)].sum().item())
        self.decision_trace.append({"action": action, "candidates": [],
                                    "probabilities": probabilities.tolist()})
        node = simulator.nodes[node_index]
        self.records.append(LocalActionRecord(
            float(simulator.env.now), node.node_id, node.gpu_type, action,
            mask.tolist(), probabilities.tolist(), invalid_mass))
        return simulator._parse_action(action)


def save_local_checkpoint(model: LocalBatchActorCritic, path: str | Path,
                          metadata: dict) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), **metadata}, path)


def load_local_checkpoint(config: dict, path: str | Path) -> LocalBatchActorCritic:
    encoder = LocalObservationEncoder(config)
    model = LocalBatchActorCritic(
        encoder.actor_size, encoder.critic_size, list(config["ppo"]["hidden_sizes"]))
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"] if "model" in payload else payload)
    model.eval()
    return model
