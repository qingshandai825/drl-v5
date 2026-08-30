from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .base import Policy


NODE_FEATURE_NAMES = (
    "task_resnet", "task_bert", "task_slo", "gpu_A100", "gpu_T4",
    "network_delay", "slowdown", "waiting_queue", "committed_backlog",
    "busy", "remaining_service", "waiting_resnet", "waiting_bert",
    "resnet_batch_available", "bert_batch_available", "same_type_waiting",
    "same_type_inflight", "post_dispatch_same_type",
    "batch_completion_fraction", "t1", "t4", "t4_per_task",
    "batch_compute_saving", "adjusted_t1", "adjusted_t4",
    "estimated_network_time", "estimated_queue_time",
    "estimated_service_time", "estimated_fifo_completion_slack",
    "estimated_batch_completion_slack",
)
FIDX = {name: index for index, name in enumerate(NODE_FEATURE_NAMES)}
GLOBAL_FEATURE_NAMES = (
    "total_unfinished", "total_waiting", "total_committed_backlog",
    "busy_fraction", "max_network_delay", "max_slowdown", "progress",
)


@dataclass
class EncodedGlobalState:
    node_features: np.ndarray
    critic_features: np.ndarray
    action_mask: np.ndarray
    raw_nodes: list[dict]


class GlobalBatchAwareEncoder:
    """Current-state-only node representation for global routing."""

    def __init__(self, config: dict):
        self.config = config
        self.batch_size = int(config["batch"]["max_batch_size"])
        scales = config["ddqn"]["state_normalization"]
        self.network_scale = float(scales["network_delay_scale_s"])
        self.queue_scale = float(scales["queue_depth_scale"])
        self.backlog_scale = float(scales["committed_backlog_scale_s"])
        self.max_slo = max(map(float, config["workload"]["slo_s"].values()))
        self.normal_slowdown = float(config["compute_dynamics"]["normal_factor"])
        self.busy_slowdown = float(config["compute_dynamics"]["busy_factor"])
        self.node_count = sum(len(c["nodes"]) for c in config["topology"]["centers"])

    @staticmethod
    def _soft(value: float, scale: float) -> float:
        value = max(0.0, float(value))
        return value / (value + max(float(scale), 1e-12))

    @staticmethod
    def _clip(value: float, scale: float) -> float:
        return float(np.clip(float(value) / max(float(scale), 1e-12), 0.0, 1.0))

    def _slack(self, value: float, slo: float) -> float:
        return float(np.clip(0.5 + 0.5 * value / max(slo, 1e-12), 0.0, 1.0))

    @property
    def node_feature_size(self) -> int:
        return len(NODE_FEATURE_NAMES)

    @property
    def critic_feature_size(self) -> int:
        return self.node_count * self.node_feature_size + len(GLOBAL_FEATURE_NAMES)

    def encode(self, simulator, task, horizon_s: float | None = None) -> EncodedGlobalState:
        now = float(simulator.env.now)
        task_one_hot = [float(task.task_type == "resnet"),
                        float(task.task_type == "bert")]
        raw_nodes, rows = [], []
        total_waiting = sum(node.queue_depth for node in simulator.nodes)
        total_backlog = sum(simulator.committed_backlog(i)
                            for i in range(len(simulator.nodes)))
        delays, slowdowns = [], []
        counters_current = all(
            sum(node.in_flight_task_type_counts.values()) == node.in_flight_count
            for node in simulator.nodes)
        fallback_inflight = Counter() if counters_current else Counter(
            (existing.assigned_node_id, existing.task_type)
            for existing in simulator.tasks
            if existing.assigned_node_id is not None
            and existing.node_arrival_time is None)
        for index, node in enumerate(simulator.nodes):
            counts = Counter(item.task_type for item in node.queue)
            same_waiting = int(counts[task.task_type])
            same_inflight = (node.same_type_in_flight_count(task.task_type)
                if counters_current else int(fallback_inflight[(node.node_id, task.task_type)]))
            post_same = same_waiting + same_inflight + 1
            network = float(simulator.centers[node.center_id].current_network_delay(now))
            slowdown = float(node.slowdown_factor(now))
            backlog = float(simulator.committed_backlog(index))
            remaining = (max(0.0, float(node.current_finish_estimate) - now)
                         if node.current_finish_estimate is not None else 0.0)
            t1 = float(simulator.base_service_time(task.task_type, node.gpu_type, 1))
            t4 = float(simulator.base_service_time(
                task.task_type, node.gpu_type, self.batch_size))
            saving = max(0.0, self.batch_size * t1 - t4)
            adjusted_t1, adjusted_t4 = t1 * slowdown, t4 * slowdown
            batch_fraction = min(float(post_same) / self.batch_size, 1.0)
            fifo_completion = network + backlog + adjusted_t1
            batch_service = adjusted_t4 if post_same >= self.batch_size else adjusted_t1
            batch_completion = network + backlog + batch_service
            fifo_slack = float(task.slo_s) - fifo_completion
            batch_slack = float(task.slo_s) - batch_completion
            raw = {
                "node_index": index, "node_id": node.node_id,
                "center_id": node.center_id, "gpu_type": node.gpu_type,
                "network_delay": network, "slowdown_factor": slowdown,
                "waiting_queue_length": node.queue_depth,
                "committed_backlog": backlog, "busy": bool(node.busy),
                "remaining_service": remaining,
                "waiting_resnet_count": int(counts["resnet"]),
                "waiting_bert_count": int(counts["bert"]),
                "resnet_batch_available": int(counts["resnet"] >= self.batch_size),
                "bert_batch_available": int(counts["bert"] >= self.batch_size),
                "same_type_waiting_count": same_waiting,
                "same_type_inflight_count": same_inflight,
                "post_dispatch_same_type_count": post_same,
                "batch_completion_fraction": batch_fraction,
                "t1": t1, "t4": t4, "t4_per_task": t4 / self.batch_size,
                "batch_compute_saving": saving,
                "adjusted_t1": adjusted_t1, "adjusted_t4": adjusted_t4,
                "estimated_fifo_completion_slack": fifo_slack,
                "estimated_batch_completion_slack": batch_slack,
            }
            raw_nodes.append(raw); delays.append(network); slowdowns.append(slowdown)
            span = max(self.busy_slowdown - self.normal_slowdown, 1e-12)
            rows.append(task_one_hot + [self._clip(task.slo_s, self.max_slo),
                float(node.gpu_type == "A100"), float(node.gpu_type == "T4"),
                self._clip(network, self.network_scale),
                float(np.clip((slowdown - self.normal_slowdown) / span, 0.0, 1.0)),
                self._soft(node.queue_depth, self.queue_scale),
                self._soft(backlog, self.backlog_scale), float(node.busy),
                self._clip(remaining, self.max_slo),
                self._soft(counts["resnet"], self.batch_size),
                self._soft(counts["bert"], self.batch_size),
                float(counts["resnet"] >= self.batch_size),
                float(counts["bert"] >= self.batch_size),
                self._soft(same_waiting, self.batch_size),
                self._soft(same_inflight, self.batch_size),
                self._soft(post_same, self.batch_size), batch_fraction,
                self._clip(t1, self.max_slo), self._clip(t4, self.max_slo),
                self._clip(t4 / self.batch_size, self.max_slo),
                self._clip(saving, self.max_slo),
                self._clip(adjusted_t1, self.max_slo),
                self._clip(adjusted_t4, self.max_slo),
                self._clip(network, self.max_slo),
                self._soft(backlog, self.backlog_scale),
                self._clip(adjusted_t1, self.max_slo),
                self._slack(fifo_slack, float(task.slo_s)),
                self._slack(batch_slack, float(task.slo_s))])
        node_features = np.asarray(rows, dtype=np.float32)
        progress = 0.0 if not horizon_s else np.clip(now / max(horizon_s, 1e-12), 0.0, 1.0)
        global_features = np.asarray([
            self._soft(simulator.active_tasks, 20.0),
            self._soft(total_waiting, 20.0), self._soft(total_backlog, 1.0),
            np.mean([node.busy for node in simulator.nodes]),
            self._clip(max(delays), self.network_scale),
            np.clip((max(slowdowns) - self.normal_slowdown)
                    / max(self.busy_slowdown - self.normal_slowdown, 1e-12), 0.0, 1.0),
            progress], dtype=np.float32)
        critic = np.concatenate([node_features.reshape(-1), global_features])
        mask = np.asarray(simulator.valid_node_mask(task), dtype=bool)
        if node_features.shape != (self.node_count, self.node_feature_size):
            raise ValueError(f"Invalid node feature shape {node_features.shape}")
        if critic.shape != (self.critic_feature_size,) or not np.isfinite(critic).all():
            raise ValueError("Invalid critic feature vector")
        return EncodedGlobalState(node_features, critic, mask, raw_nodes)


def _mlp(input_size: int, hidden_sizes: list[int], output_size: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_size
    for width in hidden_sizes:
        layers.extend((nn.Linear(previous, width), nn.ReLU()))
        previous = width
    layers.append(nn.Linear(previous, output_size))
    return nn.Sequential(*layers)


class GlobalBatchAwareActorCritic(nn.Module):
    def __init__(self, node_feature_size: int, critic_feature_size: int,
                 hidden_sizes: list[int]):
        super().__init__()
        self.node_encoder = _mlp(node_feature_size, hidden_sizes[:-1], hidden_sizes[-1])
        self.node_scorer = nn.Linear(hidden_sizes[-1], 1)
        self.critic = _mlp(critic_feature_size, hidden_sizes, 1)

    def logits(self, node_features: torch.Tensor) -> torch.Tensor:
        return self.node_scorer(self.node_encoder(node_features)).squeeze(-1)

    def distribution(self, node_features: torch.Tensor,
                     action_masks: torch.Tensor) -> Categorical:
        logits = self.logits(node_features)
        masks = action_masks.to(dtype=torch.bool, device=logits.device)
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("Global action mask has no valid node")
        return Categorical(logits=logits.masked_fill(~masks, -torch.inf))

    def value(self, critic_features: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_features).squeeze(-1)


class GlobalBatchAwarePPOPolicy(Policy):
    name = "global_ppo_safe_reorder"

    def __init__(self, config: dict, model: GlobalBatchAwareActorCritic | None = None,
                 checkpoint: str | Path | None = None, deterministic: bool = False,
                 sampling_seed: int = 0, horizon_s: float | None = None):
        self.encoder = GlobalBatchAwareEncoder(config)
        self.model = model or GlobalBatchAwareActorCritic(
            self.encoder.node_feature_size, self.encoder.critic_feature_size,
            list(config["ppo"]["hidden_sizes"]))
        if checkpoint is not None:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        self.deterministic = deterministic
        self.sampling_seed = int(sampling_seed)
        self.horizon_s = horizon_s
        self.generator = torch.Generator(device="cpu").manual_seed(self.sampling_seed)
        self.records: list[dict] = []
        self.model.eval()

    def reset(self) -> None:
        self.records = []
        self.generator.manual_seed(self.sampling_seed)

    def select_node(self, task, simulator) -> int:
        encoded = self.encoder.encode(simulator, task, self.horizon_s)
        nodes = torch.as_tensor(encoded.node_features).unsqueeze(0)
        mask = torch.as_tensor(encoded.action_mask).unsqueeze(0)
        with torch.no_grad():
            distribution = self.model.distribution(nodes, mask)
            probabilities = distribution.probs.squeeze(0)
            action = (int(probabilities.argmax().item()) if self.deterministic else
                      int(torch.multinomial(probabilities, 1,
                                            generator=self.generator).item()))
        self.records.append({"time": float(simulator.env.now), "task_id": task.task_id,
            "task_type": task.task_type, "measurement_eligible": task.measurement_eligible,
            "chosen_node_index": action, "policy_entropy": float(distribution.entropy().item()),
            "probabilities": probabilities.cpu().numpy(), "raw_nodes": encoded.raw_nodes})
        return action
