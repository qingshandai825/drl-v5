from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.core.queue_control import ACTION_TASK_TYPE, LocalBatchAction
from src.policies.local_batch_ppo import LocalBatchActorCritic, LocalObservationEncoder


BATCH_ACTIONS = (LocalBatchAction.RESNET_BATCH, LocalBatchAction.BERT_BATCH)
RISK_FEATURE_NAMES = tuple(
    f"{task_type}_{name}"
    for task_type in ("resnet", "bert")
    for name in (
        "has_bypass", "bypass_count", "min_bypassed_slack",
        "oldest_bypassed_wait", "batch_service_time",
        "batch_compute_saving", "min_post_action_slack",
        "bypass_deadline_risk_count"))


def _selected_indices(queue, task_type: str, batch_size: int) -> list[int]:
    return [index for index, task in enumerate(queue)
            if task.task_type == task_type][:batch_size]


def candidate_risk(simulator, node_index: int,
                   action: LocalBatchAction) -> dict:
    """Observable action-specific bypass risk in raw physical units."""
    node = simulator.nodes[node_index]
    queue = list(node.queue)
    task_type = ACTION_TASK_TYPE[action]
    indices = _selected_indices(queue, task_type, simulator.max_batch_size)
    physically_valid = len(indices) == simulator.max_batch_size
    t1 = float(simulator.base_service_time(task_type, node.gpu_type, 1))
    t4 = float(simulator.base_service_time(
        task_type, node.gpu_type, simulator.max_batch_size))
    slowdown = float(node.slowdown_factor(simulator.env.now))
    service = t4 * slowdown
    saving = (simulator.max_batch_size * t1 - t4) * slowdown
    bypassed = []
    if physically_valid:
        selected = set(indices)
        bypassed = [task for index, task in enumerate(queue[:indices[-1] + 1])
                    if index not in selected]
    now = float(simulator.env.now)
    slacks = [float(task.arrival_time + task.slo_s - now) for task in bypassed]
    waits = [max(0.0, now - float(
        task.queue_enter_time if task.queue_enter_time is not None
        else task.node_arrival_time if task.node_arrival_time is not None else now))
        for task in bypassed]
    post_slacks = [slack - service for slack in slacks]
    return {
        "action": int(action), "task_type": task_type,
        "physically_valid": physically_valid,
        "has_bypass": bool(bypassed), "bypass_count": len(bypassed),
        "min_bypassed_slack": min(slacks) if slacks else None,
        "oldest_bypassed_wait": max(waits) if waits else 0.0,
        "batch_service_time": service,
        "batch_compute_saving": saving,
        "min_post_action_slack": min(post_slacks) if post_slacks else None,
        "bypass_deadline_risk_count": sum(value <= 0.0 for value in post_slacks),
        "selected_task_ids": [queue[index].task_id for index in indices],
        "bypassed_task_ids": [task.task_id for task in bypassed],
    }


def _action_signature(simulator, node_index: int,
                      action: LocalBatchAction) -> tuple:
    node = simulator.nodes[node_index]
    queue = list(node.queue)
    if action == LocalBatchAction.FIFO_HEAD:
        prefix = queue[:simulator.max_batch_size]
        if len(prefix) == simulator.max_batch_size and len({
                task.task_type for task in prefix}) == 1:
            selected = prefix
        else:
            selected = queue[:1]
    else:
        task_type = ACTION_TASK_TYPE[action]
        selected = [task for task in queue if task.task_type == task_type][
            :simulator.max_batch_size]
    selected_ids = tuple(task.task_id for task in selected)
    selected_identity = {id(task) for task in selected}
    queue_after = tuple(task.task_id for task in queue
                        if id(task) not in selected_identity)
    service = 0.0 if not selected else float(simulator.base_service_time(
        selected[0].task_type, node.gpu_type, len(selected))
        * node.slowdown_factor(simulator.env.now))
    return selected_ids, len(selected), service, queue_after


def canonical_action_mask(simulator, node_index: int) -> tuple[np.ndarray, dict]:
    """Remove physically valid actions that are identical to FIFO in this state."""
    physical = simulator.local_action_mask(node_index).copy()
    canonical = physical.copy()
    duplicate_actions = []
    if physical[LocalBatchAction.FIFO_HEAD]:
        fifo = _action_signature(simulator, node_index, LocalBatchAction.FIFO_HEAD)
        for action in BATCH_ACTIONS:
            if physical[action] and _action_signature(simulator, node_index, action) == fifo:
                canonical[action] = False
                duplicate_actions.append(action.name)
    return canonical, {
        "physical_action_mask": physical.tolist(),
        "canonical_action_mask": canonical.tolist(),
        "semantically_duplicate_actions": duplicate_actions,
        "semantically_duplicate_action_event": bool(duplicate_actions),
        "canonical_valid_action_count": int(canonical.sum()),
    }


class SafetyAwareLocalObservationEncoder:
    """Previous local state plus two explicit observable candidate-risk blocks."""

    TIME_CLIP = 3.0
    COUNT_SCALE = 8.0

    def __init__(self, config: dict):
        self.base = LocalObservationEncoder(config)
        self.max_slo = self.base.max_slo
        self.actor_size = self.base.actor_size + len(RISK_FEATURE_NAMES)
        self.critic_context_size = self.base.critic_context_size
        self.critic_size = self.actor_size + self.critic_context_size

    def risk_values(self, simulator, node_index: int) -> tuple[np.ndarray, dict]:
        values, raw = [], {}
        for action in BATCH_ACTIONS:
            candidate = candidate_risk(simulator, node_index, action)
            raw[candidate["task_type"]] = candidate
            # +TIME_CLIP is the documented safe sentinel for no bypass.
            min_slack = (self.TIME_CLIP * self.max_slo
                         if candidate["min_bypassed_slack"] is None
                         else candidate["min_bypassed_slack"])
            post_slack = (self.TIME_CLIP * self.max_slo
                          if candidate["min_post_action_slack"] is None
                          else candidate["min_post_action_slack"])
            values.extend([
                float(candidate["has_bypass"]),
                min(candidate["bypass_count"] / self.COUNT_SCALE, 2.0),
                float(np.clip(min_slack / self.max_slo,
                              -self.TIME_CLIP, self.TIME_CLIP)),
                float(np.clip(candidate["oldest_bypassed_wait"] / self.max_slo,
                              0.0, self.TIME_CLIP)),
                float(np.clip(candidate["batch_service_time"] / self.max_slo,
                              0.0, self.TIME_CLIP)),
                float(np.clip(candidate["batch_compute_saving"] / self.max_slo,
                              -self.TIME_CLIP, self.TIME_CLIP)),
                float(np.clip(post_slack / self.max_slo,
                              -self.TIME_CLIP, self.TIME_CLIP)),
                min(candidate["bypass_deadline_risk_count"] / self.COUNT_SCALE, 2.0),
            ])
        return np.asarray(values, dtype=np.float32), raw

    def encode_actor(self, observation: dict, simulator, node_index: int,
                     episode_horizon_s: float) -> tuple[np.ndarray, dict]:
        base = self.base.encode_actor(
            observation, simulator, node_index, episode_horizon_s)
        risk, raw = self.risk_values(simulator, node_index)
        return np.concatenate([base, risk]).astype(np.float32), raw

    def encode_critic(self, actor_state: np.ndarray, simulator,
                      scenario: str, arrival_rate: float) -> np.ndarray:
        # Reuse only the frozen seven-dimensional system context, not the old actor state.
        base_actor = actor_state[:self.base.actor_size]
        old = self.base.encode_critic(base_actor, simulator, scenario, arrival_rate)
        return np.concatenate([actor_state, old[self.base.actor_size:]]).astype(np.float32)


@dataclass
class SafetyActionRecord:
    time: float
    event_sequence: int
    node_id: str
    gpu_type: str
    action: int
    physical_action_mask: list[bool]
    canonical_action_mask: list[bool]
    probabilities: list[float]
    invalid_action_probability_before_mask: float | None
    true_decision: bool
    semantically_duplicate_action_event: bool
    risks: dict


class SafetyAwareLocalBatchPPOController:
    def __init__(self, config: dict, model: LocalBatchActorCritic,
                 deterministic: bool = False, sampling_seed: int = 0,
                 episode_horizon_s: float = 25.0):
        self.encoder = SafetyAwareLocalObservationEncoder(config)
        self.model = model
        self.deterministic = deterministic
        self.episode_horizon_s = float(episode_horizon_s)
        self.generator = torch.Generator().manual_seed(int(sampling_seed))
        self.records: list[SafetyActionRecord] = []
        self.decision_trace: list[dict] = []
        self.total_gpu_ready_events = 0
        self.forced_single_action_events = 0
        self.semantically_duplicate_action_events = 0
        self.true_local_ppo_decision_events = 0

    def reset(self) -> None:
        self.records = []; self.decision_trace = []
        self.total_gpu_ready_events = 0
        self.forced_single_action_events = 0
        self.semantically_duplicate_action_events = 0
        self.true_local_ppo_decision_events = 0

    def select_action(self, simulator, node_index: int):
        self.total_gpu_ready_events += 1
        canonical, info = canonical_action_mask(simulator, node_index)
        self.semantically_duplicate_action_events += int(
            info["semantically_duplicate_action_event"])
        observation = simulator.local_observation(node_index)
        actor_state, risks = self.encoder.encode_actor(
            observation, simulator, node_index, self.episode_horizon_s)
        true_decision = int(canonical.sum()) >= 2
        if not true_decision:
            self.forced_single_action_events += 1
            action = int(np.flatnonzero(canonical)[0])
            probabilities = canonical.astype(float)
            invalid_mass = None
        else:
            self.true_local_ppo_decision_events += 1
            state = torch.as_tensor(actor_state).unsqueeze(0)
            mask = torch.as_tensor(canonical, dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                logits = self.model.actor(state)
                raw = torch.softmax(logits, dim=-1).squeeze(0)
                distribution = self.model.distribution(state, mask)
                probability_tensor = distribution.probs.squeeze(0)
                action = (int(probability_tensor.argmax().item()) if self.deterministic else
                          int(torch.multinomial(probability_tensor, 1,
                                              generator=self.generator).item()))
            probabilities = probability_tensor.numpy()
            invalid_mass = float(raw[~torch.as_tensor(canonical)].sum().item())
        node = simulator.nodes[node_index]
        record = SafetyActionRecord(
            float(simulator.env.now), self.total_gpu_ready_events - 1,
            node.node_id, node.gpu_type, action,
            info["physical_action_mask"], info["canonical_action_mask"],
            probabilities.tolist(), invalid_mass, true_decision,
            info["semantically_duplicate_action_event"], risks)
        self.records.append(record)
        self.decision_trace.append({"action": action, "candidates": [],
                                    "probabilities": probabilities.tolist(),
                                    "true_decision": true_decision})
        return simulator._parse_action(action)


def create_safety_model(config: dict) -> LocalBatchActorCritic:
    encoder = SafetyAwareLocalObservationEncoder(config)
    return LocalBatchActorCritic(
        encoder.actor_size, encoder.critic_size, list(config["ppo"]["hidden_sizes"]))


def load_safety_checkpoint(config: dict, path: str | Path) -> LocalBatchActorCritic:
    model = create_safety_model(config)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"] if "model" in payload else payload)
    model.eval()
    return model
