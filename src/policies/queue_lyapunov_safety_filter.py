from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

import numpy as np

from .base import Policy

if TYPE_CHECKING:  # pragma: no cover - type hints only
    from src.core.simulator import Simulator
    from src.core.task import Task


MODES = ("off", "observe", "enforce")

# Default reference for the "any node over threshold" reporting when the
# max_normalized_backlog threshold is disabled. One SLO-window of committed
# drain time is the natural "definitely cannot meet SLO" boundary.
DEFAULT_OVER_THRESHOLD_REFERENCE = 1.0


@dataclass
class SafetyFilterConfig:
    """Thresholds for the inference-time queue/Lyapunov safety filter.

    All thresholds are passed in by the caller (CLI/config); none are hard-coded
    into the filter. A threshold of ``None`` disables that check.

    ``max_normalized_backlog``: reject a node whose ``committed_backlog / slo_s``
        reaches this value (SLO-windows of committed drain time).
    ``max_delta_L``: reject a node whose one-step Lyapunov drift reaches this
        value. ``delta_L(a) = nb_a * (t1_a/slo) + 0.5*(t1_a/slo)**2``.
    ``min_slo_slack``: reject a node whose predicted FIFO completion slack
        ``slo - (network + backlog + t1)`` falls below this value.
    """

    mode: str = "enforce"
    max_normalized_backlog: Optional[float] = 1.0
    max_delta_L: Optional[float] = None
    min_slo_slack: Optional[float] = None

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        for name in ("max_normalized_backlog", "max_delta_L", "min_slo_slack"):
            value = getattr(self, name)
            if value is not None and float(value) < 0.0:
                raise ValueError(f"{name} must be >= 0 or None, got {value!r}")

    @classmethod
    def from_dict(cls, values: dict) -> "SafetyFilterConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in values.items() if k in known})


@dataclass
class NodeRisk:
    """Per-candidate risk quantities. Pure read-only snapshot, never mutated."""

    node_index: int
    node_id: str
    center_id: str
    gpu_type: str
    network_delay: float
    committed_backlog: float
    service_time: float
    effective_capacity: float
    normalized_backlog: float
    fifo_completion_slack: float
    delta_L: float
    greedy_cost: float
    ppo_probability: float
    safe: bool


@dataclass
class SafetyDecision:
    decision_id: int
    time: float
    task_id: str
    task_type: str
    measurement_eligible: bool
    ppo_action: int
    executed_action: int
    intervened: bool
    reason: str
    L_before: float
    L_after: float
    delta_L_chosen: float
    any_node_over_threshold: bool
    risks: list[NodeRisk]

    def to_record(self, node_count: int) -> dict:
        record = {
            "decision_id": self.decision_id,
            "time": self.time,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "measurement_eligible": self.measurement_eligible,
            "ppo_action": self.ppo_action,
            "executed_action": self.executed_action,
            "intervened": bool(self.intervened),
            "reason": self.reason,
            "L_before": self.L_before,
            "L_after": self.L_after,
            "delta_L_chosen": self.delta_L_chosen,
            "any_node_over_threshold": self.any_node_over_threshold,
        }
        by_index = {r.node_index: r for r in self.risks}
        for index in range(node_count):
            risk = by_index.get(index)
            record[f"node_{index}_prob"] = (float(risk.ppo_probability) if risk else 0.0)
            record[f"node_{index}_greedy_cost"] = (float(risk.greedy_cost) if risk else np.nan)
            record[f"node_{index}_normalized_backlog"] = (
                float(risk.normalized_backlog) if risk else np.nan)
            record[f"node_{index}_delta_L"] = float(risk.delta_L) if risk else np.nan
            record[f"node_{index}_fifo_slack"] = (
                float(risk.fifo_completion_slack) if risk else np.nan)
            record[f"node_{index}_network_delay"] = (
                float(risk.network_delay) if risk else np.nan)
            record[f"node_{index}_committed_backlog"] = (
                float(risk.committed_backlog) if risk else np.nan)
            record[f"node_{index}_service_time"] = (
                float(risk.service_time) if risk else np.nan)
            record[f"node_{index}_safe"] = bool(risk.safe) if risk else False
        return record


def normalized_backlog(simulator: "Simulator", node_index: int, task: "Task") -> float:
    """SLO-windows of committed drain time at ``node_index`` (dimensionless)."""
    slo = float(task.slo_s)
    return float(simulator.committed_backlog(node_index)) / max(slo, 1e-12)


def snapshot_state(simulator: "Simulator", task: "Task") -> dict:
    """Minimal, read-only per-decision system snapshot used across policies.

    Returns per-node committed backlog / normalized backlog / queue depth /
    network delay, plus the scalar Lyapunov value ``L = 0.5 * sum(nb**2)``.
    """
    now = float(simulator.env.now)
    slo = float(task.slo_s)
    nodes = []
    for index, node in enumerate(simulator.nodes):
        backlog = float(simulator.committed_backlog(index))
        nodes.append({
            "node_index": index,
            "node_id": node.node_id,
            "queue_depth": int(node.queue_depth),
            "committed_backlog": backlog,
            "normalized_backlog": backlog / max(slo, 1e-12),
            "network_delay": float(
                simulator.centers[node.center_id].current_network_delay(now)),
        })
    lyapunov = 0.5 * sum(n["normalized_backlog"] ** 2 for n in nodes)
    return {"time": now, "nodes": nodes, "L": lyapunov}


class QueueLyapunovSafetyFilter:
    """Inference-time safety filter over a frozen PPO routing policy.

    Purely read-only: it never mutates the simulator, tasks, or model weights,
    and it never calls ``optimizer.step``. The only side effects are the
    decision log it returns (and the greedy policy's own bookkeeping, which is
    also read-only w.r.t. the environment).
    """

    def __init__(self, config: SafetyFilterConfig):
        self.config = config
        self.node_count = 0  # populated on first evaluate

    @staticmethod
    def _capacity(service_time: float) -> float:
        return 1.0 / max(float(service_time), 1e-12)

    def _is_safe(self, risk: NodeRisk) -> bool:
        cfg = self.config
        if cfg.max_normalized_backlog is not None and \
                risk.normalized_backlog >= float(cfg.max_normalized_backlog):
            return False
        if cfg.max_delta_L is not None and risk.delta_L >= float(cfg.max_delta_L):
            return False
        if cfg.min_slo_slack is not None and \
                risk.fifo_completion_slack < float(cfg.min_slo_slack):
            return False
        return True

    def _node_risks(self, task: "Task", simulator: "Simulator",
                    ppo_probabilities: np.ndarray, greedy) -> list[NodeRisk]:
        now = float(simulator.env.now)
        slo = float(task.slo_s)
        valid = simulator.valid_node_mask(task)
        risks = []
        for index, node in enumerate(simulator.nodes):
            if not valid[index]:
                continue
            service_time = float(simulator.estimated_service_time(task, node, now))
            backlog = float(simulator.committed_backlog(index))
            network = float(
                simulator.centers[node.center_id].current_network_delay(now))
            completion = network + backlog + service_time
            slack = slo - completion
            nb = backlog / max(slo, 1e-12)
            unit = service_time / max(slo, 1e-12)
            delta_l = nb * unit + 0.5 * unit ** 2
            greedy_cost = float(greedy.candidate_cost(task, simulator, index)["cost"])
            probability = float(ppo_probabilities[index]) if len(ppo_probabilities) else 0.0
            risks.append(NodeRisk(
                node_index=index, node_id=node.node_id, center_id=node.center_id,
                gpu_type=node.gpu_type, network_delay=network,
                committed_backlog=backlog, service_time=service_time,
                effective_capacity=self._capacity(service_time),
                normalized_backlog=nb, fifo_completion_slack=slack,
                delta_L=delta_l, greedy_cost=greedy_cost,
                ppo_probability=probability, safe=False))
        for risk in risks:
            risk.safe = self._is_safe(risk)
        return risks

    def evaluate(self, task: "Task", simulator: "Simulator", ppo_action: int,
                 ppo_probabilities: np.ndarray, greedy, decision_id: int) -> SafetyDecision:
        self.node_count = len(simulator.nodes)
        risks = self._node_risks(task, simulator, ppo_probabilities, greedy)
        by_index = {r.node_index: r for r in risks}
        ppo_risk = by_index[ppo_action]
        # "queue over threshold" is a fixed, threshold-independent catastrophic
        # marker: at least one node holds >= 1 SLO-window of committed work.
        any_over = any(r.normalized_backlog >= DEFAULT_OVER_THRESHOLD_REFERENCE
                       for r in risks)

        L_before = 0.5 * sum(
            (float(simulator.committed_backlog(i)) / max(float(task.slo_s), 1e-12)) ** 2
            for i in range(len(simulator.nodes)))

        ppo_safe = ppo_risk.safe
        if ppo_safe:
            executed, intervened, reason = ppo_action, False, "ppo_action_safe"
        else:
            safe_candidates = [r for r in risks if r.safe]
            if safe_candidates:
                best = min(safe_candidates, key=lambda r: (r.greedy_cost, r.node_id))
                executed, intervened, reason = best.node_index, True, "fallback_safe_greedy"
            else:
                executed, intervened, reason = (
                    int(greedy.select_node(task, simulator)), True, "no_safe_node_full_greedy")

        chosen_risk = by_index[executed]
        return SafetyDecision(
            decision_id=decision_id, time=float(simulator.env.now),
            task_id=task.task_id, task_type=task.task_type,
            measurement_eligible=bool(task.measurement_eligible),
            ppo_action=int(ppo_action), executed_action=int(executed),
            intervened=bool(intervened), reason=reason,
            L_before=float(L_before),
            L_after=float(L_before + chosen_risk.delta_L),
            delta_L_chosen=float(chosen_risk.delta_L),
            any_node_over_threshold=bool(any_over), risks=risks)


class SafetyFilteredPPOPolicy(Policy):
    """Wraps a frozen ``GlobalBatchAwarePPOPolicy`` with the safety filter.

    The inner PPO policy is invoked exactly once per decision, so its sampling
    RNG stream is identical to an unfiltered run. ``mode`` only changes what is
    *returned*, never what the inner policy observes:

    * ``off``     -> returns the raw PPO action unchanged (fully equivalent).
    * ``observe`` -> logs whether the action is dangerous, returns raw action.
    * ``enforce`` -> falls back to a safe greedy choice when dangerous.
    """

    name = "global_ppo_safety_filter"

    def __init__(self, ppo_policy, greedy, config: SafetyFilterConfig):
        self.ppo = ppo_policy
        self.greedy = greedy
        self.config = config
        self.filter = QueueLyapunovSafetyFilter(config)
        self.decision_log: list[dict] = []
        self.name = f"global_ppo_safety_filter_{config.mode}"

    @property
    def records(self):
        return self.ppo.records

    def reset(self) -> None:
        self.decision_log = []
        self.ppo.reset()
        self.greedy.reset()

    def select_node(self, task: "Task", simulator: "Simulator") -> int:
        raw_action = int(self.ppo.select_node(task, simulator))
        probabilities = self.ppo.records[-1]["probabilities"]
        # The filter is read-only w.r.t. the environment and the inner PPO's
        # RNG, so evaluating it even in "off"/"observe" mode keeps those runs
        # bit-identical to a bare GlobalBatchAwarePPOPolicy while still logging
        # the shared normalized-backlog / Lyapunov trajectory.
        decision = self.filter.evaluate(
            task, simulator, raw_action, probabilities, self.greedy,
            decision_id=len(self.decision_log))
        self.decision_log.append(decision.to_record(len(simulator.nodes)))
        if self.config.mode == "enforce":
            return int(decision.executed_action)
        return raw_action


class SnapshotRecordingPolicy(Policy):
    """Read-only recorder for a non-PPO baseline (e.g. Greedy).

    Delegates to ``inner`` and records the shared per-decision snapshot so its
    normalized-backlog / Lyapunov trajectory can be compared to the filter runs.
    """

    def __init__(self, name: str, inner):
        self.name = name
        self.inner = inner
        self.records: list[dict] = []

    def reset(self) -> None:
        self.records = []
        self.inner.reset()

    def select_node(self, task: "Task", simulator: "Simulator") -> int:
        action = int(self.inner.select_node(task, simulator))
        snap = snapshot_state(simulator, task)
        self.records.append({
            "time": float(snap["time"]),
            "task_id": task.task_id,
            "task_type": task.task_type,
            "measurement_eligible": bool(task.measurement_eligible),
            "chosen_node_index": action,
            "nodes": snap["nodes"],
            "L": float(snap["L"]),
        })
        return action
