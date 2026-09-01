from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.core.compute_node import BatchExecution
from src.core.simulator import Simulator
from src.experiments.credit_to_update_alignment_audit import _stable_int
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    EPS, RATE, ROLLOUT_HORIZON, ROLLOUT_MARGIN, WINDOWS,
    TimelineDiagnosticSimulator, _diagnostic_config,
)
from src.experiments.global_ppo_multifactor_interference_train import (
    OUTPUT as CHECKPOINT_DIR, build_scenario, generate_workload_trace,
)
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
)


SOURCE = Path("outputs/objective_aligned_joint_awareness")
TD_SOURCE = Path("outputs/td_gae_credit_source_isolation")
OUTPUT = Path("outputs/action_consequence_credit_emergence")
NODE_COUNT = 9
REPLICAS = (1, 2, 3)
PHYSICAL_MS = (5, 10, 20, 50, 100, 180, 300)
REQUIRED_PHYSICAL_MS = (5, 10, 20, 50, 100, 180)
DECISION_HORIZONS = (1, 2, 4, 8, 16, 32, 64)
LIFECYCLE_EVENTS = ("NODE_ARRIVAL", "COMPUTE_START", "FINISH", "DEADLINE")
VISIBILITY_EVENTS = ("NODE_ARRIVAL", "COMPUTE_START", "FINISH")
BOOTSTRAPS = 2000
VISIBILITY_TOLERANCE = 1e-8

FEATURE_GROUPS = {
    "NETWORK": ("network_delay", "same_type_inflight", "estimated_network_time"),
    "COMPUTE": ("slowdown", "busy", "remaining_service", "adjusted_t1",
                "adjusted_t4", "estimated_service_time"),
    "QUEUE": ("waiting_queue", "committed_backlog", "estimated_queue_time"),
    "BATCH": ("waiting_resnet", "waiting_bert", "resnet_batch_available",
              "bert_batch_available", "same_type_waiting", "same_type_inflight",
              "post_dispatch_same_type", "batch_completion_fraction",
              "batch_compute_saving", "estimated_batch_completion_slack"),
    "SLO": ("estimated_fifo_completion_slack", "estimated_batch_completion_slack"),
}

_WORKER_CONFIG = None
_WORKER_MODELS: dict[tuple[str, int], GlobalBatchAwareActorCritic] = {}


def _holding_cost_at(simulator, now: float) -> float:
    return float(simulator.holding_cost + simulator.unfinished_measurement
                 * (float(now) - float(simulator.last_count_event_time)))


def _group_vectors(node_features: np.ndarray) -> dict[str, np.ndarray]:
    return {group: node_features[:, [FIDX[name] for name in names]].reshape(-1)
            for group, names in FEATURE_GROUPS.items()}


class ConsequenceDiagnosticSimulator(TimelineDiagnosticSimulator):
    """Timeline simulator with read-only state/Critic snapshots.

    The event handlers duplicate the frozen SafeReorder simulator handlers and
    only append snapshots after the corresponding state mutation.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoding_horizon = float(self.rollout_horizon)
        # Continue recording decision rewards through the one-second bootstrap
        # margin. Encoding still uses the exact frozen eight-second horizon.
        self.rollout_horizon = ROLLOUT_HORIZON + ROLLOUT_MARGIN
        self.target_task = None
        self.target_dispatch_time = None
        self.snapshots: list[dict] = []
        self._snapshot_labels: set[str] = set()

    def _choose(self, task):
        collection_horizon = self.rollout_horizon
        self.rollout_horizon = self.encoding_horizon
        try:
            return super()._choose(task)
        finally:
            self.rollout_horizon = collection_horizon

    def _snapshot(self, label: str, task) -> None:
        if task is not self.target_task or label in self._snapshot_labels:
            return
        encoded = self.encoder.encode(self, task, self.encoding_horizon)
        with torch.no_grad():
            value = float(self.frozen_model.value(torch.as_tensor(
                encoded.critic_features).unsqueeze(0)).item())
        now = float(self.env.now)
        self.snapshots.append({
            "label": label, "snapshot_time": now,
            "elapsed_s": now - float(self.target_dispatch_time),
            "critic_value": value,
            "holding_cost_at_snapshot": _holding_cost_at(self, now),
            "deadline_misses_at_snapshot": int(self.deadline_misses),
            "node_features": encoded.node_features.copy(),
            "critic_features": encoded.critic_features.copy(),
            "group_vectors": _group_vectors(encoded.node_features),
        })
        self._snapshot_labels.add(label)

    def _fixed_snapshot(self, delay_s: float, label: str, task):
        yield self.env.timeout(delay_s)
        self._snapshot(label, task)

    def dispatch(self, task, node_index: int) -> None:
        ordinal = int(getattr(self, "_dispatch_ordinal", len(self.decisions) - 1))
        super().dispatch(task, node_index)
        if ordinal == self.forced_decision:
            self.target_task = task
            self.target_dispatch_time = float(self.env.now)
            for ms in PHYSICAL_MS:
                self.env.process(self._fixed_snapshot(ms / 1000.0, f"PHYSICAL_{ms}MS", task))

    def _network_delivery(self, task, node, delay: float):
        yield self.env.timeout(delay)
        node.in_flight_task_type_counts[task.task_type] = max(
            0, node.same_type_in_flight_count(task.task_type) - 1)
        task.node_arrival_time = self.env.now
        task.queue_enter_time = self.env.now
        task.original_fifo_sequence_number = self._fifo_sequences[node.node_id]
        self._fifo_sequences[node.node_id] += 1
        node.in_flight_workload = max(
            0.0, node.in_flight_workload - float(task.committed_service_estimate or 0.0))
        node.in_flight_count -= 1
        self._advance_node_queue_area(node, self.env.now)
        node.queue.append(task)
        node.max_queue_depth = max(node.max_queue_depth, node.queue_depth)
        self._snapshot("NODE_ARRIVAL", task)
        yield node._wake.put(True)

    def _node_worker(self, node):
        node_index = self.nodes.index(node)
        while True:
            yield node._wake.get()
            if node.busy or not node.queue:
                continue
            self._advance_node_queue_area(node, self.env.now)
            batch = self.select_execution_unit(node_index)
            if not batch:
                continue
            node.current_batch = batch
            start = float(self.env.now)
            for task in batch:
                self._finalize_bypass_wait(task, start)
                task.compute_start_time = start
                task.batch_size = len(batch)
            service = (self.base_service_time(batch[0].task_type, node.gpu_type, len(batch))
                       * node.slowdown_factor(start))
            for task in batch:
                task.service_time_snapshot = service
            node.current_finish_estimate = start + service
            for task in batch:
                self._snapshot("COMPUTE_START", task)
            yield self.env.timeout(service)
            finish = float(self.env.now)
            for task in batch:
                task.finish_time = finish
            overlap = max(0.0, min(finish, self.measurement_end) - max(start, self.warmup_s))
            node.busy_time += overlap
            node.batch_history.append(BatchExecution(
                len(batch), batch[0].task_type, node.node_id, node.gpu_type,
                start, finish, tuple(task.task_id for task in batch),
                sum(int(task.measurement_eligible) for task in batch)))
            node.current_batch = []
            node.current_finish_estimate = None
            self.active_tasks -= len(batch)
            measurement_count = sum(int(task.measurement_eligible) for task in batch)
            if measurement_count:
                self._advance_holding_cost(finish)
                self.unfinished_measurement -= measurement_count
            for task in batch:
                self._snapshot("FINISH", task)
            if node.queue:
                yield node._wake.put(True)
            self._maybe_finish()

    def _deadline(self, task):
        yield self.env.timeout(max(0.0, task.arrival_time + task.slo_s - self.env.now))
        if task.finish_time is None and not task.slo_missed:
            task.slo_missed = True
            self.deadline_misses += 1
        self._snapshot("DEADLINE", task)


def _worker_initialize(config_path: str):
    global _WORKER_CONFIG, _WORKER_MODELS
    torch.set_num_threads(1)
    _WORKER_CONFIG = _diagnostic_config(load_config(config_path))
    _WORKER_MODELS = {}


def _worker_model(scenario: str, replica: int):
    key = (scenario, int(replica))
    if key not in _WORKER_MODELS:
        encoder = GlobalBatchAwareEncoder(_WORKER_CONFIG)
        model = GlobalBatchAwareActorCritic(
            encoder.node_feature_size, encoder.critic_feature_size,
            list(_WORKER_CONFIG["ppo"]["hidden_sizes"]))
        payload = torch.load(CHECKPOINT_DIR /
            f"{scenario}_replica_{replica}_horizon_72.pt",
            map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"]); model.eval()
        _WORKER_MODELS[key] = model
    return _WORKER_MODELS[key]


def _discounted_rewards(transitions: pd.DataFrame, start: int, stop: int,
                        rho: float) -> float:
    if stop <= start:
        return 0.0
    base_time = float(transitions.iloc[start].dispatch_time)
    local = transitions.iloc[start:stop]
    weights = np.exp(-rho * (local.dispatch_time.to_numpy(float) - base_time))
    return float(weights @ local.reward.to_numpy(float))


def _snapshot_return(snapshot: dict, transitions: pd.DataFrame, start: int,
                     rho: float) -> tuple[float, float, int]:
    time = float(snapshot["snapshot_time"])
    eligible = transitions.index[(transitions.index >= start)
        & (transitions.next_decision_time <= time + EPS)]
    stop = start if not len(eligible) else int(eligible.max()) + 1
    reward = _discounted_rewards(transitions, start, stop, rho)
    gamma = math.exp(-rho * float(snapshot["elapsed_s"]))
    return reward, reward + gamma * float(snapshot["critic_value"]), stop - start


def _decision_snapshot(simulator, decision_index: int, target_task, label: str):
    row = simulator.decisions[decision_index]
    node_features = np.asarray(json.loads(row["node_features"]), np.float32)
    return {"label": label, "snapshot_time": float(row["dispatch_time"]),
        "elapsed_s": float(row["dispatch_time"] - simulator.target_dispatch_time),
        "critic_value": float(row["value"]), "node_features": node_features,
        "critic_features": np.asarray(json.loads(row["critic_features"]), np.float32),
        "group_vectors": _group_vectors(node_features)}


def _run_branch(spec: dict, forced_action: int) -> dict:
    config = _WORKER_CONFIG
    scenario = str(spec["scenario"]); replica = int(spec["replica"]); seed = int(spec["seed"])
    duration = ROLLOUT_HORIZON + ROLLOUT_MARGIN
    workload = generate_workload_trace(
        RATE, duration, config["workload"]["task_mix"], config["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(config, scenario, seed + 200000, WINDOWS)
    simulator = ConsequenceDiagnosticSimulator(
        config, workload, network, compute, _worker_model(scenario, replica),
        sampling_seed=seed + 300000 + replica,
        rollout_horizon=ROLLOUT_HORIZON,
        forced_decision=int(spec["decision_index"]), forced_action=int(forced_action),
        expected_state_digest=str(spec["state_digest"]))
    Simulator.run(simulator, RATE, None, 180.0, scenario)
    target_index = int(spec["decision_index"])
    target = simulator.decisions[target_index]
    task = simulator.target_task
    transitions = pd.DataFrame(simulator.transitions).reset_index(drop=True)
    rho = float(config["ppo"]["rho"])
    alpha = float(config["reward"]["alpha"]); beta = float(config["reward"]["beta"])
    timeline = {
        "state_id": spec["state_id"], "scenario": scenario, "replica": replica,
        "seed": seed, "decision_index": target_index, "task_id": task.task_id,
        "forced_action": forced_action, "forced_node": f"N{forced_action + 1}",
        "dispatch_time": float(task.dispatch_time),
        "node_arrival_time": float(task.node_arrival_time),
        "compute_start_time": float(task.compute_start_time),
        "finish_time": float(task.finish_time),
        "deadline_time": float(task.arrival_time + task.slo_s),
        "task_finished_before_boundary": bool(task.finish_time <= ROLLOUT_HORIZON),
        "state_digest": target["state_digest"],
        "rng_state_digest": target["rng_state_digest"],
    }
    decision_times = np.asarray([row["dispatch_time"] for row in simulator.decisions], float)
    for event in ("node_arrival", "compute_start", "finish", "deadline"):
        event_time = timeline[f"{event}_time"]
        timeline[f"physical_lag_to_{event}"] = event_time - timeline["dispatch_time"]
        timeline[f"decisions_to_{event}"] = int(np.sum(
            (decision_times > timeline["dispatch_time"] + EPS)
            & (decision_times <= event_time + EPS)))
    final_holding = float(simulator.holding_cost - target["prefix_holding_cost"])
    final_misses = int(simulator.deadline_misses - target["prefix_deadline_misses"])
    timeline["replayed_objective_J"] = alpha * final_holding + beta * final_misses

    snapshots = list(simulator.snapshots)
    if target_index + 1 < len(simulator.decisions):
        snapshots.append(_decision_snapshot(simulator, target_index + 1, task, "NEXT_DECISION"))
    snapshot_rows = []
    for snapshot in snapshots:
        reward, diagnostic_return, realized_steps = _snapshot_return(
            snapshot, transitions, target_index, rho)
        snapshot_rows.append({
            "state_id": spec["state_id"], "scenario": scenario, "replica": replica,
            "seed": seed, "decision_index": target_index, "task_id": task.task_id,
            "forced_action": forced_action, "label": snapshot["label"],
            "snapshot_time": snapshot["snapshot_time"], "elapsed_s": snapshot["elapsed_s"],
            "cumulative_discounted_reward": reward,
            "critic_value": snapshot["critic_value"],
            "bootstrapped_return": diagnostic_return,
            "realized_decision_rewards": realized_steps,
            "bootstrap_used": True,
            "boundary_crossed": bool(snapshot["snapshot_time"] > ROLLOUT_HORIZON + EPS),
            "task_finished_before_boundary": timeline["task_finished_before_boundary"],
            "group_vectors": snapshot["group_vectors"],
        })

    decision_rows = []
    for horizon in DECISION_HORIZONS:
        future = target_index + horizon
        if future >= len(simulator.decisions) or target_index + horizon > len(transitions):
            decision_rows.append({"state_id": spec["state_id"], "scenario": scenario,
                "replica": replica, "seed": seed, "decision_index": target_index,
                "task_id": task.task_id, "forced_action": forced_action,
                "decision_horizon": horizon, "available": False})
            continue
        bootstrap = simulator.decisions[future]
        reward = _discounted_rewards(transitions, target_index, future, rho)
        elapsed = float(bootstrap["dispatch_time"] - target["dispatch_time"])
        diagnostic_return = reward + math.exp(-rho * elapsed) * float(bootstrap["value"])
        decision_rows.append({"state_id": spec["state_id"], "scenario": scenario,
            "replica": replica, "seed": seed, "decision_index": target_index,
            "task_id": task.task_id, "forced_action": forced_action,
            "decision_horizon": horizon, "available": True,
            "horizon_time": float(bootstrap["dispatch_time"]), "elapsed_s": elapsed,
            "cumulative_discounted_reward": reward,
            "critic_value": float(bootstrap["value"]),
            "bootstrapped_return": diagnostic_return, "bootstrap_used": True,
            "boundary_crossed": bool(bootstrap["dispatch_time"] > ROLLOUT_HORIZON + EPS),
            "task_finished_before_boundary": timeline["task_finished_before_boundary"]})
    return {"timeline": timeline, "snapshots": snapshot_rows,
            "decisions": decision_rows}


def _state_worker(spec: dict):
    return [_run_branch(spec, action) for action in range(NODE_COUNT)]


def run_branches(samples: pd.DataFrame, scenario: str, output: Path,
                 config_path: str, workers: int):
    partials = output / "partials" / scenario
    partials.mkdir(parents=True, exist_ok=True)
    specs = []
    for row in samples.to_dict("records"):
        path = partials / f"{row['state_id']}.pkl"
        if not path.exists():
            specs.append({key: row[key] for key in (
                "state_id", "scenario", "replica", "seed", "decision_index", "state_digest")})
    if specs:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initialize,
                                 initargs=(config_path,)) as executor:
            futures = {executor.submit(_state_worker, spec): spec for spec in specs}
            for done, future in enumerate(as_completed(futures), start=1):
                spec = futures[future]; result = future.result()
                with (partials / f"{spec['state_id']}.pkl").open("wb") as handle:
                    pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if done % 5 == 0 or done == len(specs):
                    print(f"{scenario} consequence branches {done}/{len(specs)}", flush=True)
    timelines, snapshots, decisions = [], [], []
    for state_id in samples.state_id:
        with (partials / f"{state_id}.pkl").open("rb") as handle:
            for branch in pickle.load(handle):
                timelines.append(branch["timeline"])
                snapshots.extend(branch["snapshots"])
                decisions.extend(branch["decisions"])
    return pd.DataFrame(timelines), pd.DataFrame(snapshots), pd.DataFrame(decisions)
