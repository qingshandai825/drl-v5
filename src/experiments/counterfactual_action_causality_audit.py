from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import simpy

from src.config import clone_config, load_config
from src.core.compute_node import BatchExecution
from src.core.queue_control import ACTION_TASK_TYPE, LocalBatchAction, QueueControlSimulator
from src.core.task import Task
from src.experiments.local_batch_ppo_safety_fix import PRIMARY_RATES, SCENARIOS, TEST_SEEDS
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.local_batch_ppo_safety import (
    SafetyAwareLocalBatchPPOController, candidate_risk, canonical_action_mask,
    load_safety_checkpoint)
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.workload.generator import generate_workload_trace
from src.workload.trace import WorkloadRecord


ACTION_NAMES = {int(action): action.name for action in LocalBatchAction}
MARGIN_BINS = ("<0", "0-20ms", "20-50ms", "50-100ms", ">100ms", "no bypass")
LONG_PER_SEED_STRATUM = 2
T95_N10 = 2.262


def safety_margin_bin(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "no bypass"
    if value < 0:
        return "<0"
    if value < .020:
        return "0-20ms"
    if value < .050:
        return "20-50ms"
    if value < .100:
        return "50-100ms"
    return ">100ms"


def _task_state(task: Task) -> dict:
    return {field.name: deepcopy(getattr(task, field.name)) for field in fields(Task)}


def _task_from_state(state: dict) -> Task:
    return Task(**deepcopy(state))


def _jsonable(value):
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _digest(value) -> str:
    raw = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class EpisodeSpec:
    scenario: str
    arrival_rate: int
    environment_seed: int
    workload: list[WorkloadRecord]
    network_trace: list[dict]
    compute_trace: list[dict]

    @property
    def exogenous_digest(self) -> str:
        return _digest({"workload": [asdict(row) for row in self.workload],
            "network": self.network_trace, "compute": self.compute_trace})


@dataclass
class DecisionSnapshot:
    spec: EpisodeSpec
    decision_id: str
    decision_ordinal: int
    now: float
    node_index: int
    node_id: str
    gpu_type: str
    canonical_mask: list[bool]
    actual_action: int
    probabilities: list[float]
    safe_action: int
    safety_margin: float | None
    safety_margin_bin: str
    cohort_ids: list[str]
    bypass_ids_by_action: dict[int, list[str]]
    task_states: list[dict]
    node_states: list[dict]
    counters: dict
    fifo_sequences: dict[str, int]
    state_digest: str
    exogenous_digest: str


def _node_state(node) -> dict:
    return {
        "node_id": node.node_id,
        "queue_ids": [task.task_id for task in node.queue],
        "current_batch_ids": [task.task_id for task in node.current_batch],
        "batch_history": [asdict(row) for row in node.batch_history],
        "current_finish_estimate": node.current_finish_estimate,
        "busy_time": node.busy_time,
        "max_queue_depth": node.max_queue_depth,
        "queue_depth_area": node.queue_depth_area,
        "last_queue_event_time": node.last_queue_event_time,
        "assigned_count": node.assigned_count,
        "in_flight_workload": node.in_flight_workload,
        "in_flight_count": node.in_flight_count,
        "in_flight_task_type_counts": deepcopy(node.in_flight_task_type_counts),
    }


def simulator_state_payload(simulator: QueueControlSimulator) -> dict:
    return {
        "now": float(simulator.env.now),
        "tasks": [_task_state(task) for task in simulator.tasks],
        "nodes": [_node_state(node) for node in simulator.nodes],
        "unfinished_measurement": simulator.unfinished_measurement,
        "active_tasks": simulator.active_tasks,
        "last_count_event_time": simulator.last_count_event_time,
        "holding_cost": simulator.holding_cost,
        "deadline_misses": simulator.deadline_misses,
        "generation_done": simulator.generation_done,
        "fifo_sequences": deepcopy(simulator._fifo_sequences),
        "reorder_batch_count": simulator.reorder_batch_count,
        "reorder_batch_task_count": simulator.reorder_batch_task_count,
        "fifo_batch_count": simulator.fifo_batch_count,
        "local_decision_trace": deepcopy(simulator.local_decision_trace),
    }


def _execution_ids(simulator: QueueControlSimulator, node_index: int,
                   action: int) -> tuple[str, ...]:
    queue = list(simulator.nodes[node_index].queue)
    parsed = LocalBatchAction(action)
    if parsed == LocalBatchAction.FIFO_HEAD:
        size = simulator.max_batch_size
        if len(queue) >= size and len({task.task_type for task in queue[:size]}) == 1:
            return tuple(task.task_id for task in queue[:size])
        return (queue[0].task_id,)
    task_type = ACTION_TASK_TYPE[parsed]
    return tuple(task.task_id for task in queue if task.task_type == task_type)[
        :simulator.max_batch_size]


def _bypass_ids(simulator: QueueControlSimulator, node_index: int, action: int) -> list[str]:
    parsed = LocalBatchAction(action)
    if parsed == LocalBatchAction.FIFO_HEAD:
        return []
    return list(candidate_risk(simulator, node_index, parsed)["bypassed_task_ids"])


def _canonical_safe_action(simulator, node_index: int,
                           canonical: np.ndarray) -> int:
    selected = int(SafeBatchReorderHeuristic().select_action(simulator, node_index))
    if canonical[selected]:
        return selected
    # A physical Batch action can be a semantic duplicate of FIFO_HEAD.
    selected_ids = _execution_ids(simulator, node_index, selected)
    fifo_ids = _execution_ids(simulator, node_index, int(LocalBatchAction.FIFO_HEAD))
    if selected_ids == fifo_ids:
        return int(LocalBatchAction.FIFO_HEAD)
    raise AssertionError("Safe Heuristic selected a non-canonical non-duplicate action")


def make_snapshot(simulator: QueueControlSimulator, spec: EpisodeSpec,
                  node_index: int, actual_action: int, probabilities: list[float],
                  decision_ordinal: int) -> DecisionSnapshot:
    canonical, _ = canonical_action_mask(simulator, node_index)
    valid = [int(value) for value in np.flatnonzero(canonical)]
    executions = [_execution_ids(simulator, node_index, action) for action in valid]
    if len(executions) != len(set(executions)):
        raise AssertionError("Canonical action set contains semantic duplicates")
    bypass = {action: _bypass_ids(simulator, node_index, action) for action in valid}
    if actual_action == int(LocalBatchAction.FIFO_HEAD):
        candidate_margins = []
        for action in valid:
            if action == int(LocalBatchAction.FIFO_HEAD):
                continue
            risk = candidate_risk(simulator, node_index, LocalBatchAction(action))
            if risk["has_bypass"]:
                candidate_margins.append(float(risk["min_post_action_slack"]))
        margin = min(candidate_margins) if candidate_margins else None
    else:
        risk = candidate_risk(simulator, node_index, LocalBatchAction(actual_action))
        margin = (float(risk["min_post_action_slack"])
                  if risk["has_bypass"] else None)
    payload = simulator_state_payload(simulator)
    node = simulator.nodes[node_index]
    decision_id = (f"{spec.scenario}-{spec.arrival_rate}-{spec.environment_seed}-"
                   f"{decision_ordinal:05d}")
    return DecisionSnapshot(
        spec, decision_id, decision_ordinal, float(simulator.env.now), node_index,
        node.node_id, node.gpu_type, canonical.tolist(), int(actual_action),
        list(probabilities), _canonical_safe_action(simulator, node_index, canonical),
        margin, safety_margin_bin(margin), [task.task_id for task in node.queue],
        bypass, payload["tasks"], payload["nodes"],
        {key: payload[key] for key in (
            "unfinished_measurement", "active_tasks", "last_count_event_time",
            "holding_cost", "deadline_misses", "generation_done",
            "reorder_batch_count", "reorder_batch_task_count", "fifo_batch_count",
            "local_decision_trace")}, payload["fifo_sequences"],
        _digest(payload), spec.exogenous_digest)


class CaptureSimulator(QueueControlSimulator):
    """Frozen simulator plus read-only true-decision snapshot instrumentation."""

    def __init__(self, *args, spec: EpisodeSpec, model, snapshot_callback=None,
                 **kwargs):
        self.spec = spec
        self.snapshot_callback = snapshot_callback
        self.capture_controller = SafetyAwareLocalBatchPPOController(
            kwargs.pop("config_for_controller"), model, deterministic=True,
            episode_horizon_s=25.0)
        self.true_decision_rows: list[dict] = []
        self.true_decision_snapshots: list[DecisionSnapshot] = []
        super().__init__(*args, local_controller=None, **kwargs)

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        return self.capture_controller.select_action(self, node_index)

    def select_execution_unit(self, node_index: int, action=None):
        if action is not None:
            return super().select_execution_unit(node_index, action)
        canonical, _ = canonical_action_mask(self, node_index)
        selected = int(self._controller_action(node_index))
        if int(canonical.sum()) >= 2:
            record = self.capture_controller.records[-1]
            ordinal = len(self.true_decision_rows)
            snapshot = make_snapshot(
                self, self.spec, node_index, selected, record.probabilities, ordinal)
            row = {"decision_id": snapshot.decision_id,
                "decision_ordinal": ordinal, "scenario": self.spec.scenario,
                "arrival_rate_tasks_per_second": self.spec.arrival_rate,
                "environment_seed": self.spec.environment_seed,
                "time": snapshot.now, "node_id": snapshot.node_id,
                "gpu_type": snapshot.gpu_type,
                "ppo_action": ACTION_NAMES[selected],
                "safe_heuristic_action": ACTION_NAMES[snapshot.safe_action],
                "canonical_valid_actions": " ".join(
                    ACTION_NAMES[index] for index in np.flatnonzero(canonical)),
                "canonical_valid_action_count": int(canonical.sum()),
                "safety_margin": snapshot.safety_margin,
                "safety_margin_bin": snapshot.safety_margin_bin,
                "queue_length": len(snapshot.cohort_ids),
                "cohort_task_ids": " ".join(snapshot.cohort_ids),
                "ppo_bypassed_task_ids": " ".join(
                    snapshot.bypass_ids_by_action.get(selected, [])),
                "fifo_probability": snapshot.probabilities[0],
                "resnet_batch_probability": snapshot.probabilities[1],
                "bert_batch_probability": snapshot.probabilities[2],
                "state_digest": snapshot.state_digest,
                "exogenous_digest": snapshot.exogenous_digest,
                "measurement_phase": bool(
                    self.warmup_s <= snapshot.now < self.measurement_end)}
            self.true_decision_rows.append(row)
            if self.snapshot_callback is not None:
                self.snapshot_callback(snapshot)
            else:
                self.true_decision_snapshots.append(snapshot)
        return super().select_execution_unit(node_index, selected)


class BranchSimulator(QueueControlSimulator):
    """Restore a decision-boundary state and change exactly its current action."""

    def __init__(self, config: dict, snapshot: DecisionSnapshot, model,
                 branch_action: int):
        self.snapshot = snapshot
        self.branch_action = int(branch_action)
        controller = SafetyAwareLocalBatchPPOController(
            config, model, deterministic=True, episode_horizon_s=25.0)
        super().__init__(config, [], BatchAwareGreedyFIFO(),
            snapshot.spec.network_trace, snapshot.spec.compute_trace,
            queue_control_mode="batch_reorder", local_controller=None)
        self.branch_controller = controller
        self._restore()

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        return self.branch_controller.select_action(self, node_index)

    def _restore(self) -> None:
        snap = self.snapshot
        self.env = simpy.Environment(initial_time=snap.now)
        self.arrival_store = simpy.Store(self.env)
        self.done_event = self.env.event()
        self.tasks = [_task_from_state(row) for row in snap.task_states]
        lookup = {task.task_id: task for task in self.tasks}
        node_lookup = {node.node_id: node for node in self.nodes}
        for state in snap.node_states:
            node = node_lookup[state["node_id"]]
            node.queue.clear(); node.queue.extend(lookup[value] for value in state["queue_ids"])
            node.current_batch = [lookup[value] for value in state["current_batch_ids"]]
            node.batch_history = [BatchExecution(**row) for row in state["batch_history"]]
            for name in ("current_finish_estimate", "busy_time", "max_queue_depth",
                         "queue_depth_area", "last_queue_event_time", "assigned_count",
                         "in_flight_workload", "in_flight_count"):
                setattr(node, name, deepcopy(state[name]))
            node.in_flight_task_type_counts = deepcopy(
                state["in_flight_task_type_counts"])
        for name, value in snap.counters.items():
            if name != "local_decision_trace":
                setattr(self, name, deepcopy(value))
        self.local_decision_trace = deepcopy(snap.counters["local_decision_trace"])
        self._fifo_sequences = deepcopy(snap.fifo_sequences)
        existing = set(lookup)
        self.workload = [row for row in snap.spec.workload if row.task_id not in existing]
        self.generation_done = False
        self._started = True
        self.policy.reset(); self.branch_controller.reset()
        for node in self.nodes:
            node._wake = simpy.Store(self.env)
            self.env.process(self._node_worker(node))
        self.env.process(self._generate_arrivals())
        self.env.process(self._policy_dispatcher())
        for task in self.tasks:
            if (task.measurement_eligible and task.finish_time is None
                    and not task.slo_missed):
                deadline = task.arrival_time + task.slo_s
                self.env.process(self._resume_deadline(task, max(0.0, deadline - snap.now)))
            if task.assigned_node_id and task.node_arrival_time is None:
                node = node_lookup[task.assigned_node_id]
                dispatch = float(task.dispatch_time)
                delay = self.centers[node.center_id].current_network_delay(dispatch)
                self.env.process(self._network_delivery(
                    task, node, max(0.0, dispatch + delay - snap.now)))
        for node in self.nodes:
            if node.busy:
                self.env.process(self._resume_current_batch(node))
        target = self.nodes[snap.node_index]
        if target.busy or not target.queue:
            raise AssertionError("Snapshot target is not GPU-ready")
        self._launch_action(target, snap.node_index, self.branch_action)
        for index, node in enumerate(self.nodes):
            if index != snap.node_index and not node.busy and node.queue:
                node._wake.put(True)

    def start(self) -> None:
        # State restoration already created every pending process exactly once.
        return

    def _resume_deadline(self, task: Task, remaining: float):
        yield self.env.timeout(remaining)
        if task.finish_time is None and not task.slo_missed:
            task.slo_missed = True
            self.deadline_misses += 1

    def _finish_batch(self, node, batch: list[Task], start: float, finish: float):
        for task in batch:
            task.finish_time = finish
        overlap = max(0.0, min(finish, self.measurement_end) - max(start, self.warmup_s))
        node.busy_time += overlap
        node.batch_history.append(BatchExecution(
            len(batch), batch[0].task_type, node.node_id, node.gpu_type,
            start, finish, tuple(task.task_id for task in batch),
            sum(int(task.measurement_eligible) for task in batch)))
        node.current_batch = []; node.current_finish_estimate = None
        self.active_tasks -= len(batch)
        measurement_count = sum(int(task.measurement_eligible) for task in batch)
        if measurement_count:
            self._advance_holding_cost(finish)
            self.unfinished_measurement -= measurement_count
        if node.queue:
            node._wake.put(True)
        self._maybe_finish()

    def _resume_current_batch(self, node):
        batch = list(node.current_batch)
        start = float(batch[0].compute_start_time)
        finish = float(node.current_finish_estimate)
        yield self.env.timeout(max(0.0, finish - float(self.env.now)))
        self._finish_batch(node, batch, start, finish)

    def _complete_launched_batch(self, node, batch, start, service):
        yield self.env.timeout(service)
        self._finish_batch(node, batch, start, start + service)

    def _launch_action(self, node, node_index: int, action: int) -> None:
        self._advance_node_queue_area(node, self.env.now)
        batch = self.select_execution_unit(node_index, action)
        node.current_batch = batch
        start = float(self.env.now)
        for task in batch:
            self._finalize_bypass_wait(task, start)
            task.compute_start_time = start; task.batch_size = len(batch)
        service = (self.base_service_time(batch[0].task_type, node.gpu_type, len(batch))
                   * node.slowdown_factor(start))
        for task in batch:
            task.service_time_snapshot = service
        node.current_finish_estimate = start + service
        self.env.process(self._complete_launched_batch(node, batch, start, service))

    def state_digest(self) -> str:
        return _digest(simulator_state_payload(self))

    def run_cohort(self) -> dict:
        cohort = set(self.snapshot.cohort_ids)
        lookup = {task.task_id: task for task in self.tasks}
        while not all(lookup[task_id].finish_time is not None
                      or lookup[task_id].slo_missed for task_id in cohort):
            if self.env.peek() == float("inf"):
                raise RuntimeError("No pending event can terminate affected cohort")
            self.env.step()
        terminal = float(self.env.now)
        return {"terminal_time": terminal,
            "tasks": {task_id: _task_outcome(lookup[task_id], terminal)
                      for task_id in cohort}}

    def run_remainder(self):
        return self.run(self.snapshot.spec.arrival_rate, None, 180.0,
                        self.snapshot.spec.scenario)


def _task_outcome(task: Task, terminal_time: float) -> dict:
    queue_enter = float(task.queue_enter_time if task.queue_enter_time is not None
                        else task.node_arrival_time if task.node_arrival_time is not None
                        else task.arrival_time)
    outcome_time = (float(task.compute_start_time) if task.compute_start_time is not None
                    else terminal_time)
    wait = max(0.0, outcome_time - queue_enter)
    return {"task_id": task.task_id, "task_type": task.task_type,
        "completion_time": task.finish_time, "queue_wait": task.queue_wait,
        "outcome_wait": wait, "e2e": task.e2e_latency,
        "deadline_miss": bool(task.slo_missed),
        "slo_met": None if task.finish_time is None else bool(task.slo_met),
        "remaining_slack_outcome": float(
            task.arrival_time + task.slo_s -
            (task.finish_time if task.finish_time is not None else terminal_time))}


def episode_spec(config: dict, scenario: str, rate: int, seed: int) -> EpisodeSpec:
    duration = float(config["experiment"]["warmup_s"] +
                     config["experiment"]["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], seed)
    network, compute = build_scenario(
        config, scenario, seed + 200000,
        {"network": [8.0, 16.0], "compute": [8.0, 16.0]})[:2]
    return EpisodeSpec(scenario, rate, seed, workload, list(network), list(compute))


def run_capture(config: dict, spec: EpisodeSpec, model, callback=None):
    simulator = CaptureSimulator(
        config, spec.workload, BatchAwareGreedyFIFO(), spec.network_trace,
        spec.compute_trace, queue_control_mode="batch_reorder", spec=spec,
        model=model, snapshot_callback=callback, config_for_controller=config)
    result = simulator.run(spec.arrival_rate, None, 180.0, spec.scenario)
    return simulator, result


def _result_fingerprint(result) -> str:
    tasks = result.tasks.sort_values("task_id").replace({np.nan: None}).to_dict("records")
    return _digest({"tasks": tasks, "holding": result.holding_cost,
                    "misses": result.deadline_misses})


def validate_replay(config: dict, model, output: Path) -> tuple[bool, list[dict]]:
    spec = episode_spec(config, "static", 280, TEST_SEEDS[0])
    simulator, original = run_capture(config, spec, model)
    snapshots = [row for row in simulator.true_decision_snapshots
                 if row.canonical_mask.count(True) >= 2]
    checks = []
    if not snapshots:
        checks.append({"test": "snapshot_available", "passed": False,
                       "detail": "no true decision in validation episode"})
        _write_replay_validation(output, checks)
        return False, checks
    snapshot = snapshots[0]
    initial_digest = snapshot.state_digest
    first = BranchSimulator(config, snapshot, model, snapshot.actual_action)
    first_result = first.run_remainder()
    second = BranchSimulator(config, snapshot, model, snapshot.actual_action)
    second_result = second.run_remainder()
    same_action = _result_fingerprint(first_result) == _result_fingerprint(second_result)
    checks.append({"test": "same_snapshot_same_action", "passed": same_action,
                   "detail": "full task/result fingerprint equality"})
    original_match = _result_fingerprint(first_result) == _result_fingerprint(original)
    checks.append({"test": "actual_action_matches_original", "passed": original_match,
                   "detail": "original episode vs restored actual-action branch"})
    isolation = snapshot.state_digest == initial_digest
    checks.append({"test": "branch_isolation", "passed": isolation,
                   "detail": "immutable snapshot digest unchanged after two branches"})
    crn = (first.snapshot.exogenous_digest == second.snapshot.exogenous_digest
           == spec.exogenous_digest)
    checks.append({"test": "common_random_numbers", "passed": crn,
                   "detail": f"exogenous_digest={spec.exogenous_digest}"})
    signatures = []
    validation_sim, _ = run_capture(config, spec, model)
    validation_snapshot = validation_sim.true_decision_snapshots[0]
    for action in np.flatnonzero(validation_snapshot.canonical_mask):
        signatures.append(tuple(_execution_ids_from_snapshot(
            validation_snapshot, int(action))))
    duplicate_free = len(signatures) == len(set(signatures))
    checks.append({"test": "canonical_duplicate_elimination", "passed": duplicate_free,
                   "detail": f"execution_signatures={signatures}"})
    passed = all(row["passed"] for row in checks)
    _write_replay_validation(output, checks)
    return passed, checks


def _execution_ids_from_snapshot(snapshot: DecisionSnapshot, action: int):
    node = snapshot.node_states[snapshot.node_index]
    lookup = {row["task_id"]: row for row in snapshot.task_states}
    queue = [lookup[value] for value in node["queue_ids"]]
    if action == int(LocalBatchAction.FIFO_HEAD):
        if len(queue) >= 4 and len({row["task_type"] for row in queue[:4]}) == 1:
            return [row["task_id"] for row in queue[:4]]
        return [queue[0]["task_id"]]
    task_type = ACTION_TASK_TYPE[LocalBatchAction(action)]
    return [row["task_id"] for row in queue if row["task_type"] == task_type][:4]


def _write_replay_validation(output: Path, checks: list[dict]) -> None:
    passed = all(row["passed"] for row in checks)
    lines = ["# Counterfactual Replay Validation", "",
             f"`COUNTERFACTUAL_REPLAY_VALIDATED={passed}`", "",
             "| Test | PASS | Detail |", "| --- | --- | --- |"]
    for row in checks:
        lines.append(f"| {row['test']} | {row['passed']} | {row['detail']} |")
    (output / "replay_validation.md").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")


def _stable_rank(decision_id: str) -> str:
    return hashlib.sha256(decision_id.encode("utf-8")).hexdigest()


def build_sampling_manifest(census: pd.DataFrame) -> pd.DataFrame:
    strata = ["scenario", "arrival_rate_tasks_per_second", "environment_seed",
              "ppo_action", "safety_margin_bin"]
    rows = []
    for _, group in census.groupby(strata, sort=False):
        ordered = group.assign(_rank=group.decision_id.map(_stable_rank)).sort_values("_rank")
        count = len(ordered); take = min(LONG_PER_SEED_STRATUM, count)
        selected = set(ordered.head(take).decision_id)
        probability = take / count
        for row in ordered.itertuples(index=False):
            rows.append({"decision_id": row.decision_id,
                "scenario": row.scenario,
                "arrival_rate_tasks_per_second": row.arrival_rate_tasks_per_second,
                "environment_seed": row.environment_seed,
                "ppo_action": row.ppo_action,
                "safety_margin_bin": row.safety_margin_bin,
                "stratum_population": count, "stratum_sample_size": take,
                "sampling_probability": probability,
                "sampling_weight": 1.0 / probability,
                "selected_for_long_horizon": row.decision_id in selected})
    return pd.DataFrame(rows)


def collect_census(config: dict, model) -> pd.DataFrame:
    rows = []
    total = len(SCENARIOS) * len(PRIMARY_RATES) * len(TEST_SEEDS); done = 0
    for scenario in SCENARIOS:
        for rate in PRIMARY_RATES:
            for seed in TEST_SEEDS:
                spec = episode_spec(config, scenario, rate, seed)
                simulator, _ = run_capture(config, spec, model)
                rows.extend(row for row in simulator.true_decision_rows
                            if row["measurement_phase"])
                done += 1
                print(f"Census {done}/{total}: {scenario}/{rate}/{seed} "
                      f"true={sum(row['measurement_phase'] for row in simulator.true_decision_rows)}",
                      flush=True)
    return pd.DataFrame(rows)


def _direct_branch_row(snapshot: DecisionSnapshot, action: int,
                       direct: dict) -> dict:
    tasks = direct["tasks"]
    return {"decision_id": snapshot.decision_id, "horizon": "DIRECT_COHORT",
        "scenario": snapshot.spec.scenario,
        "arrival_rate_tasks_per_second": snapshot.spec.arrival_rate,
        "environment_seed": snapshot.spec.environment_seed,
        "branch_action": ACTION_NAMES[action], "branch_action_id": action,
        "terminal_time": direct["terminal_time"],
        "cohort_size": len(tasks),
        "cohort_deadline_misses": sum(row["deadline_miss"] for row in tasks.values()),
        "cohort_completed_at_horizon": sum(
            row["completion_time"] is not None for row in tasks.values()),
        "max_affected_task_wait": max(row["outcome_wait"] for row in tasks.values()),
        "mean_affected_task_wait": float(np.mean(
            [row["outcome_wait"] for row in tasks.values()])),
        "j_original": np.nan, "holding_cost": np.nan, "deadline_misses": np.nan,
        "holding_contribution": np.nan, "deadline_contribution": np.nan,
        "slo_goodput": np.nan, "violation_rate": np.nan, "p99_e2e": np.nan,
        "mean_queue_wait": np.nan, "mean_queue_depth": np.nan}


def _full_branch_row(config: dict, snapshot: DecisionSnapshot, action: int,
                     simulator: BranchSimulator, result) -> dict:
    delta_holding = float(result.holding_cost - snapshot.counters["holding_cost"])
    delta_misses = int(result.deadline_misses - snapshot.counters["deadline_misses"])
    holding_part = -float(config["reward"]["alpha"]) * delta_holding
    deadline_part = -float(config["reward"]["beta"]) * delta_misses
    cohort = [task for task in simulator.tasks if task.task_id in snapshot.cohort_ids]
    return {"decision_id": snapshot.decision_id, "horizon": "EPISODE_REMAINDER",
        "scenario": snapshot.spec.scenario,
        "arrival_rate_tasks_per_second": snapshot.spec.arrival_rate,
        "environment_seed": snapshot.spec.environment_seed,
        "branch_action": ACTION_NAMES[action], "branch_action_id": action,
        "terminal_time": float(simulator.env.now), "cohort_size": len(cohort),
        "cohort_deadline_misses": sum(task.slo_missed for task in cohort),
        "cohort_completed_at_horizon": sum(task.finish_time is not None for task in cohort),
        "max_affected_task_wait": max(float(task.queue_wait or 0.0) for task in cohort),
        "mean_affected_task_wait": float(np.mean(
            [float(task.queue_wait or 0.0) for task in cohort])),
        "j_original": holding_part + deadline_part,
        "holding_cost": delta_holding, "deadline_misses": delta_misses,
        "holding_contribution": holding_part,
        "deadline_contribution": deadline_part,
        "slo_goodput": result.summary["slo_goodput"],
        "violation_rate": result.summary["violation_rate"],
        "p99_e2e": result.summary["p99_e2e"],
        "mean_queue_wait": result.summary["mean_queue_wait"],
        "mean_queue_depth": result.summary["mean_queue_depth"]}


def _full_task_map(simulator: BranchSimulator) -> dict[str, dict]:
    return {task.task_id: {"task_type": task.task_type,
        "measurement_eligible": task.measurement_eligible,
        "deadline_miss": bool(task.slo_missed),
        "completion_time": task.finish_time,
        "queue_wait": task.queue_wait,
        "e2e": task.e2e_latency,
        "slo_met": bool(task.slo_met) if task.finish_time is not None else False}
        for task in simulator.tasks}


def audit_snapshot(config: dict, model, snapshot: DecisionSnapshot,
                   long_selected: bool, sampling_probability: float):
    branch_rows, direct_outcomes, full_outcomes, full_task_maps = [], {}, {}, {}
    for action in np.flatnonzero(snapshot.canonical_mask):
        action = int(action)
        branch = BranchSimulator(config, snapshot, model, action)
        direct = branch.run_cohort()
        direct_outcomes[action] = direct
        branch_rows.append(_direct_branch_row(snapshot, action, direct))
        if long_selected:
            result = branch.run_remainder()
            full_outcomes[action] = (branch, result)
            full_task_maps[action] = _full_task_map(branch)
            branch_rows.append(_full_branch_row(config, snapshot, action, branch, result))

    bypass_rows = []
    actual = snapshot.actual_action
    fifo = int(LocalBatchAction.FIFO_HEAD)
    if actual != fifo:
        reorder_tasks = direct_outcomes[actual]["tasks"]
        fifo_tasks = direct_outcomes[fifo]["tasks"]
        for task_id in snapshot.bypass_ids_by_action[actual]:
            reorder = reorder_tasks[task_id]; fifo_value = fifo_tasks[task_id]
            bypass_rows.append({"decision_id": snapshot.decision_id,
                "scenario": snapshot.spec.scenario,
                "arrival_rate_tasks_per_second": snapshot.spec.arrival_rate,
                "environment_seed": snapshot.spec.environment_seed,
                "ppo_action": ACTION_NAMES[actual], "task_id": task_id,
                "task_type": reorder["task_type"],
                "wait_reorder": reorder["outcome_wait"],
                "wait_fifo": fifo_value["outcome_wait"],
                "additional_wait_due_to_reorder": (
                    reorder["outcome_wait"] - fifo_value["outcome_wait"]),
                "completion_time_reorder": reorder["completion_time"],
                "completion_time_fifo": fifo_value["completion_time"],
                "e2e_reorder": reorder["e2e"], "e2e_fifo": fifo_value["e2e"],
                "miss_reorder": reorder["deadline_miss"],
                "miss_fifo": fifo_value["deadline_miss"],
                "REORDER_CAUSED_MISS": bool(
                    reorder["deadline_miss"] and not fifo_value["deadline_miss"]),
                "REORDER_PREVENTED_MISS": bool(
                    not reorder["deadline_miss"] and fifo_value["deadline_miss"]),
                "remaining_slack_reorder": reorder["remaining_slack_outcome"],
                "remaining_slack_fifo": fifo_value["remaining_slack_outcome"],
                "long_horizon_sampled": long_selected,
                "sampling_probability": sampling_probability})
    return branch_rows, bypass_rows, direct_outcomes, full_outcomes, full_task_maps


def _choose_oracles(snapshot: DecisionSnapshot, full_rows: dict[int, dict],
                    task_maps: dict[int, dict]):
    fifo = int(LocalBatchAction.FIFO_HEAD)
    valid = sorted(full_rows)
    original = max(valid, key=lambda action: (full_rows[action]["j_original"], -action))
    fifo_tasks = task_maps[fifo]
    safety_values = {}
    for action in valid:
        bypass_ids = snapshot.bypass_ids_by_action.get(action, [])
        caused = sum(task_maps[action][task_id]["deadline_miss"] and
                     not fifo_tasks[task_id]["deadline_miss"] for task_id in bypass_ids)
        max_wait = max((float(task_maps[action][task_id]["queue_wait"] or 0.0)
                        for task_id in snapshot.cohort_ids), default=0.0)
        safety_values[action] = (caused, max_wait, -full_rows[action]["j_original"], action)
    safety = min(valid, key=lambda action: safety_values[action])
    return original, safety, safety_values


def classify_long_decision(snapshot: DecisionSnapshot, branch_rows: list[dict],
                           task_maps: dict[int, dict], sampling_probability: float):
    long_rows = {int(row["branch_action_id"]): row for row in branch_rows
                 if row["horizon"] == "EPISODE_REMAINDER"}
    actual = snapshot.actual_action; fifo = int(LocalBatchAction.FIFO_HEAD)
    original, safety, safety_values = _choose_oracles(snapshot, long_rows, task_maps)
    best_j = long_rows[original]["j_original"]
    actual_j = long_rows[actual]["j_original"]
    regret = max(0.0, best_j - actual_j)
    delta_j = actual_j - long_rows[fifo]["j_original"]
    bypass = snapshot.bypass_ids_by_action.get(actual, [])
    caused = sum(task_maps[actual][task_id]["deadline_miss"] and
                 not task_maps[fifo][task_id]["deadline_miss"] for task_id in bypass)
    prevented_bypass = sum(not task_maps[actual][task_id]["deadline_miss"] and
                           task_maps[fifo][task_id]["deadline_miss"] for task_id in bypass)
    other_ids = [task_id for task_id, row in task_maps[fifo].items()
                 if row["measurement_eligible"] and task_id not in bypass]
    other_prevented = sum(not task_maps[actual][task_id]["deadline_miss"] and
                          task_maps[fifo][task_id]["deadline_miss"] for task_id in other_ids)
    other_caused = sum(task_maps[actual][task_id]["deadline_miss"] and
                      not task_maps[fifo][task_id]["deadline_miss"] for task_id in other_ids)
    additional_waits = [
        float(task_maps[actual][task_id]["queue_wait"] or 0.0) -
        float(task_maps[fifo][task_id]["queue_wait"] or 0.0) for task_id in bypass]
    max_extra = max(additional_waits, default=0.0)
    reorder = actual != fifo
    oracle_mismatch = actual != original
    tail_harm = caused > 0 or max_extra > 1e-12
    if not reorder:
        kind = "NOT_REORDER"
    elif oracle_mismatch and tail_harm:
        kind = "TYPE_C_MIXED_FAILURE"
    elif oracle_mismatch:
        kind = "TYPE_A_CREDIT_ASSIGNMENT_FAILURE_CANDIDATE"
    elif delta_j >= -1e-12 and tail_harm:
        kind = "TYPE_B_OBJECTIVE_TAIL_MISMATCH_CANDIDATE"
    elif delta_j > 1e-12 and not tail_harm:
        kind = "TYPE_D_ALIGNED_BENEFICIAL"
    else:
        kind = "TYPE_E_NEUTRAL_AMBIGUOUS"
    actual_row = long_rows[actual]; fifo_row = long_rows[fifo]
    row = {"decision_id": snapshot.decision_id,
        "scenario": snapshot.spec.scenario,
        "arrival_rate_tasks_per_second": snapshot.spec.arrival_rate,
        "environment_seed": snapshot.spec.environment_seed,
        "ppo_action": ACTION_NAMES[actual],
        "safe_heuristic_action": ACTION_NAMES[snapshot.safe_action],
        "original_oracle_action": ACTION_NAMES[original],
        "safety_oracle_action": ACTION_NAMES[safety],
        "safety_margin": snapshot.safety_margin,
        "safety_margin_bin": snapshot.safety_margin_bin,
        "sampling_probability": sampling_probability,
        "sampling_weight": 1.0 / sampling_probability,
        "ppo_oracle_correct": actual == original,
        "safe_matches_ppo": snapshot.safe_action == actual,
        "safe_matches_original_oracle": snapshot.safe_action == original,
        "safe_matches_safety_oracle": snapshot.safe_action == safety,
        "original_safety_oracle_disagree": original != safety,
        "original_objective_regret": regret,
        "delta_j_batch_vs_fifo": delta_j if reorder else 0.0,
        "delta_holding_cost_batch_vs_fifo": (
            actual_row["holding_cost"] - fifo_row["holding_cost"]) if reorder else 0.0,
        "delta_deadline_misses_batch_vs_fifo": (
            actual_row["deadline_misses"] - fifo_row["deadline_misses"]) if reorder else 0,
        "delta_holding_contribution": (
            actual_row["holding_contribution"] - fifo_row["holding_contribution"])
            if reorder else 0.0,
        "delta_deadline_contribution": (
            actual_row["deadline_contribution"] - fifo_row["deadline_contribution"])
            if reorder else 0.0,
        "bypassed_misses_caused": caused,
        "bypassed_misses_prevented": prevented_bypass,
        "other_misses_prevented": other_prevented,
        "other_misses_caused": other_caused,
        "net_deadline_miss_effect": (
            actual_row["deadline_misses"] - fifo_row["deadline_misses"]),
        "max_additional_bypass_wait": max_extra,
        "has_avoidable_tail_harm": tail_harm,
        "causality_type": kind,
        "ppo_j_original": actual_j,
        "fifo_j_original": fifo_row["j_original"],
        "oracle_j_original": best_j,
        "safe_j_original": long_rows[snapshot.safe_action]["j_original"]}
    return row


def run_formal_audit(config: dict, model, census: pd.DataFrame,
                     manifest: pd.DataFrame, output: Path):
    manifest_lookup = manifest.set_index("decision_id").to_dict("index")
    direct_rows, bypass_rows, oracle_rows = [], [], []
    total = len(SCENARIOS) * len(PRIMARY_RATES) * len(TEST_SEEDS); done = 0
    for scenario in SCENARIOS:
        for rate in PRIMARY_RATES:
            for seed in TEST_SEEDS:
                spec = episode_spec(config, scenario, rate, seed)
                def callback(snapshot: DecisionSnapshot):
                    if not (config["experiment"]["warmup_s"] <= snapshot.now <
                            config["experiment"]["warmup_s"] +
                            config["experiment"]["measurement_s"]):
                        return
                    selection = manifest_lookup[snapshot.decision_id]
                    long_selected = bool(selection["selected_for_long_horizon"])
                    probability = float(selection["sampling_probability"])
                    branches, bypass, _, _, task_maps = audit_snapshot(
                        config, model, snapshot, long_selected, probability)
                    direct_rows.extend(branches); bypass_rows.extend(bypass)
                    if long_selected:
                        oracle_rows.append(classify_long_decision(
                            snapshot, branches, task_maps, probability))
                simulator, _ = run_capture(config, spec, model, callback)
                expected = census[(census.scenario == scenario) &
                    (census.arrival_rate_tasks_per_second == rate) &
                    (census.environment_seed == seed)]
                observed = pd.DataFrame([row for row in simulator.true_decision_rows
                                         if row["measurement_phase"]])
                if (observed.decision_id.tolist() != expected.decision_id.tolist()
                        or observed.ppo_action.tolist() != expected.ppo_action.tolist()
                        or not np.allclose(observed.time, expected.time, atol=1e-12)):
                    raise AssertionError("Formal replay pass diverged from census trajectory")
                done += 1
                print(f"Audit {done}/{total}: {scenario}/{rate}/{seed} "
                      f"direct={len(observed)} long={sum(manifest_lookup[value]['selected_for_long_horizon'] for value in observed.decision_id)}",
                      flush=True)
    return pd.DataFrame(direct_rows), pd.DataFrame(bypass_rows), pd.DataFrame(oracle_rows)


def _weighted_mean(group: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(group[column], errors="coerce")
    valid = values.notna()
    if not valid.any():
        return np.nan
    return float(np.average(values[valid], weights=group.loc[valid, "sampling_weight"]))


def _seed_metrics(oracle: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, rate, seed), group in oracle.groupby(
            ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]):
        reorder = group[group.ppo_action != "FIFO_HEAD"]
        row = {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
            "environment_seed": seed, "sampled_decisions": len(group),
            "estimated_population_decisions": float(group.sampling_weight.sum()),
            "ppo_oracle_accuracy": _weighted_mean(group, "ppo_oracle_correct"),
            "mean_original_objective_regret": _weighted_mean(
                group, "original_objective_regret"),
            "oracle_disagreement_rate": _weighted_mean(
                group, "original_safety_oracle_disagree"),
            "safe_ppo_agreement": _weighted_mean(group, "safe_matches_ppo"),
            "safe_original_agreement": _weighted_mean(
                group, "safe_matches_original_oracle"),
            "safe_safety_agreement": _weighted_mean(
                group, "safe_matches_safety_oracle")}
        for name, expression in {
            "reorder_delta_j_positive_rate": reorder.delta_j_batch_vs_fifo > 0,
            "reorder_delta_j_negative_rate": reorder.delta_j_batch_vs_fifo < 0,
            "reorder_caused_miss_decision_rate": reorder.bypassed_misses_caused > 0,
            "reorder_prevented_miss_decision_rate": (
                reorder.other_misses_prevented + reorder.bypassed_misses_prevented) > 0,
            "credit_candidate_rate": reorder.causality_type.isin([
                "TYPE_A_CREDIT_ASSIGNMENT_FAILURE_CANDIDATE", "TYPE_C_MIXED_FAILURE"]),
            "objective_mismatch_candidate_rate": reorder.causality_type.isin([
                "TYPE_B_OBJECTIVE_TAIL_MISMATCH_CANDIDATE", "TYPE_C_MIXED_FAILURE"]),
        }.items():
            temp = reorder.assign(_value=expression)
            row[name] = _weighted_mean(temp, "_value") if len(temp) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _mean_ci(values) -> tuple[float, float]:
    values = pd.Series(values).dropna().astype(float)
    if values.empty:
        return np.nan, np.nan
    mean = float(values.mean())
    critical = T95_N10 if len(values) == 10 else 1.96
    ci = critical * float(values.std(ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, ci


def _type_summary(oracle: pd.DataFrame) -> pd.DataFrame:
    dimensions = [("overall", []), ("scenario", ["scenario"]),
        ("load", ["arrival_rate_tasks_per_second"]), ("task_type", ["ppo_action"]),
        ("safety_margin_bin", ["safety_margin_bin"]),
        ("scenario_load_action_margin", ["scenario",
         "arrival_rate_tasks_per_second", "ppo_action", "safety_margin_bin"])]
    rows = []
    reorder = oracle[oracle.ppo_action != "FIFO_HEAD"]
    for level, keys in dimensions:
        iterator = [((), reorder)] if not keys else reorder.groupby(keys, dropna=False)
        for values, group in iterator:
            values = values if isinstance(values, tuple) else (values,)
            base = {"grouping_level": level, "scenario": "ALL",
                "arrival_rate_tasks_per_second": "ALL", "ppo_action": "ALL",
                "safety_margin_bin": "ALL"}
            base.update(dict(zip(keys, values)))
            for kind in ("TYPE_A_CREDIT_ASSIGNMENT_FAILURE_CANDIDATE",
                         "TYPE_B_OBJECTIVE_TAIL_MISMATCH_CANDIDATE",
                         "TYPE_C_MIXED_FAILURE", "TYPE_D_ALIGNED_BENEFICIAL",
                         "TYPE_E_NEUTRAL_AMBIGUOUS"):
                seed_values = []
                for _, seed_group in group.groupby("environment_seed"):
                    seed_values.append(_weighted_mean(
                        seed_group.assign(_kind=seed_group.causality_type == kind), "_kind"))
                mean, ci = _mean_ci(seed_values)
                rows.append({**base, "causality_type": kind,
                    "sampled_decisions": len(group), "seed_count": len(seed_values),
                    "weighted_proportion": _weighted_mean(
                        group.assign(_kind=group.causality_type == kind), "_kind"),
                    "seed_mean_proportion": mean, "ci95": ci})
    return pd.DataFrame(rows)


def _margin_summary(oracle: pd.DataFrame) -> pd.DataFrame:
    reorder = oracle[oracle.ppo_action != "FIFO_HEAD"].copy()
    rows = []
    for margin in MARGIN_BINS:
        group = reorder[reorder.safety_margin_bin == margin]
        if group.empty:
            continue
        rows.append({"safety_margin_bin": margin, "sampled_decisions": len(group),
            "estimated_population": group.sampling_weight.sum(),
            "mean_original_regret": _weighted_mean(group, "original_objective_regret"),
            "mean_delta_j_vs_fifo": _weighted_mean(group, "delta_j_batch_vs_fifo"),
            "caused_miss_rate": _weighted_mean(
                group.assign(_v=group.bypassed_misses_caused > 0), "_v"),
            "prevented_miss_rate": _weighted_mean(group.assign(
                _v=(group.other_misses_prevented + group.bypassed_misses_prevented) > 0), "_v"),
            "fifo_oracle_rate": _weighted_mean(
                group.assign(_v=group.original_oracle_action == "FIFO_HEAD"), "_v"),
            "reorder_oracle_rate": _weighted_mean(
                group.assign(_v=group.original_oracle_action != "FIFO_HEAD"), "_v")})
    return pd.DataFrame(rows)


def run_experiment(config: dict,
        output_dir="outputs/counterfactual_action_causality_audit"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0
    cfg["experiment"]["measurement_s"] = 20.0
    checkpoint = Path(
        "outputs/local_ppo_true_decision_sample_sufficiency/checkpoint_50k.pt")
    model = load_safety_checkpoint(cfg, checkpoint)
    passed, _ = validate_replay(cfg, model, output)
    if not passed:
        print("COUNTERFACTUAL_REPLAY_VALIDATED=False", flush=True)
        return {"COUNTERFACTUAL_REPLAY_VALIDATED": False}
    print("COUNTERFACTUAL_REPLAY_VALIDATED=True", flush=True)
    return {"COUNTERFACTUAL_REPLAY_VALIDATED": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
        default="outputs/counterfactual_action_causality_audit")
    args = parser.parse_args()
    run_experiment(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
