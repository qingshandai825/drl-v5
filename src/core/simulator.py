from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import simpy

from src.config import batch_benchmark_table
from src.metrics.collector import (build_batch_results, build_node_results,
                                   build_summary, build_task_results)
from src.workload.trace import WorkloadRecord

from .compute_node import BatchExecution, ComputeNode
from .network import ComputeCenter, StepTrace
from .task import Task


@dataclass
class SimulationResult:
    tasks: object
    nodes: object
    summary: dict
    holding_cost: float
    deadline_misses: int
    batches: object | None = None


def _group_trace(rows: Iterable[dict] | None, id_key: str, value_key: str) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for row in rows or []:
        grouped.setdefault(str(row[id_key]), []).append((float(row["time"]), float(row[value_key])))
    return grouped


class Simulator:
    """Single-action global-node discrete-event simulator.

    Network delay and slowdown are snapshotted at dispatch and compute start,
    respectively. Holding cost counts unfinished measurement tasks only.
    """

    def __init__(self, config: dict, workload: list[WorkloadRecord], policy=None,
                 network_trace: Iterable[dict] | None = None,
                 compute_trace: Iterable[dict] | None = None):
        self.config = config
        self.workload = list(workload)
        self.policy = policy
        self.env = simpy.Environment()
        self.arrival_store = simpy.Store(self.env)
        self.benchmarks = batch_benchmark_table(config)
        batch_config = config.get("batch", {})
        self.batch_enabled = bool(batch_config.get("enabled", False))
        configured_size = int(batch_config.get("max_batch_size", 4))
        if configured_size < 2 and self.batch_enabled:
            raise ValueError("enabled Batch requires max_batch_size >= 2")
        self.max_batch_size = configured_size if self.batch_enabled else 1
        self.warmup_s = float(config["experiment"]["warmup_s"])
        self.measurement_s = float(config["experiment"]["measurement_s"])
        self.measurement_end = self.warmup_s + self.measurement_s
        network = _group_trace(network_trace, "center_id", "network_delay_s")
        compute = _group_trace(compute_trace, "node_id", "slowdown_factor")
        self.centers: dict[str, ComputeCenter] = {}
        self.nodes: list[ComputeNode] = []
        normal = float(config["compute_dynamics"]["normal_factor"])
        for center_cfg in config["topology"]["centers"]:
            cid = str(center_cfg["center_id"])
            base = float(center_cfg["base_network_delay_s"])
            self.centers[cid] = ComputeCenter(cid, base, StepTrace(network.get(cid), base))
            for node_cfg in center_cfg["nodes"]:
                nid = str(node_cfg["node_id"])
                self.nodes.append(ComputeNode(nid, cid, str(node_cfg["gpu_type"]),
                                              set(node_cfg["supported_task_types"]),
                                              StepTrace(compute.get(nid), normal)))
        for node in self.nodes:
            for task_type in node.supported_task_types:
                sizes = {1, self.max_batch_size} if self.batch_enabled else {1}
                for batch_size in sizes:
                    if (task_type, node.gpu_type, batch_size) not in self.benchmarks:
                        raise ValueError(
                            f"Missing benchmark profile for {task_type}/{node.gpu_type}/"
                            f"batch_size={batch_size}")
        self.tasks: list[Task] = []
        self.unfinished_measurement = 0
        self.active_tasks = 0
        self.last_count_event_time = 0.0
        self.holding_cost = 0.0
        self.deadline_misses = 0
        self.generation_done = False
        self.done_event = self.env.event()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for node in self.nodes:
            node._wake = simpy.Store(self.env)
            self.env.process(self._node_worker(node))
        self.env.process(self._generate_arrivals())
        if self.policy is not None:
            self.policy.reset()
            self.env.process(self._policy_dispatcher())

    def valid_node_mask(self, task: Task) -> np.ndarray:
        return np.asarray([task.task_type in node.supported_task_types for node in self.nodes], dtype=bool)

    def base_service_time(self, task_type: str, gpu_type: str, batch_size: int = 1) -> float:
        try:
            return self.benchmarks[(task_type, gpu_type, int(batch_size))]
        except KeyError as exc:
            raise ValueError(
                f"Missing benchmark profile for {task_type}/{gpu_type}/batch_size={batch_size}"
            ) from exc

    def estimated_service_time(self, task: Task, node: ComputeNode, now: float | None = None) -> float:
        now = self.env.now if now is None else now
        return self.base_service_time(task.task_type, node.gpu_type) * node.slowdown_factor(now)

    def committed_backlog(self, node_index: int) -> float:
        node = self.nodes[node_index]
        return node.committed_backlog(self.env.now, self.estimated_service_time)

    def estimated_cost(self, task: Task, node_index: int) -> float:
        node = self.nodes[node_index]
        return (self.centers[node.center_id].current_network_delay(self.env.now)
                + self.committed_backlog(node_index) + self.estimated_service_time(task, node))

    def observe(self, task: Task) -> dict:
        return {
            "task_type": task.task_type, "normalized_slo": task.slo_s,
            "center_network_delays": [self.centers[c].current_network_delay(self.env.now) for c in self.centers],
            "nodes": [{"gpu_type": n.gpu_type, "slowdown_factor": n.slowdown_factor(self.env.now),
                       "queue_depth": n.queue_depth, "committed_backlog": self.committed_backlog(i),
                       "in_flight_count": n.in_flight_count,
                       "busy": n.busy} for i, n in enumerate(self.nodes)],
            "action_mask": self.valid_node_mask(task),
        }

    def dispatch(self, task: Task, node_index: int) -> None:
        if not 0 <= node_index < len(self.nodes) or not self.valid_node_mask(task)[node_index]:
            raise ValueError(f"Invalid node action {node_index} for {task.task_type}")
        node = self.nodes[node_index]
        task.assigned_center_id = node.center_id
        task.assigned_node_id = node.node_id
        task.dispatch_time = self.env.now
        node.assigned_count += int(task.measurement_eligible)
        committed = self.estimated_service_time(task, node)
        task.committed_service_estimate = committed
        node.in_flight_workload += committed
        node.in_flight_count += 1
        delay = self.centers[node.center_id].current_network_delay(self.env.now)
        self.env.process(self._network_delivery(task, node, delay))

    def reward_totals(self) -> tuple[float, int]:
        self._advance_holding_cost(self.env.now)
        return self.holding_cost, self.deadline_misses

    def _advance_holding_cost(self, now: float) -> None:
        self.holding_cost += self.unfinished_measurement * (now - self.last_count_event_time)
        self.last_count_event_time = now

    def _generate_arrivals(self):
        for record in self.workload:
            if record.arrival_time > self.measurement_end:
                break
            yield self.env.timeout(max(0.0, record.arrival_time - self.env.now))
            eligible = self.warmup_s <= self.env.now < self.measurement_end
            task = Task(record.task_id, record.task_type, self.env.now, record.slo_s, eligible)
            self.tasks.append(task)
            self.active_tasks += 1
            if eligible:
                self._advance_holding_cost(self.env.now)
                self.unfinished_measurement += 1
                self.env.process(self._deadline(task))
            yield self.arrival_store.put(task)
        self.generation_done = True
        self._maybe_finish()

    def _policy_dispatcher(self):
        while True:
            task = yield self.arrival_store.get()
            self.dispatch(task, self.policy.select_node(task, self))

    def _network_delivery(self, task: Task, node: ComputeNode, delay: float):
        yield self.env.timeout(delay)
        task.node_arrival_time = self.env.now
        node.in_flight_workload = max(0.0, node.in_flight_workload -
                                      float(task.committed_service_estimate or 0.0))
        node.in_flight_count -= 1
        self._advance_node_queue_area(node, self.env.now)
        node.queue.append(task)
        node.max_queue_depth = max(node.max_queue_depth, node.queue_depth)
        yield node._wake.put(True)

    def _node_worker(self, node: ComputeNode):
        while True:
            yield node._wake.get()
            if node.busy or not node.queue:
                continue
            self._advance_node_queue_area(node, self.env.now)
            batch = node.pop_next_execution_unit(self.max_batch_size)
            node.current_batch = batch
            start = self.env.now
            for task in batch:
                task.compute_start_time = start
                task.batch_size = len(batch)
            service = (self.base_service_time(batch[0].task_type, node.gpu_type, len(batch))
                       * node.slowdown_factor(start))
            for task in batch:
                task.service_time_snapshot = service
            node.current_finish_estimate = start + service
            yield self.env.timeout(service)
            finish = self.env.now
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
            if node.queue:
                yield node._wake.put(True)
            self._maybe_finish()

    def _deadline(self, task: Task):
        yield self.env.timeout(max(0.0, task.arrival_time + task.slo_s - self.env.now))
        if task.finish_time is None and not task.slo_missed:
            task.slo_missed = True
            self.deadline_misses += 1

    def _advance_node_queue_area(self, node: ComputeNode, now: float) -> None:
        interval_start = max(node.last_queue_event_time, self.warmup_s)
        interval_end = min(now, self.measurement_end)
        if interval_end > interval_start:
            node.queue_depth_area += node.queue_depth * (interval_end - interval_start)
        node.last_queue_event_time = now

    def _maybe_finish(self) -> None:
        if self.generation_done and self.active_tasks == 0 and not self.done_event.triggered:
            self._advance_holding_cost(self.env.now)
            self.done_event.succeed()

    def run(self, arrival_rate: float | None = None, load_ratio: float | None = None,
            lambda_ref_rr: float | None = None, scenario: str | None = None) -> SimulationResult:
        if self.policy is None:
            raise ValueError("run() requires a policy")
        self.start()
        self.env.run(until=self.done_event)
        for node in self.nodes:
            self._advance_node_queue_area(node, self.env.now)
        task_frame = build_task_results(self.tasks)
        node_frame = build_node_results(self.nodes, self.measurement_s)
        batch_frame = build_batch_results(self.nodes)
        rate = float(arrival_rate if arrival_rate is not None else self.config["workload"]["arrival_rate"])
        summary = build_summary(task_frame, node_frame, rate, self.policy.name, self.measurement_s,
                                load_ratio, lambda_ref_rr, scenario,
                                max(0.0, self.env.now - self.measurement_end),
                                batch_frame, self.max_batch_size)
        return SimulationResult(task_frame, node_frame, summary, self.holding_cost,
                                self.deadline_misses, batch_frame)
