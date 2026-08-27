from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import simpy

from src.config import benchmark_table
from src.metrics.collector import build_node_results, build_summary, build_task_results
from src.workload.trace import WorkloadRecord

from .compute_node import ComputeNode
from .network import ComputeCenter, StepTrace
from .task import Task


@dataclass
class SimulationResult:
    tasks: object
    nodes: object
    summary: dict
    holding_cost: float
    deadline_misses: int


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
        self.benchmarks = benchmark_table(config)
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
            node._wake = simpy.Store(self.env)  # internal one-worker signal queue
            self.env.process(self._node_worker(node))
        self.env.process(self._generate_arrivals())
        if self.policy is not None:
            self.policy.reset()
            self.env.process(self._policy_dispatcher())

    def valid_node_mask(self, task: Task) -> np.ndarray:
        return np.asarray([task.task_type in node.supported_task_types for node in self.nodes], dtype=bool)

    def base_service_time(self, task_type: str, gpu_type: str) -> float:
        try:
            return self.benchmarks[(task_type, gpu_type)]
        except KeyError as exc:
            raise ValueError(f"Missing batch=1 benchmark for {task_type}/{gpu_type}") from exc

    def estimated_service_time(self, task: Task, node: ComputeNode, now: float | None = None) -> float:
        now = self.env.now if now is None else now
        return self.base_service_time(task.task_type, node.gpu_type) * node.slowdown_factor(now)

    def estimated_backlog(self, node_index: int) -> float:
        node = self.nodes[node_index]
        return node.estimated_backlog(self.env.now, self.estimated_service_time)

    def estimated_cost(self, task: Task, node_index: int) -> float:
        node = self.nodes[node_index]
        return (self.centers[node.center_id].current_network_delay(self.env.now)
                + self.estimated_backlog(node_index) + self.estimated_service_time(task, node))

    def observe(self, task: Task) -> dict:
        return {
            "task_type": task.task_type, "normalized_slo": task.slo_s,
            "center_network_delays": [self.centers[c].current_network_delay(self.env.now) for c in self.centers],
            "nodes": [{"gpu_type": n.gpu_type, "slowdown_factor": n.slowdown_factor(self.env.now),
                       "queue_depth": n.queue_depth, "estimated_backlog": self.estimated_backlog(i),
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
            task = node.queue.popleft()
            node.current_task = task
            task.compute_start_time = self.env.now
            service = self.estimated_service_time(task, node)
            task.service_time_snapshot = service
            node.current_finish_estimate = self.env.now + service
            start = self.env.now
            yield self.env.timeout(service)
            task.finish_time = self.env.now
            overlap = max(0.0, min(self.env.now, self.measurement_end) - max(start, self.warmup_s))
            node.busy_time += overlap
            node.current_task = None
            node.current_finish_estimate = None
            self.active_tasks -= 1
            if task.measurement_eligible:
                self._advance_holding_cost(self.env.now)
                self.unfinished_measurement -= 1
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
        rate = float(arrival_rate if arrival_rate is not None else self.config["workload"]["arrival_rate"])
        summary = build_summary(task_frame, node_frame, rate, self.policy.name, self.measurement_s,
                                load_ratio, lambda_ref_rr, scenario,
                                max(0.0, self.env.now - self.measurement_end))
        return SimulationResult(task_frame, node_frame, summary, self.holding_cost, self.deadline_misses)
