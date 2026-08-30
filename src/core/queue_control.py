from __future__ import annotations

from collections import Counter, deque
from enum import IntEnum
from typing import Callable, Iterable

import numpy as np

from src.metrics.collector import build_task_results
from src.workload.trace import WorkloadRecord

from .compute_node import BatchExecution, ComputeNode
from .simulator import SimulationResult, Simulator
from .task import Task


class LocalBatchAction(IntEnum):
    FIFO_HEAD = 0
    RESNET_BATCH = 1
    BERT_BATCH = 2


ACTION_TASK_TYPE = {
    LocalBatchAction.RESNET_BATCH: "resnet",
    LocalBatchAction.BERT_BATCH: "bert",
}


class QueueControlSimulator(Simulator):
    """Simulator with a second, GPU-ready local queue-control decision epoch.

    Global policies retain node-selection authority.  In ``fifo`` mode local
    action is fixed to FIFO_HEAD.  ``batch_reorder`` additionally permits only
    extraction of the earliest full B tasks of one type.
    """

    MODES = ("fifo", "batch_reorder")

    def __init__(self, config: dict, workload: list[WorkloadRecord], policy=None,
                 network_trace: Iterable[dict] | None = None,
                 compute_trace: Iterable[dict] | None = None,
                 queue_control_mode: str | None = None,
                 local_controller: Callable[[dict, np.ndarray], int] | None = None):
        super().__init__(config, workload, policy, network_trace, compute_trace)
        batch_config = config.get("batch", {})
        self.queue_control_mode = str(
            queue_control_mode or batch_config.get("queue_control_mode", "fifo"))
        if self.queue_control_mode not in self.MODES:
            raise ValueError(f"queue_control_mode must be one of {self.MODES}")
        if self.queue_control_mode == "batch_reorder" and not self.batch_enabled:
            raise ValueError("batch_reorder requires batch.enabled=true")
        self.local_controller = local_controller
        self.starvation_threshold_s = float(
            batch_config.get("starvation_threshold_s", 0.100))
        self._fifo_sequences = {node.node_id: 0 for node in self.nodes}
        self.local_decision_trace: list[dict] = []
        self.reorder_batch_count = 0
        self.reorder_batch_task_count = 0
        self.fifo_batch_count = 0

    def observe(self, task: Task) -> dict:
        observation = super().observe(task)
        for index, node in enumerate(self.nodes):
            counts = Counter(item.task_type for item in node.queue)
            observation["nodes"][index].update({
                "waiting_resnet_count": int(counts["resnet"]),
                "waiting_bert_count": int(counts["bert"]),
                "resnet_batch_available": counts["resnet"] >= self.max_batch_size,
                "bert_batch_available": counts["bert"] >= self.max_batch_size,
                "fifo_head_type": node.queue[0].task_type if node.queue else None,
            })
        return observation

    def local_action_mask(self, node_index: int) -> np.ndarray:
        node = self.nodes[node_index]
        if node.busy or not node.queue:
            return np.zeros(3, dtype=bool)
        mask = np.asarray([True, False, False], dtype=bool)
        if self.queue_control_mode == "batch_reorder":
            counts = Counter(task.task_type for task in node.queue)
            mask[LocalBatchAction.RESNET_BATCH] = counts["resnet"] >= self.max_batch_size
            mask[LocalBatchAction.BERT_BATCH] = counts["bert"] >= self.max_batch_size
        return mask

    def local_observation(self, node_index: int) -> dict:
        node = self.nodes[node_index]
        now = float(self.env.now)
        by_type = {
            kind: [task for task in node.queue if task.task_type == kind]
            for kind in ("resnet", "bert")
        }

        def oldest_wait(kind: str) -> float:
            values = by_type[kind]
            return 0.0 if not values else max(
                0.0, now - float(values[0].queue_enter_time
                                 if values[0].queue_enter_time is not None
                                 else values[0].node_arrival_time or now))

        def minimum_slack(kind: str) -> float:
            values = by_type[kind]
            return 0.0 if not values else min(
                float(task.arrival_time + task.slo_s - now) for task in values)

        head = node.queue[0] if node.queue else None
        head_enter = (head.queue_enter_time if head and head.queue_enter_time is not None
                      else head.node_arrival_time if head else None)
        mask = self.local_action_mask(node_index)
        return {
            "waiting_resnet_count": len(by_type["resnet"]),
            "waiting_bert_count": len(by_type["bert"]),
            "oldest_resnet_wait": oldest_wait("resnet"),
            "oldest_bert_wait": oldest_wait("bert"),
            "minimum_resnet_slack": minimum_slack("resnet"),
            "minimum_bert_slack": minimum_slack("bert"),
            "fifo_head_type": None if head is None else head.task_type,
            "fifo_head_wait": 0.0 if head is None else max(0.0, now - float(head_enter)),
            "fifo_head_slack": 0.0 if head is None else float(
                head.arrival_time + head.slo_s - now),
            "resnet_batch_available": bool(mask[LocalBatchAction.RESNET_BATCH]),
            "bert_batch_available": bool(mask[LocalBatchAction.BERT_BATCH]),
            "gpu_type": node.gpu_type,
            "slowdown_factor": float(node.slowdown_factor(now)),
            "current_time": now,
        }

    @staticmethod
    def _parse_action(action) -> LocalBatchAction:
        if isinstance(action, str):
            return LocalBatchAction[action]
        return LocalBatchAction(int(action))

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        if self.queue_control_mode == "fifo":
            return LocalBatchAction.FIFO_HEAD
        mask = self.local_action_mask(node_index)
        if self.local_controller is None:
            return LocalBatchAction.FIFO_HEAD
        action = self._parse_action(self.local_controller(
            self.local_observation(node_index), mask.copy()))
        if not mask[action]:
            raise ValueError(f"Invalid local action {action.name} for node {node_index}")
        return action

    def select_execution_unit(self, node_index: int,
                              action: LocalBatchAction | int | str | None = None) -> list[Task]:
        node = self.nodes[node_index]
        mask = self.local_action_mask(node_index)
        if not mask.any():
            return []
        selected_action = self._controller_action(node_index) if action is None else self._parse_action(action)
        if not mask[selected_action]:
            raise ValueError(f"Invalid local action {selected_action.name}")
        before = list(node.queue)
        if selected_action == LocalBatchAction.FIFO_HEAD:
            execution = node.pop_next_execution_unit(self.max_batch_size)
            if len(execution) == self.max_batch_size:
                self.fifo_batch_count += 1
        else:
            task_type = ACTION_TASK_TYPE[selected_action]
            selected = [task for task in before if task.task_type == task_type][
                :self.max_batch_size]
            selected_ids = {id(task) for task in selected}
            last_sequence = max(int(task.original_fifo_sequence_number or 0)
                                for task in selected)
            remaining = [task for task in before if id(task) not in selected_ids]
            node.queue = deque(remaining)
            execution = selected
            for task in remaining:
                sequence = int(task.original_fifo_sequence_number or 0)
                if sequence < last_sequence:
                    task.bypassed_count += 1
                    if task._continuous_bypass_start is None:
                        task._continuous_bypass_start = float(self.env.now)
            self.reorder_batch_count += 1
            self.reorder_batch_task_count += len(execution)
        self.local_decision_trace.append({
            "event": "LOCAL_BATCH_DECISION", "time": float(self.env.now),
            "node_id": node.node_id, "mode": self.queue_control_mode,
            "action": selected_action.name, "action_mask": mask.tolist(),
            "queue_before": [task.task_id for task in before],
            "execution_unit": [task.task_id for task in execution],
            "queue_after": [task.task_id for task in node.queue],
        })
        return execution

    def _network_delivery(self, task: Task, node: ComputeNode, delay: float):
        yield self.env.timeout(delay)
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
        yield node._wake.put(True)

    def _finalize_bypass_wait(self, task: Task, start: float) -> None:
        if task._continuous_bypass_start is None:
            return
        duration = max(0.0, start - task._continuous_bypass_start)
        task.total_bypassed_wait += duration
        task.max_continuous_bypass_time = max(task.max_continuous_bypass_time, duration)
        task._continuous_bypass_start = None

    def _node_worker(self, node: ComputeNode):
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
            if node.queue:
                yield node._wake.put(True)
            self._maybe_finish()

    def _queue_metrics(self) -> dict:
        measured = [task for task in self.tasks
                    if task.measurement_eligible and task.finish_time is not None]
        bypassed = [task for task in measured if task.bypassed_count > 0]
        bypass_waits = np.asarray([task.total_bypassed_wait for task in bypassed], dtype=float)
        queue_waits = np.asarray([float(task.queue_wait or 0.0) for task in measured], dtype=float)
        return {
            "reorder_batch_count": self.reorder_batch_count,
            "reorder_batch_task_count": self.reorder_batch_task_count,
            "fifo_batch_count": self.fifo_batch_count,
            "bypassed_task_count": len(bypassed),
            "mean_bypassed_wait": float(bypass_waits.mean()) if len(bypass_waits) else 0.0,
            "p95_bypassed_wait": float(np.percentile(bypass_waits, 95)) if len(bypass_waits) else 0.0,
            "max_bypassed_wait": float(bypass_waits.max()) if len(bypass_waits) else 0.0,
            "bypassed_task_violation_rate": (
                float(np.mean([task.slo_missed for task in bypassed])) if bypassed else 0.0),
            "max_task_wait": float(queue_waits.max()) if len(queue_waits) else 0.0,
            "starvation_count": int(np.sum(queue_waits >= self.starvation_threshold_s)),
        }

    def run(self, arrival_rate: float | None = None, load_ratio: float | None = None,
            lambda_ref_rr: float | None = None, scenario: str | None = None) -> SimulationResult:
        result = super().run(arrival_rate, load_ratio, lambda_ref_rr, scenario)
        lookup = {task.task_id: task for task in self.tasks}
        for column in ("queue_enter_time", "original_fifo_sequence_number", "bypassed_count",
                       "total_bypassed_wait", "max_continuous_bypass_time"):
            result.tasks[column] = [getattr(lookup[task_id], column)
                                    for task_id in result.tasks.task_id]
        result.summary.update(self._queue_metrics())
        result.summary["queue_control_mode"] = self.queue_control_mode
        return result
