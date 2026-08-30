from __future__ import annotations

from collections import Counter

from .base import Policy


class BatchAwareGreedyFIFO(Policy):
    """Batch-aware global routing with no local queue-control authority."""

    name = "batch_aware_greedy_fifo"

    def __init__(self, lambda_batch: float = 1.0):
        if float(lambda_batch) != 1.0:
            raise ValueError("This mechanism study freezes lambda_batch=1.0")
        self.lambda_batch = 1.0
        self.last_candidate_diagnostics: list[dict] = []

    def reset(self) -> None:
        self.last_candidate_diagnostics = []

    @staticmethod
    def _same_type_inflight(task, node, simulator) -> int:
        return sum(
            1 for existing in simulator.tasks
            if existing.assigned_node_id == node.node_id
            and existing.node_arrival_time is None
            and existing.task_type == task.task_type)

    def candidate_cost(self, task, simulator, node_index: int) -> dict:
        node = simulator.nodes[node_index]
        waiting = Counter(item.task_type for item in node.queue)[task.task_type]
        inflight = self._same_type_inflight(task, node, simulator)
        committed = int(waiting + inflight)
        batch_size = max(1, int(simulator.max_batch_size))
        t1 = float(simulator.base_service_time(task.task_type, node.gpu_type, 1))
        t4 = float(simulator.base_service_time(task.task_type, node.gpu_type, batch_size))
        per_task_saving = max(0.0, t1 - t4 / batch_size)
        fill_after = min(float(committed + 1) / batch_size, 1.0)
        batch_available = committed + 1 >= batch_size
        benefit = fill_after * per_task_saving
        network = float(simulator.centers[node.center_id].current_network_delay(
            simulator.env.now))
        backlog = float(simulator.committed_backlog(node_index))
        service = float(simulator.estimated_service_time(task, node))
        base_cost = network + backlog + service
        return {
            "node_index": node_index, "node_id": node.node_id,
            "same_type_waiting_count": int(waiting),
            "same_type_inflight_count": int(inflight),
            "same_type_committed_count": committed,
            "batch_available_after_dispatch": bool(batch_available),
            "batch_fill_ratio_after_dispatch": fill_after,
            "T1": t1, "T4": t4,
            "batch_per_task_saving": per_task_saving,
            "batch_routing_benefit": benefit,
            "network_delay": network, "committed_backlog": backlog,
            "estimated_service_time": service, "base_cost": base_cost,
            "cost": base_cost - self.lambda_batch * benefit,
        }

    def select_node(self, task, simulator) -> int:
        candidates = [self.candidate_cost(task, simulator, index)
                      for index, valid in enumerate(simulator.valid_node_mask(task)) if valid]
        self.last_candidate_diagnostics = candidates
        selected = min(candidates, key=lambda row: (row["cost"], row["node_id"]))
        return int(selected["node_index"])
