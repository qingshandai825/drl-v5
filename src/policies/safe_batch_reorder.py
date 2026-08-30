from __future__ import annotations

from src.core.queue_control import ACTION_TASK_TYPE, LocalBatchAction


class SafeBatchReorderHeuristic:
    """Transparent local controller: full-B saving subject to immediate SLO safety."""

    def __init__(self):
        self.decision_trace: list[dict] = []

    def reset(self) -> None:
        self.decision_trace = []

    def _candidate(self, simulator, node_index: int, action: LocalBatchAction) -> dict:
        node = simulator.nodes[node_index]
        task_type = ACTION_TASK_TYPE[action]
        queue = list(node.queue)
        selected_indices = [index for index, task in enumerate(queue)
                            if task.task_type == task_type][:simulator.max_batch_size]
        last_index = selected_indices[-1]
        selected_set = set(selected_indices)
        bypassed = [task for index, task in enumerate(queue[:last_index + 1])
                    if index not in selected_set]
        t1 = float(simulator.base_service_time(task_type, node.gpu_type, 1))
        t4 = float(simulator.base_service_time(
            task_type, node.gpu_type, simulator.max_batch_size))
        batch_service = t4 * float(node.slowdown_factor(simulator.env.now))
        slacks = [float(task.arrival_time + task.slo_s - simulator.env.now)
                  for task in bypassed]
        immediate_risk = any(slack <= batch_service for slack in slacks)
        oldest_wait = max(
            (float(simulator.env.now - (task.queue_enter_time
                                        if task.queue_enter_time is not None
                                        else task.node_arrival_time or simulator.env.now))
             for task in queue if task.task_type == task_type), default=0.0)
        return {
            "action": action, "task_type": task_type,
            "batch_compute_saving": max(0.0, 4.0 * t1 - t4),
            "batch_service_time": batch_service,
            "bypassed_task_ids": [task.task_id for task in bypassed],
            "minimum_bypassed_slack": min(slacks) if slacks else float("inf"),
            "immediate_deadline_risk": immediate_risk,
            "oldest_type_wait": oldest_wait,
        }

    def select_action(self, simulator, node_index: int) -> LocalBatchAction:
        mask = simulator.local_action_mask(node_index)
        candidates = [self._candidate(simulator, node_index, action)
                      for action in (LocalBatchAction.RESNET_BATCH,
                                     LocalBatchAction.BERT_BATCH)
                      if mask[action]]
        safe = [candidate for candidate in candidates
                if not candidate["immediate_deadline_risk"]]
        if not safe:
            selected = LocalBatchAction.FIFO_HEAD
        else:
            # Fixed final task-type order is ResNet before BERT.
            order = {"resnet": 0, "bert": 1}
            winner = min(safe, key=lambda row: (
                -row["batch_compute_saving"], -row["oldest_type_wait"],
                order[row["task_type"]]))
            selected = winner["action"]
        self.decision_trace.append({
            "time": float(simulator.env.now), "node_index": node_index,
            "action_mask": mask.tolist(), "selected_action": selected.name,
            "candidates": candidates,
        })
        return selected
