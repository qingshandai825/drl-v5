from __future__ import annotations

from src.core.simulator import Simulator
from src.core.task import Task


def batch_aware_observation(simulator: Simulator, task: Task) -> dict:
    """Add Batch-opportunity features without changing FIFO or delivery state.

    In-flight tasks are discovered from task lifecycle fields.  They are visible
    to the scheduler but remain absent from every delivered FIFO queue.
    """
    observation = simulator.observe(task)
    batch_size = max(1, int(simulator.max_batch_size))
    for index, node in enumerate(simulator.nodes):
        tail = node.tail_same_type_run_length(task.task_type)
        in_flight = sum(
            1 for existing in simulator.tasks
            if existing.assigned_node_id == node.node_id
            and existing.node_arrival_time is None
            and existing.task_type == task.task_type
        )
        node_state = observation["nodes"][index]
        node_state.update({
            "network_delay": float(
                simulator.centers[node.center_id].current_network_delay(simulator.env.now)),
            "tail_same_type_run_length": int(tail),
            "tail_fill_ratio": min(float(tail) / batch_size, 1.0),
            "post_dispatch_tail_fill_ratio": min(float(tail + 1) / batch_size, 1.0),
            "same_type_inflight_committed_count": int(in_flight),
            "batch_aware_committed_tail_potential": min(
                float(tail + in_flight + 1) / batch_size, 1.0),
        })
    return observation
