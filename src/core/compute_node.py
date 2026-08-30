from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from .network import StepTrace

if TYPE_CHECKING:
    from .task import Task


@dataclass(frozen=True)
class BatchExecution:
    batch_size: int
    task_type: str
    node_id: str
    gpu_type: str
    batch_start_time: float
    batch_finish_time: float
    task_ids: tuple[str, ...]
    measurement_task_count: int


@dataclass
class ComputeNode:
    node_id: str
    center_id: str
    gpu_type: str
    supported_task_types: set[str]
    slowdown_trace: StepTrace
    queue: deque[Task] = field(default_factory=deque)
    current_batch: list[Task] = field(default_factory=list)
    batch_history: list[BatchExecution] = field(default_factory=list)
    current_finish_estimate: float | None = None
    busy_time: float = 0.0
    max_queue_depth: int = 0
    queue_depth_area: float = 0.0
    last_queue_event_time: float = 0.0
    assigned_count: int = 0
    in_flight_workload: float = 0.0
    in_flight_count: int = 0
    in_flight_task_type_counts: dict[str, int] = field(default_factory=dict)

    @property
    def busy(self) -> bool:
        return bool(self.current_batch)

    @property
    def queue_depth(self) -> int:
        return len(self.queue)

    def slowdown_factor(self, now: float) -> float:
        return self.slowdown_trace.value_at(now)

    def committed_backlog(self, now: float, estimator: Callable[[Task, "ComputeNode", float], float]) -> float:
        remaining = max(0.0, (self.current_finish_estimate or now) - now) if self.busy else 0.0
        queued = sum(estimator(task, self, now) for task in self.queue)
        return remaining + queued + self.in_flight_workload

    def tail_same_type_run_length(self, task_type: str) -> int:
        """Count a same-type suffix in the delivered FIFO queue only."""
        count = 0
        for task in reversed(self.queue):
            if task.task_type != task_type:
                break
            count += 1
        return count

    def same_type_in_flight_count(self, task_type: str) -> int:
        return int(self.in_flight_task_type_counts.get(task_type, 0))

    def pop_next_execution_unit(self, max_batch_size: int) -> list[Task]:
        """Pop exactly the FIFO head, or a full same-type FIFO prefix batch."""
        if not self.queue:
            return []
        size = int(max_batch_size)
        if size > 1 and len(self.queue) >= size:
            prefix = [self.queue[index] for index in range(size)]
            if all(task.task_type == prefix[0].task_type for task in prefix):
                return [self.queue.popleft() for _ in range(size)]
        return [self.queue.popleft()]
