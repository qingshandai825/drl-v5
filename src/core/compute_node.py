from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from .network import StepTrace

if TYPE_CHECKING:
    from .task import Task


@dataclass
class ComputeNode:
    node_id: str
    center_id: str
    gpu_type: str
    supported_task_types: set[str]
    slowdown_trace: StepTrace
    queue: deque[Task] = field(default_factory=deque)
    current_task: Task | None = None
    current_finish_estimate: float | None = None
    busy_time: float = 0.0
    max_queue_depth: int = 0
    queue_depth_area: float = 0.0
    last_queue_event_time: float = 0.0
    assigned_count: int = 0

    @property
    def busy(self) -> bool:
        return self.current_task is not None

    @property
    def queue_depth(self) -> int:
        return len(self.queue)

    def slowdown_factor(self, now: float) -> float:
        return self.slowdown_trace.value_at(now)

    def estimated_backlog(self, now: float, estimator: Callable[[Task, "ComputeNode", float], float]) -> float:
        remaining = max(0.0, (self.current_finish_estimate or now) - now) if self.busy else 0.0
        return remaining + sum(estimator(task, self, now) for task in self.queue)
