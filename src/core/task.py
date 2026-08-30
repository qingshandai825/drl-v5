from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Task:
    task_id: str
    task_type: str
    arrival_time: float
    slo_s: float
    measurement_eligible: bool = True
    assigned_center_id: str | None = None
    assigned_node_id: str | None = None
    dispatch_time: float | None = None
    node_arrival_time: float | None = None
    queue_enter_time: float | None = None
    original_fifo_sequence_number: int | None = None
    compute_start_time: float | None = None
    finish_time: float | None = None
    slo_missed: bool = False
    service_time_snapshot: float | None = None
    committed_service_estimate: float | None = None
    batch_size: int | None = None
    bypassed_count: int = 0
    total_bypassed_wait: float = 0.0
    max_continuous_bypass_time: float = 0.0
    _continuous_bypass_start: float | None = field(default=None, repr=False)

    @property
    def network_delay(self) -> float | None:
        if self.node_arrival_time is None or self.dispatch_time is None:
            return None
        return self.node_arrival_time - self.dispatch_time

    @property
    def queue_wait(self) -> float | None:
        if self.compute_start_time is None or self.node_arrival_time is None:
            return None
        return self.compute_start_time - self.node_arrival_time

    @property
    def compute_time(self) -> float | None:
        if self.finish_time is None or self.compute_start_time is None:
            return None
        return self.finish_time - self.compute_start_time

    @property
    def e2e_latency(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def slo_met(self) -> bool | None:
        if self.finish_time is None:
            return None
        return self.e2e_latency <= self.slo_s
