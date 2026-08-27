from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TracePoint:
    time: float
    value: float


class StepTrace:
    def __init__(self, points: Iterable[tuple[float, float]] | None, default: float):
        self.default = float(default)
        self.points = sorted((TracePoint(float(t), float(v)) for t, v in (points or [])), key=lambda p: p.time)

    def value_at(self, now: float) -> float:
        value = self.default
        for point in self.points:
            if point.time > now:
                break
            value = point.value
        return value


@dataclass
class ComputeCenter:
    center_id: str
    base_network_delay: float
    network_trace: StepTrace

    def current_network_delay(self, now: float) -> float:
        return self.network_trace.value_at(now)

