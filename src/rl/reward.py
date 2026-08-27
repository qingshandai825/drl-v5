from dataclasses import dataclass


@dataclass
class HoldingCostTracker:
    unfinished: int = 0
    last_time: float = 0.0
    cost: float = 0.0

    def update(self, now: float, unfinished: int | None = None) -> float:
        self.cost += self.unfinished * (now - self.last_time)
        self.last_time = now
        if unfinished is not None:
            self.unfinished = unfinished
        return self.cost

