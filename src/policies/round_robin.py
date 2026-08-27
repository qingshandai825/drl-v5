from .base import Policy


class RoundRobinPolicy(Policy):
    name = "round_robin"

    def __init__(self) -> None:
        self.cursor = 0

    def reset(self) -> None:
        self.cursor = 0

    def select_node(self, task, simulator) -> int:
        valid = [i for i, allowed in enumerate(simulator.valid_node_mask(task)) if allowed]
        if not valid:
            raise ValueError(f"No node supports task type {task.task_type}")
        choice = valid[self.cursor % len(valid)]
        self.cursor += 1
        return choice

