from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.core.simulator import Simulator
    from src.core.task import Task


class Policy(ABC):
    name = "base"

    def reset(self) -> None:
        pass

    @abstractmethod
    def select_node(self, task: "Task", simulator: "Simulator") -> int:
        raise NotImplementedError

