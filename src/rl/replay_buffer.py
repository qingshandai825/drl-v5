from __future__ import annotations

from collections import deque, namedtuple
import random

Transition = namedtuple("Transition", "state action reward next_state done next_mask delta_t")

class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.items = deque(maxlen=capacity)
        self.rng = random.Random(seed)
    def add(self, *transition) -> None:
        self.items.append(Transition(*transition))
    def sample(self, size: int):
        return self.rng.sample(self.items, size)
    def __len__(self) -> int:
        return len(self.items)
