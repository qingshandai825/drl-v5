from __future__ import annotations

from collections import deque, namedtuple
from collections import defaultdict
import random

Transition = namedtuple("Transition", "state action reward next_state done next_mask delta_t scenario load_ratio")

class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.items = deque(maxlen=capacity)
        self.rng = random.Random(seed)
    def add(self, *transition) -> None:
        self.items.append(Transition(*transition))
    def sample(self, size: int):
        return self.rng.sample(self.items, size)

    def sample_balanced(self, size: int, prior_counts=None):
        groups = defaultdict(list)
        for item in self.items:
            groups[(item.scenario, item.load_ratio)].append(item)
        keys = list(groups)
        cumulative = {key: int((prior_counts or {}).get(key, 0)) for key in keys}
        sampled = []
        for _ in range(size):
            minimum = min(cumulative.values())
            candidates = [key for key in keys if cumulative[key] == minimum]
            key = self.rng.choice(candidates)
            sampled.append(self.rng.choice(groups[key]))
            cumulative[key] += 1
        self.rng.shuffle(sampled)
        return sampled
    def __len__(self) -> int:
        return len(self.items)
