from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn

from src.policies.ddqn import QNetwork
from .env import SchedulingEnv
from .replay_buffer import ReplayBuffer


class DDQNTrainer:
    def __init__(self, config: dict, seed: int | None = None):
        self.config = config
        self.params = config["ddqn"]
        self.seed = int(config["seed"] if seed is None else seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.steps = 0

    def _initialize(self, env: SchedulingEnv) -> None:
        hidden = list(self.params["hidden_sizes"])
        self.online = QNetwork(env.observation_space.shape[0], env.action_space.n, hidden)
        self.target = QNetwork(env.observation_space.shape[0], env.action_space.n, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(self.params["learning_rate"]))
        self.buffer = ReplayBuffer(int(self.params["replay_capacity"]), self.seed)

    def _epsilon(self) -> float:
        fraction = min(1.0, self.steps / max(1, int(self.params["epsilon_decay_steps"])))
        return float(self.params["epsilon_start"] + fraction *
                     (self.params["epsilon_end"] - self.params["epsilon_start"]))

    def _action(self, state, mask) -> int:
        valid = np.flatnonzero(mask)
        if self.rng.random() < self._epsilon():
            return int(self.rng.choice(valid))
        with torch.no_grad():
            q = self.online(torch.as_tensor(state).unsqueeze(0)).squeeze(0)
            q[~torch.as_tensor(mask, dtype=torch.bool)] = -torch.inf
            return int(q.argmax().item())

    def _learn(self) -> None:
        size = int(self.params["batch_size"])
        if len(self.buffer) < size:
            return
        batch = self.buffer.sample(size)
        states = torch.as_tensor(np.stack([x.state for x in batch]), dtype=torch.float32)
        actions = torch.as_tensor([x.action for x in batch], dtype=torch.long)
        rewards = torch.as_tensor([x.reward for x in batch], dtype=torch.float32)
        next_states = torch.as_tensor(np.stack([x.next_state for x in batch]), dtype=torch.float32)
        dones = torch.as_tensor([x.done for x in batch], dtype=torch.float32)
        masks = torch.as_tensor(np.stack([x.next_mask for x in batch]), dtype=torch.bool)
        current = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            online_next = self.online(next_states).masked_fill(~masks, -torch.inf)
            next_actions = online_next.argmax(dim=1)
            target_next = self.target(next_states).gather(1, next_actions[:, None]).squeeze(1)
            expected = rewards + float(self.params["gamma"]) * (1.0 - dones) * target_next
        loss = nn.functional.smooth_l1_loss(current, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        if self.steps % int(self.params["target_update_interval"]) == 0:
            self.target.load_state_dict(self.online.state_dict())

    def train(self, workload, network_trace=None, compute_trace=None, episodes: int | None = None) -> QNetwork:
        env = SchedulingEnv(self.config, workload, network_trace, compute_trace)
        self._initialize(env)
        for episode in range(int(episodes or self.params.get("train_episodes", 3))):
            state, info = env.reset(seed=self.seed + episode)
            done = False
            while not done:
                action = self._action(state, info["action_mask"])
                next_state, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                self.buffer.add(state, action, reward, next_state, done, next_info["action_mask"])
                state, info = next_state, next_info
                self.steps += 1
                self._learn()
        return self.online

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.online.state_dict(), "steps": self.steps, "seed": self.seed}, path)
