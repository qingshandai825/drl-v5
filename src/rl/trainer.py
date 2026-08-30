from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.experiments.scenarios import build_scenario
from src.policies.ddqn import QNetwork
from src.workload.trace import generate_workload_trace
from .env import SchedulingEnv
from .replay_buffer import ReplayBuffer


class DDQNTrainer:
    """One-step Double DQN trainer with independent trace per episode.

    ``delta_t`` is stored in replay for future SMDP discounting but gamma=0.99 is
    intentionally time-independent in formal_v1.
    """

    def __init__(self, config: dict, seed: int | None = None):
        self.config = config
        self.params = config["ddqn"]
        self.seed = int(config["seed"] if seed is None else seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.steps = 0
        self.epsilon_decay_steps = 1
        self.training_log = pd.DataFrame()
        self.sampled_counts = Counter()

    def _initialize(self, env: SchedulingEnv) -> None:
        hidden = list(self.params["hidden_sizes"])
        self.online = QNetwork(env.observation_space.shape[0], env.action_space.n, hidden)
        self.target = QNetwork(env.observation_space.shape[0], env.action_space.n, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(self.params["learning_rate"]))
        self.buffer = ReplayBuffer(int(self.params["replay_capacity"]), self.seed)

    def _epsilon(self) -> float:
        fraction = min(1.0, self.steps / max(1, self.epsilon_decay_steps))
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

    def _learn(self) -> float | None:
        size = int(self.params["batch_size"])
        if len(self.buffer) < size:
            return None
        batch = self.buffer.sample_balanced(size, self.sampled_counts)
        self.sampled_counts.update((item.scenario, item.load_ratio) for item in batch)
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
        return float(loss.item())

    def _run_episode(self, env: SchedulingEnv, scenario: str, load_ratio: float) -> dict:
        state, info = env.reset(seed=self.seed + self.steps)
        done = False
        rewards = []
        losses = []
        episode_steps = 0
        while not done:
            action = self._action(state, info["action_mask"])
            next_state, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated
            self.buffer.add(state, action, reward, next_state, done, next_info["action_mask"],
                            float(next_info["delta_t"]), scenario, float(load_ratio))
            state, info = next_state, next_info
            rewards.append(float(reward))
            self.steps += 1
            episode_steps += 1
            if self.steps % int(self.params.get("learning_frequency", 1)) == 0:
                loss = self._learn()
                if loss is not None:
                    losses.append(loss)
        return {
            "steps": episode_steps,
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "holding_cost": float(env.sim.holding_cost),
            "deadline_misses": int(env.sim.deadline_misses),
            "loss": float(np.mean(losses)) if losses else None,
        }

    def train_curriculum(self, lambda_ref_rr: float, output_dir: str | Path,
                         episodes: int | None = None, scenario_windows: dict | None = None):
        episode_count = int(episodes or self.params["train_episodes"])
        ratios = list(map(float, self.params["train_load_ratios"]))
        scenarios = list(self.params["train_scenarios"])
        seed_start = int(self.params["train_seed_start"])
        duration = float(self.config["experiment"]["warmup_s"] +
                         self.config["experiment"]["measurement_s"])
        selections: list[tuple[str, float]] = []
        while len(selections) < episode_count:
            scenario_cycle = list(self.rng.permutation(scenarios))
            ratio_cycle = list(self.rng.permutation(ratios))
            selections.extend((str(s), float(r)) for s, r in zip(scenario_cycle, ratio_cycle))
        plan = []
        for episode, (scenario, ratio) in enumerate(selections[:episode_count]):
            seed = seed_start + episode
            rate = lambda_ref_rr * ratio
            workload = generate_workload_trace(rate, duration, self.config["workload"]["task_mix"],
                                               self.config["workload"]["slo_s"], seed)
            network, compute, metadata = build_scenario(self.config, scenario, seed, scenario_windows)
            plan.append((episode, seed, ratio, rate, scenario, workload, network, compute, metadata))
        total_training_steps = sum(len(item[5]) for item in plan)
        self.epsilon_decay_steps = max(1, int(total_training_steps *
                                              float(self.params["epsilon_decay_fraction"])))
        first = plan[0]
        self._initialize(SchedulingEnv(self.config, first[5], first[6], first[7]))
        logs = []
        for episode, seed, ratio, rate, scenario, workload, network, compute, _ in plan:
            metrics = self._run_episode(SchedulingEnv(self.config, workload, network, compute),
                                        scenario, ratio)
            logs.append({"episode": episode + 1, "workload_seed": seed, "scenario": scenario,
                         "load_ratio": ratio, "actual_arrival_rate": rate,
                         **metrics, "total_steps": self.steps, "epsilon": self._epsilon()})
            print(f"DDQN episode {episode + 1}/{episode_count}: scenario={scenario} "
                  f"load={ratio:g} steps={self.steps} epsilon={self._epsilon():.4f} "
                  f"misses={metrics['deadline_misses']} loss={metrics['loss']}", flush=True)
        self.training_log = pd.DataFrame(logs)
        self.training_log["holding_cost_per_step"] = (
            self.training_log.holding_cost / self.training_log.steps.clip(lower=1))
        self.training_log["deadline_miss_rate"] = (
            self.training_log.deadline_misses / self.training_log.steps.clip(lower=1))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.training_log.to_csv(out / "training_log.csv", index=False)
        replay_counts = Counter((item.scenario, item.load_ratio) for item in self.buffer.items)
        replay_total = max(1, sum(replay_counts.values()))
        sampled_total = max(1, sum(self.sampled_counts.values()))
        distribution_keys = sorted(set(replay_counts) | set(self.sampled_counts))
        replay_distribution = pd.DataFrame([
            {"scenario": scenario, "load_ratio": ratio,
             "stored_samples": replay_counts[(scenario, ratio)],
             "stored_fraction": replay_counts[(scenario, ratio)] / replay_total,
             "training_samples": self.sampled_counts[(scenario, ratio)],
             "training_sample_fraction": self.sampled_counts[(scenario, ratio)] / sampled_total}
            for scenario, ratio in distribution_keys
        ])
        replay_distribution.to_csv(out / "replay_distribution.csv", index=False)
        (out / "training_plan.json").write_text(json.dumps({
            "episodes": episode_count,
            "estimated_total_training_steps": total_training_steps,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "epsilon_start": self.params["epsilon_start"],
            "epsilon_end": self.params["epsilon_end"],
            "gamma": self.params["gamma"],
            "time_aware_gamma_enabled": False,
            "delta_t_stored": True,
            "episode_sampling": "independent-seed randomized balanced marginal cycles",
            "episodes_plan": [{"episode": item[0] + 1, "seed": item[1],
                               "load_ratio": item[2], "scenario": item[4]}
                              for item in plan],
        }, indent=2), encoding="utf-8")
        return self.online

    def train(self, workload, network_trace=None, compute_trace=None, episodes: int | None = None):
        episode_count = int(episodes or 1)
        self.epsilon_decay_steps = max(1, int(len(workload) * episode_count *
                                              float(self.params["epsilon_decay_fraction"])))
        env = SchedulingEnv(self.config, workload, network_trace, compute_trace)
        self._initialize(env)
        for _ in range(episode_count):
            self._run_episode(SchedulingEnv(self.config, workload, network_trace, compute_trace),
                              "legacy", 0.0)
        return self.online

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.online.state_dict(), "steps": self.steps, "seed": self.seed,
                    "epsilon_decay_steps": self.epsilon_decay_steps}, path)
