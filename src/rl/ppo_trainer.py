from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import clone_config
from src.core.simulator import Simulator
from src.policies.ppo import ActorCritic
from src.workload.trace import generate_workload_trace
from .state_encoder import StateEncoder


@dataclass
class Rollout:
    states: np.ndarray
    actions: np.ndarray
    action_masks: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    delta_ts: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    next_value: float
    terminated: bool
    truncated: bool
    holding_cost: float
    deadline_misses: int


def continuous_time_gae(rewards: np.ndarray, values: np.ndarray, next_value: float,
                        delta_ts: np.ndarray, rho: float, gae_lambda: float,
                        time_unit_s: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GAE with exp(-rho*dt) discount and time-decayed lambda.

    next_value must be zero only for a true terminal. A rollout horizon is a
    truncation, so its final observed state value is passed in for bootstrap.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    delta_ts = np.asarray(delta_ts, dtype=np.float64)
    gammas = np.exp(-float(rho) * delta_ts)
    lambdas = np.power(float(gae_lambda), delta_ts / max(float(time_unit_s), 1e-12))
    advantages = np.zeros_like(rewards)
    following_advantage = 0.0
    following_value = float(next_value)
    for index in range(len(rewards) - 1, -1, -1):
        td_error = rewards[index] + gammas[index] * following_value - values[index]
        following_advantage = td_error + gammas[index] * lambdas[index] * following_advantage
        advantages[index] = following_advantage
        following_value = values[index]
    return advantages.astype(np.float32), (advantages + values).astype(np.float32), gammas, lambdas


class PPOTrainer:
    """Minimal event-driven PPO trainer; it never drains a training rollout."""

    def __init__(self, config: dict, seed: int | None = None):
        self.config = config
        self.params = config["ppo"]
        self.seed = int(config["seed"] if seed is None else seed)
        self.rng = np.random.default_rng(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.encoder = StateEncoder(config)
        self.model: ActorCritic | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.total_steps = 0
        self.training_log = pd.DataFrame()

    def _initialize(self) -> None:
        node_count = sum(len(c["nodes"]) for c in self.config["topology"]["centers"])
        task_n = len(self.config["workload"]["task_mix"])
        center_n = len(self.config["topology"]["centers"])
        gpu_n = len({n["gpu_type"] for c in self.config["topology"]["centers"]
                     for n in c["nodes"]})
        input_size = task_n + 1 + center_n + node_count * (gpu_n + 4)
        self.model = ActorCritic(input_size, node_count, list(self.params["hidden_sizes"]))
        self.optimizer = torch.optim.Adam(self.model.parameters(),
                                          lr=float(self.params["learning_rate"]))

    def _collect_rollout(self, arrival_rate: float, workload_seed: int) -> Rollout:
        assert self.model is not None
        rollout_s = float(self.params["rollout_duration_s"])
        margin_s = float(self.params["bootstrap_margin_s"])
        training_config = clone_config(self.config)
        training_config["experiment"]["warmup_s"] = 0.0
        training_config["experiment"]["measurement_s"] = rollout_s + margin_s
        workload = generate_workload_trace(
            arrival_rate, rollout_s + margin_s, self.config["workload"]["task_mix"],
            self.config["workload"]["slo_s"], workload_seed)
        if len(workload) < 2:
            raise RuntimeError("PPO rollout requires at least two arrivals for bootstrap")

        simulator = Simulator(training_config, workload)
        simulator.start()
        current_task = simulator.env.run(until=simulator.arrival_store.get())
        previous_cost, previous_misses = simulator.reward_totals()
        states, actions, masks, log_probs, values, rewards, delta_ts = [], [], [], [], [], [], []
        next_state = None

        while True:
            observation = simulator.observe(current_task)
            state = self.encoder.encode(observation)
            mask = np.asarray(observation["action_mask"], dtype=bool)
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                distribution = self.model.distribution(state_tensor, mask_tensor)
                action_tensor = distribution.sample()
                value_tensor = self.model.critic(state_tensor).squeeze(-1)
                log_prob_tensor = distribution.log_prob(action_tensor)

            decision_time = float(simulator.env.now)
            simulator.dispatch(current_task, int(action_tensor.item()))
            current_task = simulator.env.run(until=simulator.arrival_store.get())
            next_observation = simulator.observe(current_task)
            next_state = self.encoder.encode(next_observation)
            cost, misses = simulator.reward_totals()
            reward = (-float(self.config["reward"]["alpha"]) * (cost - previous_cost)
                      -float(self.config["reward"]["beta"]) * (misses - previous_misses))
            previous_cost, previous_misses = cost, misses

            states.append(state)
            actions.append(int(action_tensor.item()))
            masks.append(mask)
            log_probs.append(float(log_prob_tensor.item()))
            values.append(float(value_tensor.item()))
            rewards.append(float(reward))
            delta_ts.append(float(simulator.env.now - decision_time))
            if float(simulator.env.now) >= rollout_s:
                break

        with torch.no_grad():
            final_state = torch.as_tensor(next_state, dtype=torch.float32).unsqueeze(0)
            next_value = float(self.model.critic(final_state).squeeze(-1).item())
        advantages, returns, _, _ = continuous_time_gae(
            np.asarray(rewards), np.asarray(values), next_value, np.asarray(delta_ts),
            float(self.params["rho"]), float(self.params["gae_lambda"]),
            float(self.params["gae_time_unit_s"]))
        return Rollout(
            states=np.asarray(states, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            action_masks=np.asarray(masks, dtype=bool),
            log_probs=np.asarray(log_probs, dtype=np.float32),
            values=np.asarray(values, dtype=np.float32),
            rewards=np.asarray(rewards, dtype=np.float32),
            delta_ts=np.asarray(delta_ts, dtype=np.float64),
            advantages=advantages,
            returns=returns,
            next_value=next_value,
            terminated=False,
            truncated=True,
            holding_cost=float(simulator.holding_cost),
            deadline_misses=int(simulator.deadline_misses),
        )

    def _update(self, rollout: Rollout) -> dict[str, float]:
        assert self.model is not None and self.optimizer is not None
        states = torch.as_tensor(rollout.states, dtype=torch.float32)
        actions = torch.as_tensor(rollout.actions, dtype=torch.long)
        masks = torch.as_tensor(rollout.action_masks, dtype=torch.bool)
        old_log_probs = torch.as_tensor(rollout.log_probs, dtype=torch.float32)
        returns = torch.as_tensor(rollout.returns, dtype=torch.float32)
        advantages = torch.as_tensor(rollout.advantages, dtype=torch.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        clip_range = float(self.params["clip_range"])
        indices = np.arange(len(states))
        logs: list[dict[str, float]] = []

        self.model.train()
        for _ in range(int(self.params["update_epochs"])):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), int(self.params["minibatch_size"])):
                batch = torch.as_tensor(indices[start:start + int(self.params["minibatch_size"])])
                distribution = self.model.distribution(states[batch], masks[batch])
                new_log_probs = distribution.log_prob(actions[batch])
                new_values = self.model.critic(states[batch]).squeeze(-1)
                log_ratio = new_log_probs - old_log_probs[batch]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages[batch]
                clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantages[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(new_values, returns[batch])
                entropy = distribution.entropy().mean()
                loss = (policy_loss + float(self.params["value_coef"]) * value_loss
                        -float(self.params["entropy_coef"]) * entropy)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), float(self.params["max_grad_norm"]))
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > clip_range).float().mean()
                logs.append({"policy_loss": float(policy_loss.item()),
                             "value_loss": float(value_loss.item()),
                             "entropy": float(entropy.item()),
                             "approx_kl": float(approx_kl.item()),
                             "clip_fraction": float(clip_fraction.item())})
        self.model.eval()
        return {key: float(np.mean([row[key] for row in logs])) for key in logs[0]}

    def train(self, arrival_rate: float, output_dir: str | Path,
              rollouts: int | None = None) -> ActorCritic:
        self._initialize()
        rollout_count = int(rollouts or self.params["train_rollouts"])
        seed_start = int(self.params["train_seed_start"])
        rows = []
        for index in range(rollout_count):
            seed = seed_start + index
            rollout = self._collect_rollout(arrival_rate, seed)
            update = self._update(rollout)
            self.total_steps += len(rollout.rewards)
            row = {
                "episode": index + 1,
                "rollout": index + 1,
                "workload_seed": seed,
                "total_steps": self.total_steps,
                "rollout_steps": len(rollout.rewards),
                "mean_reward": float(rollout.rewards.mean()),
                "holding_cost_per_step": rollout.holding_cost / max(1, len(rollout.rewards)),
                "deadline_miss_rate": rollout.deadline_misses / max(1, len(rollout.rewards)),
                **update,
                "mean_delta_t": float(rollout.delta_ts.mean()),
                "min_delta_t": float(rollout.delta_ts.min()),
                "max_delta_t": float(rollout.delta_ts.max()),
                "mean_gamma_k": float(np.exp(-float(self.params["rho"]) * rollout.delta_ts).mean()),
                "bootstrap_value": rollout.next_value,
                "terminated": rollout.terminated,
                "truncated": rollout.truncated,
            }
            rows.append(row)
            print(f"PPO rollout {index + 1}/{rollout_count}: steps={self.total_steps} "
                  f"reward={row['mean_reward']:.4f} misses={rollout.deadline_misses} "
                  f"entropy={row['entropy']:.4f} value_loss={row['value_loss']:.4f}", flush=True)
        self.training_log = pd.DataFrame(rows)
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.training_log.to_csv(output / "training_log.csv", index=False)
        return self.model

    def save(self, path: str | Path) -> None:
        assert self.model is not None
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "steps": self.total_steps,
                    "seed": self.seed, "ppo": dict(self.params)}, path)
