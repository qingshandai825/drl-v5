from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config
from src.core.simulator import Simulator
from src.experiments.scenarios import build_scenario
from src.workload.trace import generate_workload_trace
from .ppo_trainer import PPOTrainer, Rollout, continuous_time_gae


class DynamicPPOTrainer(PPOTrainer):
    """The unchanged PPO update over randomly mixed dynamic scenario rollouts."""

    def __init__(self, config: dict, seed: int | None = None):
        super().__init__(config, seed)
        self.state_samples = pd.DataFrame()
        self.training_plan: list[dict] = []

    @staticmethod
    def _phase(now: float, window: dict | None) -> str:
        if not window:
            return "all"
        if now < float(window["start"]):
            return "before"
        if now < float(window["end"]):
            return "during"
        return "after"

    def _collect_dynamic_rollout(
        self,
        arrival_rate: float,
        workload_seed: int,
        scenario: str,
        disturbance_seed: int,
        disturbance_windows: dict,
        rollout_index: int,
    ) -> tuple[Rollout, list[dict]]:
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
        network, compute, metadata = build_scenario(
            training_config, scenario, disturbance_seed, disturbance_windows)
        simulator = Simulator(training_config, workload, None, network, compute)
        simulator.start()
        current_task = simulator.env.run(until=simulator.arrival_store.get())
        previous_cost, previous_misses = simulator.reward_totals()
        states, actions, masks, log_probs, values, rewards, delta_ts = [], [], [], [], [], [], []
        state_rows: list[dict] = []
        next_state = None

        while True:
            observation = simulator.observe(current_task)
            state = self.encoder.encode(observation)
            mask = np.asarray(observation["action_mask"], dtype=bool)
            now = float(simulator.env.now)
            phase = self._phase(now, metadata["disturbance_window"])
            common = {
                "rollout": rollout_index,
                "scenario": scenario,
                "workload_seed": workload_seed,
                "disturbance_seed": disturbance_seed,
                "simulation_time": now,
                "phase": phase,
            }
            for center, value in zip(simulator.centers, observation["center_network_delays"]):
                state_rows.append({**common, "feature": "network_delay",
                                   "entity_id": center, "value": float(value)})
            for node, node_observation in zip(simulator.nodes, observation["nodes"]):
                state_rows.append({**common, "feature": "committed_backlog",
                                   "entity_id": node.node_id,
                                   "value": float(node_observation["committed_backlog"])})
                state_rows.append({**common, "feature": "slowdown_factor",
                                   "entity_id": node.node_id,
                                   "value": float(node_observation["slowdown_factor"])})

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
        rollout = Rollout(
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
        return rollout, state_rows

    @staticmethod
    def _state_distribution(samples: pd.DataFrame) -> pd.DataFrame:
        quantiles = [0.10, 0.50, 0.90, 0.95, 0.99]
        rows = []
        scopes = [("all", samples)]
        scopes.extend((str(scenario), group)
                      for scenario, group in samples.groupby("scenario", sort=False))
        for scenario, scoped in scopes:
            for feature, group in scoped.groupby("feature", sort=False):
                values = group.value.astype(float)
                row = {"scenario": scenario, "feature": feature, "samples": len(values)}
                row.update({f"p{int(q * 100)}": float(values.quantile(q)) for q in quantiles})
                rows.append(row)
        return pd.DataFrame(rows)

    def train_mixed(
        self,
        arrival_rate: float,
        output_dir: str | Path,
        initial_checkpoint: str | Path,
    ):
        settings = self.config["experiment"]["ppo_dynamic_diagnosis"]
        scenarios = list(map(str, settings["train_scenarios"]))
        rollout_count = int(settings["train_rollouts"])
        selections: list[str] = []
        while len(selections) < rollout_count:
            selections.extend(map(str, self.rng.permutation(scenarios)))
        selections = selections[:rollout_count]
        self._initialize()
        payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        workload_seed_start = int(settings["workload_seed_start"])
        disturbance_seed_start = int(settings["disturbance_seed_start"])
        windows = {
            "network": list(map(float, settings["train_network_window"])),
            "compute": list(map(float, settings["train_compute_window"])),
        }
        rows, all_state_rows = [], []
        for index, scenario in enumerate(selections, start=1):
            workload_seed = workload_seed_start + index - 1
            disturbance_seed = disturbance_seed_start + index - 1
            rollout, state_rows = self._collect_dynamic_rollout(
                arrival_rate, workload_seed, scenario, disturbance_seed,
                windows, index)
            update = self._update(rollout)
            self.total_steps += len(rollout.rewards)
            row = {
                "episode": index,
                "rollout": index,
                "scenario": scenario,
                "workload_seed": workload_seed,
                "disturbance_seed": disturbance_seed,
                "total_steps": self.total_steps,
                "rollout_steps": len(rollout.rewards),
                "mean_reward": float(rollout.rewards.mean()),
                "holding_cost_per_step": rollout.holding_cost / max(1, len(rollout.rewards)),
                "deadline_miss_rate": rollout.deadline_misses / max(1, len(rollout.rewards)),
                **update,
                "mean_delta_t": float(rollout.delta_ts.mean()),
                "mean_gamma_k": float(
                    np.exp(-float(self.params["rho"]) * rollout.delta_ts).mean()),
                "bootstrap_value": rollout.next_value,
                "terminated": rollout.terminated,
                "truncated": rollout.truncated,
            }
            rows.append(row)
            all_state_rows.extend(state_rows)
            print(f"Dynamic PPO rollout {index}/{rollout_count}: scenario={scenario} "
                  f"steps={self.total_steps} reward={row['mean_reward']:.4f} "
                  f"misses={rollout.deadline_misses} entropy={row['entropy']:.4f}", flush=True)

        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.training_log = pd.DataFrame(rows)
        self.state_samples = pd.DataFrame(all_state_rows)
        distribution = self._state_distribution(self.state_samples)
        self.training_log.to_csv(output / "training_log.csv", index=False)
        self.state_samples.to_csv(output / "training_state_samples.csv", index=False)
        distribution.to_csv(output / "training_state_distribution.csv", index=False)
        self.training_plan = [
            {"rollout": index, "scenario": scenario,
             "workload_seed": workload_seed_start + index - 1,
             "disturbance_seed": disturbance_seed_start + index - 1}
            for index, scenario in enumerate(selections, start=1)
        ]
        (output / "training_plan.json").write_text(json.dumps({
            "initial_checkpoint": str(initial_checkpoint),
            "arrival_rate": arrival_rate,
            "random_mixed_scenarios": True,
            "scenario_counts": {
                scenario: selections.count(scenario) for scenario in scenarios},
            "disturbance_windows": windows,
            "ppo_hyperparameters_unchanged": True,
            "rollouts": self.training_plan,
        }, indent=2), encoding="utf-8")
        return self.model
