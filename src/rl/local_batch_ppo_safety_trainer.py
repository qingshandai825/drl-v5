from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import clone_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.local_batch_ppo import LocalBatchActorCritic, save_local_checkpoint
from src.policies.local_batch_ppo_safety import (
    SafetyAwareLocalObservationEncoder, canonical_action_mask,
    create_safety_model)
from src.rl.ppo_trainer import continuous_time_gae
from src.workload.generator import generate_workload_trace


@dataclass
class SafetyRollout:
    actor_states: np.ndarray
    critic_states: np.ndarray
    actions: np.ndarray
    masks: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    delta_ts: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    next_value: float
    transition_rows: list[dict]
    gpu_ready_rows: list[dict]
    holding_cost: float
    deadline_misses: int


class SafetyLocalTrainingSimulator(QueueControlSimulator):
    """Training interaction layer; physical executor remains QueueControlSimulator."""

    def __init__(self, *args, model: LocalBatchActorCritic,
                 encoder: SafetyAwareLocalObservationEncoder, scenario: str,
                 arrival_rate: float, horizon_s: float, sampling_seed: int, **kwargs):
        self.local_model = model
        self.local_encoder = encoder
        self.scenario_name = scenario
        self.arrival_rate_value = float(arrival_rate)
        self.horizon_s = float(horizon_s)
        self.generator = torch.Generator().manual_seed(int(sampling_seed))
        self.transition_rows: list[dict] = []
        self.gpu_ready_rows: list[dict] = []
        self.pending: dict | None = None
        self.event_sequence = 0
        super().__init__(*args, local_controller=None, **kwargs)

    def _finalize_pending(self, now: float) -> None:
        if self.pending is None:
            return
        cost, misses = self.reward_totals()
        self.pending["reward"] = (
            -float(self.config["reward"]["alpha"]) * (cost - self.pending["cost"])
            -float(self.config["reward"]["beta"]) * (misses - self.pending["misses"]))
        self.pending["delta_t"] = float(now - self.pending["time"])
        self.transition_rows.append(self.pending)
        self.pending = None

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        now = float(self.env.now)
        canonical, canonical_info = canonical_action_mask(self, node_index)
        observation = self.local_observation(node_index)
        actor_state, risks = self.local_encoder.encode_actor(
            observation, self, node_index, self.horizon_s)
        true_decision = int(canonical.sum()) >= 2
        node = self.nodes[node_index]
        event = {
            "time": now, "gpu_ready_event_sequence": len(self.gpu_ready_rows),
            "node_id": node.node_id, "gpu_type": node.gpu_type,
            "scenario": self.scenario_name, "arrival_rate": self.arrival_rate_value,
            "true_decision": true_decision, **canonical_info,
            **{f"{kind}_{key}": value for kind, block in risks.items()
               for key, value in block.items()
               if key not in ("selected_task_ids", "bypassed_task_ids", "action", "task_type")},
        }
        if not true_decision:
            action = int(np.flatnonzero(canonical)[0])
            event.update({"action": action, "invalid_action_probability_before_mask": None})
            self.gpu_ready_rows.append(event)
            return LocalBatchAction(action)

        # Forced executions since the previous true decision remain inside this interval.
        self._finalize_pending(now)
        critic_state = self.local_encoder.encode_critic(
            actor_state, self, self.scenario_name, self.arrival_rate_value)
        actor_tensor = torch.as_tensor(actor_state).unsqueeze(0)
        critic_tensor = torch.as_tensor(critic_state).unsqueeze(0)
        mask_tensor = torch.as_tensor(canonical, dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            raw_logits = self.local_model.actor(actor_tensor)
            raw_probabilities = torch.softmax(raw_logits, dim=-1).squeeze(0)
            distribution = self.local_model.distribution(actor_tensor, mask_tensor)
            probabilities = distribution.probs.squeeze(0)
            action = int(torch.multinomial(
                probabilities, 1, generator=self.generator).item())
            log_prob = float(distribution.log_prob(torch.tensor([action])).item())
            value = float(self.local_model.critic(critic_tensor).squeeze().item())
        invalid_mass = float(raw_probabilities[~torch.as_tensor(canonical)].sum().item())
        cost, misses = self.reward_totals()
        self.pending = {
            "actor_state": actor_state, "critic_state": critic_state,
            "action": action, "mask": canonical.copy(), "log_prob": log_prob,
            "value": value, "time": now, "cost": cost, "misses": misses,
            "scenario": self.scenario_name, "arrival_rate": self.arrival_rate_value,
            "gpu_type": node.gpu_type, "node_id": node.node_id,
            "event_sequence": self.event_sequence,
            "fifo_probability": float(probabilities[0]),
            "resnet_probability": float(probabilities[1]),
            "bert_probability": float(probabilities[2]),
            "invalid_action_probability_before_mask": invalid_mass,
            "semantically_duplicate_action_event": canonical_info[
                "semantically_duplicate_action_event"],
            "resnet_min_post_action_slack": risks["resnet"]["min_post_action_slack"],
            "bert_min_post_action_slack": risks["bert"]["min_post_action_slack"],
        }
        event.update({"action": action,
                      "fifo_probability": float(probabilities[0]),
                      "resnet_probability": float(probabilities[1]),
                      "bert_probability": float(probabilities[2]),
                      "invalid_action_probability_before_mask": invalid_mass})
        self.gpu_ready_rows.append(event)
        self.event_sequence += 1
        return LocalBatchAction(action)

    def finish_rollout(self, allow_empty: bool = False) -> tuple[list[dict], np.ndarray | None]:
        self._finalize_pending(float(self.env.now))
        if not self.transition_rows:
            if allow_empty:
                return self.transition_rows, None
            raise RuntimeError("Safety Local PPO rollout produced no true decisions")
        last_node_id = self.transition_rows[-1]["node_id"]
        node_index = next(index for index, node in enumerate(self.nodes)
                          if node.node_id == last_node_id)
        actor_state, _ = self.local_encoder.encode_actor(
            self.local_observation(node_index), self, node_index, self.horizon_s)
        return self.transition_rows, self.local_encoder.encode_critic(
            actor_state, self, self.scenario_name, self.arrival_rate_value)


class SafetyLocalBatchPPOTrainer:
    def __init__(self, config: dict, seed: int = 61001):
        self.config = config
        self.params = config["ppo"]
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.encoder = SafetyAwareLocalObservationEncoder(config)
        self.model = create_safety_model(config)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(self.params["learning_rate"]))
        self.total_steps = 0

    def collect(self, scenario: str, arrival_rate: int, workload_seed: int,
                disturbance_seed: int, sampling_seed: int,
                allow_empty: bool = False) -> SafetyRollout:
        rollout_s = float(self.params["rollout_duration_s"])
        margin = float(self.params["bootstrap_margin_s"])
        cfg = clone_config(self.config)
        cfg["batch"]["enabled"] = True; cfg["batch"]["max_batch_size"] = 4
        cfg["experiment"]["warmup_s"] = 0.0
        cfg["experiment"]["measurement_s"] = rollout_s + margin
        workload = generate_workload_trace(
            arrival_rate, rollout_s + margin, cfg["workload"]["task_mix"],
            cfg["workload"]["slo_s"], workload_seed)
        windows = {"network": [2.0, 6.0], "compute": [2.0, 6.0]}
        network, compute = build_scenario(cfg, scenario, disturbance_seed, windows)[:2]
        simulator = SafetyLocalTrainingSimulator(
            cfg, workload, BatchAwareGreedyFIFO(), network, compute,
            queue_control_mode="batch_reorder", model=self.model,
            encoder=self.encoder, scenario=scenario, arrival_rate=arrival_rate,
            horizon_s=rollout_s, sampling_seed=sampling_seed)
        simulator.start(); simulator.env.run(until=rollout_s)
        rows, final_critic_state = simulator.finish_rollout(allow_empty=allow_empty)
        if final_critic_state is None:
            empty_float = np.empty((0,), dtype=np.float32)
            return SafetyRollout(
                np.empty((0, self.encoder.actor_size), dtype=np.float32),
                np.empty((0, self.encoder.critic_size), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0, 3), dtype=bool), empty_float.copy(),
                empty_float.copy(), empty_float.copy(),
                np.empty((0,), dtype=np.float64), empty_float.copy(),
                empty_float.copy(), 0.0, [], simulator.gpu_ready_rows,
                float(simulator.holding_cost), int(simulator.deadline_misses))
        with torch.no_grad():
            next_value = float(self.model.critic(
                torch.as_tensor(final_critic_state).unsqueeze(0)).squeeze().item())
        values = np.asarray([row["value"] for row in rows], dtype=np.float32)
        rewards = np.asarray([row["reward"] for row in rows], dtype=np.float32)
        delta_ts = np.asarray([row["delta_t"] for row in rows], dtype=np.float64)
        advantages, returns, _, _ = continuous_time_gae(
            rewards, values, next_value, delta_ts,
            float(self.params["rho"]), float(self.params["gae_lambda"]),
            float(self.params["gae_time_unit_s"]))
        return SafetyRollout(
            np.asarray([row["actor_state"] for row in rows], dtype=np.float32),
            np.asarray([row["critic_state"] for row in rows], dtype=np.float32),
            np.asarray([row["action"] for row in rows], dtype=np.int64),
            np.asarray([row["mask"] for row in rows], dtype=bool),
            np.asarray([row["log_prob"] for row in rows], dtype=np.float32), values,
            rewards, delta_ts, advantages, returns, next_value, rows,
            simulator.gpu_ready_rows, float(simulator.holding_cost),
            int(simulator.deadline_misses))

    def update(self, rollout: SafetyRollout) -> dict[str, float]:
        actor_states = torch.as_tensor(rollout.actor_states)
        critic_states = torch.as_tensor(rollout.critic_states)
        actions = torch.as_tensor(rollout.actions)
        masks = torch.as_tensor(rollout.masks)
        old_log_probs = torch.as_tensor(rollout.log_probs)
        returns = torch.as_tensor(rollout.returns)
        advantages = torch.as_tensor(rollout.advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        indices = np.arange(len(actions)); logs = []
        clip = float(self.params["clip_range"])
        self.model.train()
        for _ in range(int(self.params["update_epochs"])):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), int(self.params["minibatch_size"])):
                idx = torch.as_tensor(indices[start:start + int(self.params["minibatch_size"])])
                distribution = self.model.distribution(actor_states[idx], masks[idx])
                new_log = distribution.log_prob(actions[idx])
                new_value = self.model.critic(critic_states[idx]).squeeze(-1)
                log_ratio = new_log - old_log_probs[idx]; ratio = log_ratio.exp()
                unclipped = ratio * advantages[idx]
                clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages[idx]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(new_value, returns[idx])
                entropy = distribution.entropy().mean()
                loss = (policy_loss + float(self.params["value_coef"]) * value_loss
                        -float(self.params["entropy_coef"]) * entropy)
                self.optimizer.zero_grad(); loss.backward()
                grad = nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(self.params["max_grad_norm"]))
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
                logs.append({"policy_loss": float(policy_loss.detach()),
                    "value_loss": float(value_loss.detach()),
                    "entropy": float(entropy.detach()),
                    "approx_kl": float(approx_kl), "clip_fraction": float(clip_fraction),
                    "gradient_norm": float(grad)})
        self.model.eval()
        result = {key: float(np.mean([row[key] for row in logs])) for key in logs[0]}
        variance = float(np.var(rollout.returns))
        result["explained_variance"] = (0.0 if variance < 1e-12 else
            float(1.0 - np.var(rollout.returns - rollout.values) / variance))
        return result

    def train(self, output_dir: str | Path, validation_fn,
              rollouts: int | None = None):
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        rollout_count = int(rollouts or self.params["train_rollouts"])
        training, validation_rows, checkpoints, decisions, epoch_rows = [], [], [], [], []
        best_return = -np.inf; best_rollout = None
        rates = [260, 280, 300]; scenarios = ["static", "combined"]
        for index in range(rollout_count):
            scenario = scenarios[int(self.rng.integers(len(scenarios)))]
            rate = rates[int(self.rng.integers(len(rates)))]
            seed = 61001 + index
            rollout = self.collect(scenario, rate, seed, seed + 100000, seed + 200000)
            update = self.update(rollout); self.total_steps += len(rollout.actions)
            actions = np.asarray(rollout.actions)
            events = pd.DataFrame(rollout.gpu_ready_rows)
            row = {"rollout": index + 1, "scenario": scenario, "arrival_rate": rate,
                "workload_seed": seed, "total_steps": self.total_steps,
                "rollout_steps": len(actions), "train_return": float(rollout.rewards.sum()),
                "mean_reward": float(rollout.rewards.mean()),
                "holding_cost_per_step": rollout.holding_cost / max(len(actions), 1),
                "deadline_miss_rate": rollout.deadline_misses / max(len(actions), 1),
                "fifo_head_rate": float(np.mean(actions == 0)),
                "resnet_batch_rate": float(np.mean(actions == 1)),
                "bert_batch_rate": float(np.mean(actions == 2)),
                "invalid_action_probability_before_mask": float(np.mean([
                    item["invalid_action_probability_before_mask"]
                    for item in rollout.transition_rows])),
                "mean_delta_t": float(rollout.delta_ts.mean()),
                "bootstrap_value": rollout.next_value, "terminated": False,
                "truncated": True, "total_gpu_ready_events": len(events),
                "forced_single_action_events": int((~events.true_decision).sum()),
                "semantically_duplicate_action_events": int(
                    events.semantically_duplicate_action_event.sum()),
                "true_local_ppo_decision_events": int(events.true_decision.sum()), **update}
            row["true_decision_fraction"] = row["true_local_ppo_decision_events"] / len(events)
            training.append(row)
            for item in rollout.transition_rows:
                decisions.append({"rollout": index + 1, **{key: item[key] for key in (
                    "scenario", "arrival_rate", "time", "event_sequence", "node_id",
                    "gpu_type", "action", "fifo_probability", "resnet_probability",
                    "bert_probability", "invalid_action_probability_before_mask",
                    "resnet_min_post_action_slack", "bert_min_post_action_slack",
                    "reward", "delta_t")}})
            epoch_rows.extend({"rollout": index + 1, **item} for item in rollout.gpu_ready_rows)
            if (index + 1) % 4 == 0 or index + 1 == rollout_count:
                validation = validation_fn(self.model, index + 1)
                validation.update({"train_return": row["train_return"],
                    **{key: row[key] for key in ("policy_loss", "value_loss", "entropy",
                        "approx_kl", "clip_fraction", "explained_variance", "gradient_norm")}})
                validation_rows.append(validation)
                current_return = float(validation["validation_return"])
                selected = current_return > best_return
                if selected:
                    best_return = current_return; best_rollout = index + 1
                    save_local_checkpoint(self.model, output / "best_validation.pt", {
                        "rollout": best_rollout, "validation_return": best_return,
                        "actor_input_size": self.encoder.actor_size,
                        "critic_input_size": self.encoder.critic_size})
                checkpoints.append({"rollout": index + 1,
                    "train_return": row["train_return"],
                    "validation_return": current_return, "new_best": selected})
            print(f"Safety Local PPO {index + 1}/{rollout_count} {scenario}/{rate}: "
                  f"steps={self.total_steps} true={len(actions)}/{len(events)} "
                  f"return={row['train_return']:.3f}", flush=True)
        save_local_checkpoint(self.model, output / "final.pt", {
            "rollout": rollout_count, "actor_input_size": self.encoder.actor_size,
            "critic_input_size": self.encoder.critic_size})
        pd.DataFrame(training).to_csv(output / "training_curve.csv", index=False)
        pd.DataFrame(validation_rows).to_csv(output / "validation_curve.csv", index=False)
        pd.DataFrame(checkpoints).assign(selected=lambda x: x.rollout == best_rollout).to_csv(
            output / "checkpoint_summary.csv", index=False)
        pd.DataFrame(decisions).to_csv(output / "training_true_decisions.csv.gz",
                                       index=False, compression="gzip")
        pd.DataFrame(epoch_rows).to_csv(output / "training_gpu_ready_events.csv.gz",
                                        index=False, compression="gzip")
        return best_rollout, best_return
