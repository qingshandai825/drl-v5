from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import clone_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
    GlobalBatchAwarePPOPolicy, NODE_FEATURE_NAMES,
)
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.rl.ppo_trainer import continuous_time_gae
from src.workload.trace import generate_workload_trace


TRAIN_RATES = (260.0, 280.0, 300.0)
TRAIN_SCENARIOS = ("static", "combined")
GLOBAL_TRAIN_SEEDS = tuple(range(71001, 71025))
GLOBAL_VALIDATION_SEEDS = (72001, 72002, 72003)
GLOBAL_DEVELOPMENT_TEST_SEEDS = tuple(range(73001, 73011))
FORMAL_FROZEN_TEST_SEEDS = set(range(100001, 100011))


class _TrackedGlobalSimulator(QueueControlSimulator):
    """Maintain the same in-flight observation counters under both local rules."""

    def dispatch(self, task, node_index: int) -> None:
        node = self.nodes[node_index]
        node.in_flight_task_type_counts[task.task_type] = (
            node.same_type_in_flight_count(task.task_type) + 1)
        try:
            super().dispatch(task, node_index)
        except Exception:
            node.in_flight_task_type_counts[task.task_type] -= 1
            raise

    def _network_delivery(self, task, node, delay: float):
        yield self.env.timeout(delay)
        node.in_flight_task_type_counts[task.task_type] = max(
            0, node.same_type_in_flight_count(task.task_type) - 1)
        task.node_arrival_time = self.env.now
        task.queue_enter_time = self.env.now
        task.original_fifo_sequence_number = self._fifo_sequences[node.node_id]
        self._fifo_sequences[node.node_id] += 1
        node.in_flight_workload = max(
            0.0, node.in_flight_workload
            - float(task.committed_service_estimate or 0.0))
        node.in_flight_count -= 1
        self._advance_node_queue_area(node, self.env.now)
        node.queue.append(task)
        node.max_queue_depth = max(node.max_queue_depth, node.queue_depth)
        yield node._wake.put(True)


class FifoGlobalSimulator(_TrackedGlobalSimulator):
    """Allow batches only at the queue head, with no bypass or reordering."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, queue_control_mode="fifo", local_controller=None, **kwargs)
        if not self.batch_enabled or self.max_batch_size != 4:
            raise ValueError("The FIFO comparison requires batching enabled at size 4")


class SafeReorderGlobalSimulator(_TrackedGlobalSimulator):
    """Frozen SafeBatchReorderHeuristic adapter; global policy is variable."""

    def __init__(self, *args, **kwargs):
        self.safe_heuristic = SafeBatchReorderHeuristic()
        super().__init__(*args, queue_control_mode="batch_reorder",
                         local_controller=None, **kwargs)

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        return self.safe_heuristic.select_action(self, node_index)


@dataclass
class GlobalRollout:
    node_features: np.ndarray
    critic_features: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    delta_ts: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    next_value: float
    holding_cost: float
    deadline_misses: int


class GlobalBatchAwarePPOTrainer:
    """Frozen PPO/CT-GAE update with a Batch-aware shared node Actor."""

    def __init__(self, config: dict, seed: int = 20260829):
        self.config = clone_config(config)
        self.config["batch"]["enabled"] = True
        self.config["batch"]["max_batch_size"] = 4
        self.params = self.config["ppo"]
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        np.random.seed(self.seed); torch.manual_seed(self.seed)
        self.encoder = GlobalBatchAwareEncoder(self.config)
        self.model = GlobalBatchAwareActorCritic(
            self.encoder.node_feature_size, self.encoder.critic_feature_size,
            list(self.params["hidden_sizes"]))
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(self.params["learning_rate"]))
        self.total_steps = 0

    @staticmethod
    def _windows(duration: float) -> dict:
        return {"network": [0.25 * duration, 0.75 * duration],
                "compute": [0.25 * duration, 0.75 * duration]}

    def collect(self, scenario: str, rate: float, workload_seed: int,
                disturbance_seed: int) -> GlobalRollout:
        rollout_s = float(self.params["rollout_duration_s"])
        margin = float(self.params["bootstrap_margin_s"])
        duration = rollout_s + margin
        cfg = clone_config(self.config)
        cfg["experiment"]["warmup_s"] = 0.0
        cfg["experiment"]["measurement_s"] = duration
        workload = generate_workload_trace(
            rate, duration, cfg["workload"]["task_mix"],
            cfg["workload"]["slo_s"], workload_seed)
        network, compute, _ = build_scenario(
            cfg, scenario, disturbance_seed, self._windows(rollout_s))
        simulator = SafeReorderGlobalSimulator(
            cfg, workload, None, network, compute)
        simulator.start()
        current_task = simulator.env.run(until=simulator.arrival_store.get())
        previous_cost, previous_misses = simulator.reward_totals()
        nodes, critics, masks, actions = [], [], [], []
        log_probs, values, rewards, delta_ts = [], [], [], []
        next_encoded = None
        while True:
            encoded = self.encoder.encode(simulator, current_task, rollout_s)
            node_tensor = torch.as_tensor(encoded.node_features).unsqueeze(0)
            critic_tensor = torch.as_tensor(encoded.critic_features).unsqueeze(0)
            mask_tensor = torch.as_tensor(encoded.action_mask).unsqueeze(0)
            with torch.no_grad():
                distribution = self.model.distribution(node_tensor, mask_tensor)
                action_tensor = distribution.sample()
                value_tensor = self.model.value(critic_tensor)
                log_prob_tensor = distribution.log_prob(action_tensor)
            decision_time = float(simulator.env.now)
            simulator.dispatch(current_task, int(action_tensor.item()))
            current_task = simulator.env.run(until=simulator.arrival_store.get())
            next_encoded = self.encoder.encode(simulator, current_task, rollout_s)
            cost, misses = simulator.reward_totals()
            reward = (-float(cfg["reward"]["alpha"]) * (cost - previous_cost)
                      -float(cfg["reward"]["beta"]) * (misses - previous_misses))
            previous_cost, previous_misses = cost, misses
            nodes.append(encoded.node_features); critics.append(encoded.critic_features)
            masks.append(encoded.action_mask); actions.append(int(action_tensor.item()))
            log_probs.append(float(log_prob_tensor.item()))
            values.append(float(value_tensor.item())); rewards.append(float(reward))
            delta_ts.append(float(simulator.env.now - decision_time))
            if float(simulator.env.now) >= rollout_s:
                break
        with torch.no_grad():
            next_value = float(self.model.value(torch.as_tensor(
                next_encoded.critic_features).unsqueeze(0)).item())
        advantages, returns, _, _ = continuous_time_gae(
            np.asarray(rewards), np.asarray(values), next_value,
            np.asarray(delta_ts), float(self.params["rho"]),
            float(self.params["gae_lambda"]),
            float(self.params["gae_time_unit_s"]))
        return GlobalRollout(
            np.asarray(nodes, np.float32), np.asarray(critics, np.float32),
            np.asarray(masks, bool), np.asarray(actions, np.int64),
            np.asarray(log_probs, np.float32), np.asarray(values, np.float32),
            np.asarray(rewards, np.float32), np.asarray(delta_ts, np.float64),
            advantages, returns, next_value, float(simulator.holding_cost),
            int(simulator.deadline_misses))

    def update(self, rollout: GlobalRollout, *, actor_credit_mask: np.ndarray | None = None) -> dict[str, float]:
        node_states = torch.as_tensor(rollout.node_features)
        critic_states = torch.as_tensor(rollout.critic_features)
        masks = torch.as_tensor(rollout.masks)
        actions = torch.as_tensor(rollout.actions)
        old_log_probs = torch.as_tensor(rollout.log_probs)
        returns = torch.as_tensor(rollout.returns)
        advantages = torch.as_tensor(rollout.advantages)
        advantages = (advantages - advantages.mean()) / (
            advantages.std(unbiased=False) + 1e-8)
        if actor_credit_mask is not None:
            keep = torch.as_tensor(actor_credit_mask, dtype=torch.bool)
            if keep.shape != advantages.shape:
                raise ValueError("Actor credit mask must match rollout advantages")
            advantages = advantages.masked_fill(~keep, 0.0)
        clip = float(self.params["clip_range"])
        indices = np.arange(len(actions)); logs = []
        self.model.train()
        for _ in range(int(self.params["update_epochs"])):
            self.rng.shuffle(indices)
            for start in range(0, len(indices), int(self.params["minibatch_size"])):
                batch = torch.as_tensor(indices[start:start + int(self.params["minibatch_size"])])
                distribution = self.model.distribution(node_states[batch], masks[batch])
                new_log_probs = distribution.log_prob(actions[batch])
                new_values = self.model.value(critic_states[batch])
                log_ratio = new_log_probs - old_log_probs[batch]
                ratio = log_ratio.exp()
                policy_loss = -torch.minimum(
                    ratio * advantages[batch],
                    ratio.clamp(1.0 - clip, 1.0 + clip) * advantages[batch]).mean()
                value_loss = nn.functional.mse_loss(new_values, returns[batch])
                entropy = distribution.entropy().mean()
                loss = (policy_loss + float(self.params["value_coef"]) * value_loss
                        -float(self.params["entropy_coef"]) * entropy)
                self.optimizer.zero_grad(); loss.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(self.params["max_grad_norm"]))
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
                logs.append({"policy_loss": float(policy_loss.detach()),
                    "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
                    "approx_kl": float(approx_kl.detach()),
                    "clip_fraction": float(clip_fraction.detach()),
                    "gradient_norm": float(gradient_norm)})
        variance = float(np.var(rollout.returns))
        explained = (0.0 if variance <= 1e-12 else
            float(1.0 - np.var(rollout.returns - rollout.values) / variance))
        self.model.eval()
        result = {key: float(np.mean([row[key] for row in logs])) for key in logs[0]}
        result["explained_variance"] = explained
        return result

    def _validation(self) -> pd.DataFrame:
        cfg = clone_config(self.config)
        cfg["experiment"]["warmup_s"] = 2.0
        cfg["experiment"]["measurement_s"] = 8.0
        duration = 10.0; rows = []
        for scenario in TRAIN_SCENARIOS:
            for rate in TRAIN_RATES:
                for seed in GLOBAL_VALIDATION_SEEDS:
                    workload = generate_workload_trace(
                        rate, duration, cfg["workload"]["task_mix"],
                        cfg["workload"]["slo_s"], seed)
                    network, compute, _ = build_scenario(
                        cfg, scenario, seed + 100000, self._windows(duration))
                    policy = GlobalBatchAwarePPOPolicy(
                        cfg, model=self.model, deterministic=False,
                        sampling_seed=seed + 200000, horizon_s=duration)
                    result = SafeReorderGlobalSimulator(
                        cfg, workload, policy, network, compute).run(
                            rate, None, 180.0, scenario)
                    rows.append({"scenario": scenario, "arrival_rate": rate,
                        "environment_seed": seed,
                        "episodic_return": -float(cfg["reward"]["alpha"]) * result.holding_cost
                            -float(cfg["reward"]["beta"]) * result.deadline_misses,
                        "slo_goodput": result.summary["slo_goodput"],
                        "violation_rate": result.summary["violation_rate"],
                        "p99_e2e": result.summary["p99_e2e"]})
        return pd.DataFrame(rows)

    def train(self, output_dir: str | Path) -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
        cells = [(scenario, rate) for scenario in TRAIN_SCENARIOS for rate in TRAIN_RATES]
        rollout_count = int(self.params["train_rollouts"])
        plan = []
        while len(plan) < rollout_count:
            order = self.rng.permutation(len(cells))
            plan.extend(cells[int(i)] for i in order)
        plan = plan[:rollout_count]
        if len(GLOBAL_TRAIN_SEEDS) < rollout_count:
            raise ValueError("Insufficient frozen global training seeds")
        train_rows, validation_rows, checkpoint_rows = [], [], []
        best_return = -np.inf; best_state = None; best_rollout = 0
        for index, ((scenario, rate), seed) in enumerate(
                zip(plan, GLOBAL_TRAIN_SEEDS), start=1):
            rollout = self.collect(scenario, rate, seed, seed + 100000)
            update = self.update(rollout); self.total_steps += len(rollout.actions)
            train_rows.append({"rollout": index, "scenario": scenario,
                "arrival_rate": rate, "workload_seed": seed,
                "disturbance_seed": seed + 100000, "total_steps": self.total_steps,
                "rollout_steps": len(rollout.actions),
                "episodic_return_partial": float(rollout.rewards.sum()),
                "mean_reward": float(rollout.rewards.mean()),
                "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
                "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
                "mean_delta_t": float(rollout.delta_ts.mean()),
                "mean_gamma_k": float(np.exp(-float(self.params["rho"])
                                               * rollout.delta_ts).mean()),
                "bootstrap_value": rollout.next_value, "terminated": False,
                "truncated": True, **update})
            if index % len(cells) == 0 or index == rollout_count:
                validation = self._validation(); validation["checkpoint_rollout"] = index
                validation_rows.extend(validation.to_dict("records"))
                mean_return = float(validation.episodic_return.mean())
                selected = mean_return > best_return
                checkpoint_rows.append({"checkpoint_rollout": index,
                    "mean_validation_episodic_return": mean_return,
                    "mean_validation_slo_goodput": float(validation.slo_goodput.mean()),
                    "mean_validation_violation_rate": float(validation.violation_rate.mean()),
                    "mean_validation_p99_e2e": float(validation.p99_e2e.mean()),
                    "selected_at_evaluation": selected})
                if selected:
                    best_return = mean_return; best_rollout = index
                    best_state = copy.deepcopy(self.model.state_dict())
            print(f"Global Batch PPO {index}/{rollout_count} {scenario}/{rate:.0f}: "
                  f"steps={self.total_steps} reward={train_rows[-1]['mean_reward']:.5f} "
                  f"entropy={update['entropy']:.4f}", flush=True)
        self.model.load_state_dict(best_state)
        training = pd.DataFrame(train_rows)
        validation = pd.DataFrame(validation_rows)
        checkpoints = pd.DataFrame(checkpoint_rows)
        checkpoints["selected"] = checkpoints.checkpoint_rollout == best_rollout
        checkpoint = output / "global_batch_aware_ppo_best.pt"
        torch.save({"model": self.model.state_dict(), "selected_rollout": best_rollout,
            "validation_return": best_return, "seed": self.seed,
            "node_feature_names": list(NODE_FEATURE_NAMES),
            "node_feature_size": self.encoder.node_feature_size,
            "critic_feature_size": self.encoder.critic_feature_size,
            "ppo": dict(self.params)}, checkpoint)
        training.to_csv(output / "training_curve.csv", index=False)
        validation.to_csv(output / "validation_curve.csv", index=False)
        checkpoints.to_csv(output / "checkpoint_summary.csv", index=False)
        counts = pd.DataFrame(plan, columns=["scenario", "arrival_rate"]).value_counts().reset_index(name="episodes")
        (output / "training_plan.json").write_text(json.dumps({
            "sampling_rule": "balanced random permutation cycles",
            "train_seeds": list(GLOBAL_TRAIN_SEEDS),
            "validation_seeds": list(GLOBAL_VALIDATION_SEEDS),
            "development_test_seeds": list(GLOBAL_DEVELOPMENT_TEST_SEEDS),
            "formal_seed_overlap": sorted(FORMAL_FROZEN_TEST_SEEDS & set(
                GLOBAL_TRAIN_SEEDS + GLOBAL_VALIDATION_SEEDS + GLOBAL_DEVELOPMENT_TEST_SEEDS)),
            "cell_episode_counts": counts.to_dict("records")}, indent=2), encoding="utf-8")
        return checkpoint, training, validation, checkpoints
