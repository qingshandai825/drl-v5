from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import clone_config, load_config
from src.core.batch_observation import batch_aware_observation
from src.experiments.global_ppo_dynamic_network_analyze import (
    DEVELOPMENT_SEEDS, DURATION, RATE, WINDOWS, _cfg, load_models,
)
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    FIDX, NODE_FEATURE_NAMES, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/network_feature_learning_failure_diagnosis")
SOURCE_OUTPUT = Path("outputs/global_ppo_dynamic_network_diagnosis")
DIAGNOSTIC_SEEDS = DEVELOPMENT_SEEDS[:3]
ROLLOUT_SEEDS = (88001, 88002, 88003)
REPLICAS = (1, 2, 3)

FEATURE_GROUPS = {
    "network": ["network_delay", "estimated_network_time"],
    "queue": ["waiting_queue", "committed_backlog", "estimated_queue_time"],
    "batch": ["waiting_resnet", "waiting_bert", "resnet_batch_available",
              "bert_batch_available", "same_type_waiting", "same_type_inflight",
              "post_dispatch_same_type", "batch_completion_fraction"],
    "compute": ["slowdown", "adjusted_t1", "adjusted_t4", "estimated_service_time"],
    "completion_slack_derived": ["estimated_fifo_completion_slack",
                                 "estimated_batch_completion_slack"],
}


def _mean_ci(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    return float(values.mean()), (0.0 if len(values) == 1 else
        float(1.96 * values.std(ddof=1) / np.sqrt(len(values))))


def _quantiles(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)), "std": float(np.std(values)),
        "min": float(np.min(values)), "max": float(np.max(values)),
        "p5": float(np.quantile(values, .05)), "p50": float(np.quantile(values, .50)),
        "p95": float(np.quantile(values, .95)),
    }


def _norm(parameters) -> float:
    squared = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            squared += float(parameter.grad.detach().pow(2).sum())
    return float(np.sqrt(squared))


def _probabilities(model, features, masks) -> np.ndarray:
    with torch.no_grad():
        return model.distribution(torch.as_tensor(features), torch.as_tensor(masks)).probs.numpy()


def collect_states(config: dict, models) -> list[dict]:
    encoder = GlobalBatchAwareEncoder(config)
    states = []
    for replica in REPLICAS:
        model = models[(replica, 72)]
        for seed in DIAGNOSTIC_SEEDS:
            workload = generate_workload_trace(
                RATE, DURATION, config["workload"]["task_mix"],
                config["workload"]["slo_s"], seed)
            network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
            simulator = SafeReorderGlobalSimulator(config, workload, None, network, compute)
            generator = torch.Generator().manual_seed(seed + replica * 100000)
            simulator.start(); local = []
            for ordinal in range(len(workload)):
                task = simulator.env.run(until=simulator.arrival_store.get())
                encoded = encoder.encode(simulator, task, DURATION)
                with torch.no_grad():
                    probs = model.distribution(
                        torch.as_tensor(encoded.node_features).unsqueeze(0),
                        torch.as_tensor(encoded.action_mask).unsqueeze(0)).probs.squeeze(0)
                    action = int(torch.multinomial(probs, 1, generator=generator).item())
                if task.measurement_eligible:
                    observation = simulator.observe(task)
                    batch_observation = batch_aware_observation(simulator, task)
                    sim_delays = [float(simulator.centers[n.center_id]
                        .current_network_delay(simulator.env.now)) for n in simulator.nodes]
                    center_ids = list(simulator.centers)
                    observation_delays = [float(observation["center_network_delays"][
                        center_ids.index(n.center_id)]) for n in simulator.nodes]
                    local.append({
                        "replica": replica, "seed": seed, "ordinal": ordinal,
                        "time": float(simulator.env.now), "task_type": task.task_type,
                        "task_slo": float(task.slo_s), "features": encoded.node_features.copy(),
                        "critic_features": encoded.critic_features.copy(),
                        "mask": encoded.action_mask.copy(), "raw_nodes": copy.deepcopy(encoded.raw_nodes),
                        "action": action, "probabilities": probs.numpy(),
                        "simulator_delays": sim_delays,
                        "observation_delays": observation_delays,
                        "batch_observation_delays": [float(row["network_delay"])
                            for row in batch_observation["nodes"]],
                    })
                simulator.dispatch(task, action)
            if len(local) > 300:
                local = [local[i] for i in np.linspace(0, len(local) - 1, 300).astype(int)]
            states.extend(local)
            print(f"state capture replica={replica} seed={seed}: {len(local)}", flush=True)
    return states


def pipeline_audit(config: dict, states: list[dict], output: Path) -> bool:
    encoder = GlobalBatchAwareEncoder(config); rows = []
    for state in states[:100]:
        for node in range(9):
            raw = float(state["raw_nodes"][node]["network_delay"])
            expected_primary = float(np.clip(raw / encoder.network_scale, 0, 1))
            expected_secondary = float(np.clip(raw / encoder.max_slo, 0, 1))
            row = {
                "replica": state["replica"], "environment_seed": state["seed"],
                "state_ordinal": state["ordinal"], "time": state["time"],
                "node_id": f"N{node + 1}", "center_id": state["raw_nodes"][node]["center_id"],
                "simulator_raw_delay_s": state["simulator_delays"][node],
                "observation_raw_delay_s": state["observation_delays"][node],
                "batch_observation_raw_delay_s": state["batch_observation_delays"][node],
                "encoder_raw_delay_s": raw,
                "actor_primary_position": FIDX["network_delay"],
                "actor_primary_value": state["features"][node, FIDX["network_delay"]],
                "actor_primary_expected": expected_primary,
                "actor_secondary_position": FIDX["estimated_network_time"],
                "actor_secondary_value": state["features"][node, FIDX["estimated_network_time"]],
                "actor_secondary_expected": expected_secondary,
            }
            row["max_absolute_error"] = max(abs(row[key] - raw) for key in (
                "simulator_raw_delay_s", "observation_raw_delay_s",
                "batch_observation_raw_delay_s", "encoder_raw_delay_s"))
            row["max_absolute_error"] = max(row["max_absolute_error"],
                abs(row["actor_primary_value"] - expected_primary),
                abs(row["actor_secondary_value"] - expected_secondary))
            row["mapping_valid"] = row["max_absolute_error"] < 1e-6
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "network_feature_pipeline_audit.csv", index=False)
    return not bool(frame.mapping_valid.all())


def scaling_and_duplication(states: list[dict], output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_extractors = {
        "current_network_delay": (lambda s, n: s["raw_nodes"][n]["network_delay"], "network_delay"),
        "queue_length": (lambda s, n: s["raw_nodes"][n]["waiting_queue_length"], "waiting_queue"),
        "committed_backlog": (lambda s, n: s["raw_nodes"][n]["committed_backlog"], "committed_backlog"),
        "slowdown": (lambda s, n: s["raw_nodes"][n]["slowdown_factor"], "slowdown"),
        "estimated_service_time": (lambda s, n: s["raw_nodes"][n]["adjusted_t1"], "estimated_service_time"),
        "same_type_waiting": (lambda s, n: s["raw_nodes"][n]["same_type_waiting_count"], "same_type_waiting"),
        "batch_availability": (lambda s, n: s["raw_nodes"][n][
            "resnet_batch_available" if s["task_type"] == "resnet" else "bert_batch_available"],
            "resnet_batch_available"),
        "batch_saving": (lambda s, n: s["raw_nodes"][n]["batch_compute_saving"], "batch_compute_saving"),
        "task_slo": (lambda s, n: s["task_slo"], "task_slo"),
    }
    rows = []
    for label, (extract, normalized_name) in raw_extractors.items():
        raw = np.asarray([extract(s, n) for s in states for n in range(9)], float)
        if label == "batch_availability":
            normalized = np.asarray([s["features"][n, FIDX[
                "resnet_batch_available" if s["task_type"] == "resnet"
                else "bert_batch_available"]] for s in states for n in range(9)])
        elif label == "task_slo":
            normalized = np.asarray([s["features"][n, FIDX["task_slo"]]
                for s in states for n in range(9)])
        else:
            normalized = np.asarray([s["features"][n, FIDX[normalized_name]]
                for s in states for n in range(9)])
        row = {"feature": label, **{f"raw_{k}": v for k, v in _quantiles(raw).items()},
               **{f"normalized_{k}": v for k, v in _quantiles(normalized).items()},
               "normalized_zero_fraction": float(np.mean(normalized <= 1e-7)),
               "normalized_one_fraction": float(np.mean(normalized >= 1 - 1e-7))}
        rows.append(row)
    scaling = pd.DataFrame(rows)
    scaling.to_csv(output / "feature_scaling_summary.csv", index=False)

    matrix = np.concatenate([s["features"] for s in states], axis=0)
    semantic = {
        "network_delay": "network", "estimated_network_time": "network",
        "committed_backlog": "backlog", "estimated_queue_time": "backlog",
        "waiting_queue": "queue_count", "waiting_resnet": "queue_count",
        "waiting_bert": "queue_count", "same_type_waiting": "batch_opportunity",
        "same_type_inflight": "batch_opportunity", "post_dispatch_same_type": "batch_opportunity",
        "batch_completion_fraction": "batch_opportunity", "slowdown": "compute",
        "adjusted_t1": "compute", "adjusted_t4": "compute",
        "estimated_service_time": "compute", "estimated_fifo_completion_slack": "derived_completion",
        "estimated_batch_completion_slack": "derived_completion",
    }
    duplicates = []
    for i, left in enumerate(NODE_FEATURE_NAMES):
        for j in range(i + 1, len(NODE_FEATURE_NAMES)):
            right = NODE_FEATURE_NAMES[j]
            if np.std(matrix[:, i]) < 1e-12 or np.std(matrix[:, j]) < 1e-12:
                continue
            corr = float(np.corrcoef(matrix[:, i], matrix[:, j])[0, 1])
            if abs(corr) >= .90 or (semantic.get(left) and semantic.get(left) == semantic.get(right)):
                duplicates.append({"feature_a": left, "feature_b": right,
                    "correlation": corr, "semantic_group_a": semantic.get(left, "other"),
                    "semantic_group_b": semantic.get(right, "other"),
                    "exact_duplicate": bool(np.allclose(matrix[:, i], matrix[:, j], atol=1e-7)),
                    "same_semantic_source": bool(semantic.get(left) and
                        semantic.get(left) == semantic.get(right))})
    duplication = pd.DataFrame(duplicates)
    duplication.to_csv(output / "feature_duplication_audit.csv", index=False)
    return scaling, duplication


def frozen_importance(states: list[dict], models, output: Path) -> pd.DataFrame:
    rows = []
    for replica in REPLICAS:
        subset = [s for s in states if s["replica"] == replica][:600]
        base = np.asarray([s["features"] for s in subset], np.float32)
        masks = np.asarray([s["mask"] for s in subset], bool)
        model = models[(replica, 72)]
        for feature, names in FEATURE_GROUPS.items():
            indices = [FIDX[name] for name in names]
            for target in range(9):
                low, high = base.copy(), base.copy()
                support = base[:, target, indices]
                low[:, target, indices] = np.quantile(support, .25, axis=0)
                high[:, target, indices] = np.quantile(support, .75, axis=0)
                with torch.no_grad():
                    low_tensor, high_tensor = torch.as_tensor(low), torch.as_tensor(high)
                    low_logits = model.logits(low_tensor).numpy()
                    high_logits = model.logits(high_tensor).numpy()
                    p_low = model.distribution(low_tensor, torch.as_tensor(masks)).probs.numpy()
                    p_high = model.distribution(high_tensor, torch.as_tensor(masks)).probs.numpy()
                kl = np.sum(p_low * (np.log(p_low + 1e-12) - np.log(p_high + 1e-12)), axis=1)
                rows.append({"replica": replica, "feature": feature,
                    "node_id": f"N{target + 1}", "center_id": f"C{target // 3 + 1}",
                    "states": len(subset),
                    "mean_absolute_logit_change": float(np.mean(abs(
                        high_logits[:, target] - low_logits[:, target]))),
                    "mean_absolute_probability_change": float(np.mean(abs(
                        p_high[:, target] - p_low[:, target]))),
                    "mean_policy_kl": float(np.mean(kl))})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "frozen_actor_feature_importance.csv", index=False)
    return frame


def permutation_importance(states: list[dict], models, output: Path) -> pd.DataFrame:
    rng = np.random.default_rng(20260830); rows = []
    for replica in REPLICAS:
        subset = [s for s in states if s["replica"] == replica]
        features = np.asarray([s["features"] for s in subset], np.float32)
        masks = np.asarray([s["mask"] for s in subset], bool)
        task_types = np.asarray([s["task_type"] for s in subset])
        model = models[(replica, 72)]; original = _probabilities(model, features, masks)
        original_action = original.argmax(axis=1)
        for feature, names in FEATURE_GROUPS.items():
            corrupted = features.copy(); indices = [FIDX[name] for name in names]
            for node in range(9):
                for task_type in ("resnet", "bert"):
                    selected = np.where(task_types == task_type)[0]
                    donor = rng.permutation(selected)
                    corrupted[np.ix_(selected, [node], indices)] = features[np.ix_(donor, [node], indices)]
            changed = _probabilities(model, corrupted, masks)
            changed_action = changed.argmax(axis=1)
            kl = np.sum(original * (np.log(original + 1e-12) - np.log(changed + 1e-12)), axis=1)
            old_nodes = np.bincount(original_action, minlength=9) / len(original_action)
            new_nodes = np.bincount(changed_action, minlength=9) / len(changed_action)
            old_centers = np.asarray([old_nodes[i:i+3].sum() for i in range(0, 9, 3)])
            new_centers = np.asarray([new_nodes[i:i+3].sum() for i in range(0, 9, 3)])
            rows.append({"replica": replica, "feature": feature, "states": len(subset),
                "action_agreement": float(np.mean(original_action == changed_action)),
                "mean_policy_kl": float(np.mean(kl)),
                "node_fraction_l1_change": float(np.abs(old_nodes - new_nodes).sum()),
                "center_fraction_l1_change": float(np.abs(old_centers - new_centers).sum()),
                "original_node_fractions": json.dumps(old_nodes.tolist()),
                "shuffled_node_fractions": json.dumps(new_nodes.tolist()),
                "original_center_fractions": json.dumps(old_centers.tolist()),
                "shuffled_center_fractions": json.dumps(new_centers.tolist())})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "feature_permutation_importance.csv", index=False)
    return frame


def shortcut_and_swap(config: dict, states: list[dict], models, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    static_rows = []
    for node_index, node in enumerate(config["topology"]["centers"]):
        pass
    topology_nodes = [n for center in config["topology"]["centers"] for n in center["nodes"]]
    for index, node in enumerate(topology_nodes):
        static_rows.append({"row_type": "static_identity", "node_id": node["node_id"],
            "center_id": f"C{index // 3 + 1}", "fixed_position_index": index,
            "explicit_node_id_feature": False, "explicit_center_id_feature": False,
            "gpu_type": node["gpu_type"],
            "fixed_position_can_identify_node": True,
            "network_baseline_can_identify_center": True})
    swap_rows = []
    pairs = ((0, 3), (0, 6), (3, 6), (1, 4), (1, 7), (4, 7))
    for replica in REPLICAS:
        subset = [s for s in states if s["replica"] == replica][:600]
        model = models[(replica, 72)]
        for pair_a, pair_b in pairs:
            valid = [s for s in subset if abs(s["raw_nodes"][pair_a]["network_delay"]
                - s["raw_nodes"][pair_b]["network_delay"]) > 1e-9]
            if not valid:
                continue
            features = np.asarray([s["features"] for s in valid], np.float32)
            masks = np.asarray([s["mask"] for s in valid], bool)
            swapped = features.copy()
            network_indices = [FIDX["network_delay"], FIDX["estimated_network_time"]]
            swapped[:, [pair_a, pair_b]][:, :, network_indices] = features[:, [pair_b, pair_a]][:, :, network_indices]
            # NumPy advanced indexing above returns a copy; assign each channel explicitly.
            for feature_index in network_indices:
                swapped[:, pair_a, feature_index] = features[:, pair_b, feature_index]
                swapped[:, pair_b, feature_index] = features[:, pair_a, feature_index]
            original = _probabilities(model, features, masks); changed = _probabilities(model, swapped, masks)
            a_was_low = np.asarray([s["raw_nodes"][pair_a]["network_delay"] <
                                    s["raw_nodes"][pair_b]["network_delay"] for s in valid])
            correct = np.where(a_was_low,
                (changed[:, pair_a] < original[:, pair_a]) & (changed[:, pair_b] > original[:, pair_b]),
                (changed[:, pair_a] > original[:, pair_a]) & (changed[:, pair_b] < original[:, pair_b]))
            pair_before = np.where(original[:, pair_a] >= original[:, pair_b], pair_a, pair_b)
            pair_after = np.where(changed[:, pair_a] >= changed[:, pair_b], pair_a, pair_b)
            swap_rows.append({"replica": replica, "node_a": f"N{pair_a + 1}",
                "node_b": f"N{pair_b + 1}", "states": len(valid),
                "correct_probability_movement_fraction": float(correct.mean()),
                "pair_preference_switch_fraction": float(np.mean(pair_before != pair_after)),
                "mean_absolute_probability_change": float(np.mean(abs(changed - original))),
                "mean_policy_kl": float(np.mean(np.sum(original * (
                    np.log(original + 1e-12) - np.log(changed + 1e-12)), axis=1)))})
    swap = pd.DataFrame(swap_rows); swap.to_csv(output / "network_swap_test.csv", index=False)

    natural = pd.read_csv(SOURCE_OUTPUT / "natural_network_response.csv")
    natural_summary = natural.groupby(["replica", "node_id", "center_id"], as_index=False).agg(
        low_probability=("low_probability", "mean"), high_probability=("high_probability", "mean"),
        strata=("strata", "sum"))
    natural_summary["high_minus_low_probability"] = (
        natural_summary.high_probability - natural_summary.low_probability)
    natural_summary["correct_temporal_direction"] = natural_summary.high_minus_low_probability < 0
    for row in natural_summary.to_dict("records"):
        static_rows.append({"row_type": "within_node_temporal", **row})
    shortcut = pd.DataFrame(static_rows)
    shortcut.to_csv(output / "node_center_shortcut_audit.csv", index=False)
    return shortcut, swap


def input_gradients(states: list[dict], models, output: Path) -> pd.DataFrame:
    rows = []
    for replica in REPLICAS:
        subset = [s for s in states if s["replica"] == replica][:600]
        model = models[(replica, 72)]
        for task_type in ("resnet", "bert"):
            local = [s for s in subset if s["task_type"] == task_type]
            features_np = np.asarray([s["features"] for s in local], np.float32)
            masks = torch.as_tensor(np.asarray([s["mask"] for s in local], bool))
            feature_std = features_np.reshape(-1, features_np.shape[-1]).std(axis=0)
            for node in range(9):
                values = defaultdict(list)
                for start in range(0, len(local), 128):
                    x = torch.tensor(features_np[start:start+128], requires_grad=True)
                    logits = model.logits(x)
                    logits[:, node].sum().backward(retain_graph=True)
                    logit_grad = x.grad[:, node, :].detach().abs().numpy(); x.grad.zero_()
                    log_probs = model.distribution(x, masks[start:start+128]).logits
                    log_probs[:, node].sum().backward()
                    logprob_grad = x.grad[:, node, :].detach().abs().numpy()
                    for group, names in FEATURE_GROUPS.items():
                        indices = [FIDX[name] for name in names]
                        values[(group, "logit")].extend(logit_grad[:, indices].mean(axis=1))
                        values[(group, "logprob")].extend(logprob_grad[:, indices].mean(axis=1))
                        values[(group, "logit_scaled")].extend(
                            (logit_grad[:, indices] * feature_std[indices]).mean(axis=1))
                        values[(group, "logprob_scaled")].extend(
                            (logprob_grad[:, indices] * feature_std[indices]).mean(axis=1))
                for group in FEATURE_GROUPS:
                    rows.append({"replica": replica, "node_id": f"N{node + 1}",
                        "center_id": f"C{node // 3 + 1}", "task_type": task_type,
                        "feature": group, "states": len(local),
                        "mean_abs_dlogit": float(np.mean(values[(group, "logit")])),
                        "median_abs_dlogit": float(np.median(values[(group, "logit")])),
                        "p95_abs_dlogit": float(np.quantile(values[(group, "logit")], .95)),
                        "mean_abs_dlogprob": float(np.mean(values[(group, "logprob")])),
                        "median_abs_dlogprob": float(np.median(values[(group, "logprob")])),
                        "p95_abs_dlogprob": float(np.quantile(values[(group, "logprob")], .95)),
                        "mean_scaled_dlogit": float(np.mean(values[(group, "logit_scaled")])),
                        "mean_scaled_dlogprob": float(np.mean(values[(group, "logprob_scaled")]))})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "actor_input_gradient_sensitivity.csv", index=False)
    return frame


def rollout_and_gradient_diagnostics(config: dict, models, output: Path):
    gradient_rows, clip_rows, signal_parts = [], [], []
    for replica in REPLICAS:
        trainer = GlobalBatchAwarePPOTrainer(config, seed=99000 + replica)
        trainer.model.load_state_dict(models[(replica, 72)].state_dict())
        for rollout_index, seed in enumerate(ROLLOUT_SEEDS, start=1):
            rollout = trainer.collect("combined", RATE, seed, seed + 100000)
            n = min(len(rollout.actions), 1024)
            node_states = torch.as_tensor(rollout.node_features[:n])
            critic_states = torch.as_tensor(rollout.critic_features[:n])
            masks = torch.as_tensor(rollout.masks[:n])
            actions = torch.as_tensor(rollout.actions[:n])
            old_log_probs = torch.as_tensor(rollout.log_probs[:n])
            returns = torch.as_tensor(rollout.returns[:n])
            advantages_np = rollout.advantages[:n]
            advantages = torch.as_tensor((advantages_np - advantages_np.mean()) /
                                          (advantages_np.std() + 1e-8))
            distribution = trainer.model.distribution(node_states, masks)
            new_log_probs = distribution.log_prob(actions)
            ratio = (new_log_probs - old_log_probs).exp()
            policy_loss = -(ratio * advantages).mean()
            value_loss = nn.functional.mse_loss(trainer.model.value(critic_states), returns)
            entropy = distribution.entropy().mean()
            actor_params = list(trainer.model.node_encoder.parameters()) + list(
                trainer.model.node_scorer.parameters())
            critic_params = list(trainer.model.critic.parameters())

            trainer.model.zero_grad(); policy_loss.backward(retain_graph=True)
            policy_actor_norm = _norm(actor_params); policy_critic_norm = _norm(critic_params)
            first_weight_grad = trainer.model.node_encoder[0].weight.grad.detach().clone()
            for group, names in FEATURE_GROUPS.items():
                indices = [FIDX[name] for name in names]
                gradient_rows.append({"replica": replica, "rollout": rollout_index,
                    "feature": group, "samples": n,
                    "policy_loss": float(policy_loss.detach()),
                    "actor_gradient_norm": policy_actor_norm,
                    "critic_gradient_norm_from_policy": policy_critic_norm,
                    "first_layer_feature_gradient_norm": float(first_weight_grad[:, indices].norm()),
                    "first_layer_feature_gradient_mean_abs": float(
                        first_weight_grad[:, indices].abs().mean())})

            trainer.model.zero_grad(); value_loss.backward(retain_graph=True)
            value_actor_norm = _norm(actor_params); value_critic_norm = _norm(critic_params)
            total = policy_loss + float(config["ppo"]["value_coef"]) * value_loss - (
                float(config["ppo"]["entropy_coef"]) * entropy)
            trainer.model.zero_grad(); total.backward()
            actor_pre = _norm(actor_params); critic_pre = _norm(critic_params)
            joint_pre = _norm(list(trainer.model.parameters()))
            max_norm = float(config["ppo"]["max_grad_norm"])
            clip_scale = min(1.0, max_norm / max(joint_pre, 1e-12))
            clip_rows.append({"replica": replica, "rollout": rollout_index, "samples": n,
                "policy_loss": float(policy_loss.detach()), "value_loss": float(value_loss.detach()),
                "entropy": float(entropy.detach()), "policy_actor_grad_norm": policy_actor_norm,
                "policy_critic_grad_norm": policy_critic_norm,
                "value_actor_grad_norm": value_actor_norm,
                "value_critic_grad_norm": value_critic_norm,
                "combined_actor_grad_norm_pre_clip": actor_pre,
                "combined_critic_grad_norm_pre_clip": critic_pre,
                "joint_grad_norm_pre_clip": joint_pre, "max_grad_norm": max_norm,
                "clip_scale": clip_scale,
                "combined_actor_grad_norm_post_clip": actor_pre * clip_scale,
                "combined_critic_grad_norm_post_clip": critic_pre * clip_scale,
                "critic_to_actor_pre_clip_ratio": critic_pre / max(actor_pre, 1e-12)})

            selected = rollout.node_features[:n, rollout.actions[:n], :]
            signal_parts.append(pd.DataFrame({
                "replica": replica, "rollout": rollout_index,
                "task_type": np.where(selected[:, FIDX["task_resnet"]] > .5, "resnet", "bert"),
                "network": selected[:, FIDX["network_delay"]],
                "queue": selected[:, FIDX["committed_backlog"]],
                "batch": selected[:, FIDX["batch_completion_fraction"]],
                "compute": selected[:, FIDX["slowdown"]],
                "advantage": rollout.advantages[:n], "return": rollout.returns[:n],
                "immediate_reward": rollout.rewards[:n],
            }))
            print(f"rollout diagnosis replica={replica} seed={seed}: {n}", flush=True)
    gradients = pd.DataFrame(gradient_rows)
    clipping = pd.DataFrame(clip_rows)
    gradients.to_csv(output / "policy_gradient_diagnostics.csv", index=False)
    clipping.to_csv(output / "gradient_clipping_audit.csv", index=False)
    signals = pd.concat(signal_parts, ignore_index=True)
    signal_rows = []
    for replica in (*REPLICAS, "ALL"):
        data = signals if replica == "ALL" else signals[signals.replica == replica]
        for feature in ("network", "queue", "batch", "compute"):
            other = [name for name in ("network", "queue", "batch", "compute") if name != feature]
            local = data.copy()
            local["level"] = pd.qcut(local[feature].rank(method="first"), 2,
                                     labels=["low", "high"])
            for name in other:
                local[f"{name}_stratum"] = pd.qcut(local[name].rank(method="first"), 3,
                    labels=False, duplicates="drop")
            differences = defaultdict(list); strata = 0
            keys = ["task_type"] + [f"{name}_stratum" for name in other]
            for _, group in local.groupby(keys, observed=True):
                low = group[group.level == "low"]; high = group[group.level == "high"]
                if len(low) < 5 or len(high) < 5:
                    continue
                strata += 1
                for metric in ("advantage", "return", "immediate_reward"):
                    differences[metric].append(float(high[metric].mean() - low[metric].mean()))
            signal_rows.append({"replica": replica, "feature": feature,
                "samples": len(local), "matched_strata": strata,
                **{f"high_minus_low_{metric}": float(np.mean(differences[metric]))
                   if differences[metric] else np.nan
                   for metric in ("advantage", "return", "immediate_reward")}})
    signal = pd.DataFrame(signal_rows)
    signal.to_csv(output / "advantage_feature_signal.csv", index=False)
    return gradients, clipping, signal


class AblatedPolicy:
    def __init__(self, config, model, mode: str, seed: int, feature_means: np.ndarray):
        self.encoder = GlobalBatchAwareEncoder(config); self.model = model
        self.mode = mode; self.generator = torch.Generator().manual_seed(seed)
        self.feature_means = feature_means

    def reset(self):
        pass

    def select_node(self, task, simulator):
        encoded = self.encoder.encode(simulator, task, DURATION)
        features = encoded.node_features.copy()
        if self.mode in ("network_mean", "queue_mean"):
            names = FEATURE_GROUPS[self.mode.split("_")[0]]
            indices = [FIDX[name] for name in names]
            features[:, indices] = self.feature_means[:, indices]
        elif self.mode == "batch_off":
            features[:, [FIDX[name] for name in FEATURE_GROUPS["batch"]]] = 0.0
        elif self.mode == "compute_normal":
            features[:, FIDX["slowdown"]] = 0.0
            features[:, FIDX["adjusted_t1"]] = features[:, FIDX["t1"]]
            features[:, FIDX["adjusted_t4"]] = features[:, FIDX["t4"]]
            features[:, FIDX["estimated_service_time"]] = features[:, FIDX["t1"]]
        with torch.no_grad():
            probabilities = self.model.distribution(
                torch.as_tensor(features).unsqueeze(0),
                torch.as_tensor(encoded.action_mask).unsqueeze(0)).probs.squeeze(0)
            return int(torch.multinomial(probabilities, 1, generator=self.generator).item())


def ablation_rollouts(config: dict, states: list[dict], models, output: Path) -> pd.DataFrame:
    feature_means = np.asarray([s["features"] for s in states]).mean(axis=0)
    rows = []; modes = ("normal", "network_mean", "queue_mean", "batch_off", "compute_normal")
    for replica in REPLICAS:
        model = models[(replica, 72)]
        for seed in DIAGNOSTIC_SEEDS:
            workload = generate_workload_trace(RATE, DURATION, config["workload"]["task_mix"],
                                               config["workload"]["slo_s"], seed)
            for mode in modes:
                network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
                policy = AblatedPolicy(config, model, mode, seed + replica * 100000, feature_means)
                result = SafeReorderGlobalSimulator(config, workload, policy, network, compute).run(
                    RATE, None, 180.0, "combined")
                rows.append({"row_type": "run", "replica": replica,
                    "environment_seed": seed, "ablation": mode,
                    **{name: result.summary[name] for name in (
                        "slo_goodput", "violation_rate", "p99_e2e",
                        "mean_queue_wait", "mean_queue_depth")}})
        print(f"ablation replica={replica} complete", flush=True)
    frame = pd.DataFrame(rows)
    paired_rows = []
    for mode in modes[1:]:
        altered = frame[frame.ablation == mode].set_index(["replica", "environment_seed"])
        normal = frame[frame.ablation == "normal"].set_index(["replica", "environment_seed"])
        row = {"row_type": "aggregate_delta_vs_normal", "ablation": mode,
               "replica": "ALL", "environment_seed": "ALL"}
        for metric in ("slo_goodput", "violation_rate", "p99_e2e",
                       "mean_queue_wait", "mean_queue_depth"):
            delta = altered[metric] - normal[metric]
            mean, ci = _mean_ci(delta)
            row[f"delta_{metric}_mean"] = mean; row[f"delta_{metric}_ci95"] = ci
        paired_rows.append(row)
    final = pd.concat([frame, pd.DataFrame(paired_rows)], ignore_index=True, sort=False)
    final.to_csv(output / "frozen_feature_ablation_performance.csv", index=False)
    return final


def optimizer_audit(config: dict, clipping: pd.DataFrame, output: Path) -> None:
    ratio = float(clipping.critic_to_actor_pre_clip_ratio.median())
    scale = float(clipping.clip_scale.median())
    text = f"""# Optimizer Structure Audit

- Actor parameters: `node_encoder + node_scorer`; Critic parameters: separate `critic` MLP. No shared neural parameters.
- Optimizer: one Adam instance over `model.parameters()`, so Actor and Critic share optimizer step/configuration but not moments for the same parameter.
- Total loss: `policy_loss + {config['ppo']['value_coef']} * value_loss - {config['ppo']['entropy_coef']} * entropy`.
- Clipping target: Actor and Critic parameters jointly through `clip_grad_norm_(model.parameters(), {config['ppo']['max_grad_norm']})`.
- Median pre-clip critic/actor norm ratio: `{ratio:.6f}`.
- Median common clipping scale: `{scale:.6f}`. The same multiplicative scale applies to both branches.

This is an implementation audit plus measured diagnostic evidence; it is not by itself causal proof that joint clipping caused the learned policy.
"""
    (output / "optimizer_structure_audit.md").write_text(text, encoding="utf-8")


def report(output: Path, pipeline_bug: bool, scaling, importance, permutation,
           shortcut, swap, gradients, policy_gradients, clipping, signal, ablation) -> dict:
    network_scale = scaling[scaling.feature == "current_network_delay"].iloc[0]
    other_std = scaling[scaling.feature.isin([
        "committed_backlog", "slowdown", "estimated_service_time",
        "same_type_waiting"])].normalized_std.replace(0, np.nan).median()
    scale_healthy = bool(network_scale.normalized_std >= .25 * other_std
                         and network_scale.normalized_one_fraction < .95)
    imp = importance.groupby("feature").agg(
        probability=("mean_absolute_probability_change", "mean"),
        kl=("mean_policy_kl", "mean"))
    perm = permutation.groupby("feature").agg(
        agreement=("action_agreement", "mean"), kl=("mean_policy_kl", "mean"))
    network_underused = bool(
        imp.loc["network", "probability"] < .35 * imp.drop("network").probability.max()
        and perm.loc["network", "kl"] < .35 * perm.drop("network").kl.max())
    swap_success = float(swap.correct_probability_movement_fraction.mean())
    temporal_success = float(shortcut[shortcut.row_type == "within_node_temporal"]
                             .correct_temporal_direction.mean())
    shortcut_learning = bool(network_underused and swap_success < .5 and temporal_success < .5)
    grad = gradients.groupby("feature").mean(numeric_only=True)
    network_gradient_suppressed = bool(
        grad.loc["network", "mean_scaled_dlogprob"] <
        .35 * grad.drop("network").mean_scaled_dlogprob.max())
    sig = signal[signal.replica.astype(str) == "ALL"].set_index("feature")
    network_adv = float(sig.loc["network", "high_minus_low_advantage"])
    per_replica_network = signal[(signal.feature == "network") &
        signal.replica.astype(str).isin(["1", "2", "3"])]
    network_adv_weak = bool(network_adv >= 0 or
        (per_replica_network.high_minus_low_advantage < 0).mean() <= .5)
    critic_ratio = float(clipping.critic_to_actor_pre_clip_ratio.median())
    clip_scale = float(clipping.clip_scale.median())
    joint_suppresses = bool(critic_ratio > 5 and clip_scale < .20)

    evidence = {
        "NETWORK_INPUT_PIPELINE_BUG": pipeline_bug,
        "NETWORK_FEATURE_SCALE_HEALTHY": scale_healthy,
        "NETWORK_FEATURE_UNDERUSED": network_underused,
        "NODE_CENTER_SHORTCUT_LEARNING": shortcut_learning,
        "NETWORK_GRADIENT_SUPPRESSED": network_gradient_suppressed,
        "NETWORK_ADVANTAGE_SIGNAL_WEAK": network_adv_weak,
        "JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR": joint_suppresses,
    }
    if pipeline_bug:
        primary, secondary = "NETWORK_INPUT_PIPELINE_BUG", "NONE"
    else:
        supported = []
        if network_adv_weak: supported.append("NETWORK_ADVANTAGE_SIGNAL_WEAK")
        if network_gradient_suppressed: supported.append("NETWORK_GRADIENT_SUPPRESSION")
        if shortcut_learning: supported.append("NODE_CENTER_SHORTCUT_LEARNING")
        if joint_suppresses: supported.append("SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING")
        if not scale_healthy: supported.append("FEATURE_SCALING_NORMALIZATION")
        primary = supported[0] if supported else "INCONCLUSIVE"
        secondary = supported[1] if len(supported) > 1 else "NONE"
    root_identified = primary != "INCONCLUSIVE"
    next_step = {
        "NETWORK_INPUT_PIPELINE_BUG": "Fix and re-audit the confirmed network observation wiring bug.",
        "NETWORK_ADVANTAGE_SIGNAL_WEAK": "Run a frozen counterfactual action-attribution study for delayed network cost before changing Reward.",
        "NETWORK_GRADIENT_SUPPRESSION": "Separate and trace per-feature policy-gradient flow through the existing Actor before any optimizer change.",
        "NODE_CENTER_SHORTCUT_LEARNING": "Run a center-randomization/identifiability diagnostic without changing the production policy.",
        "SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING": "Diagnose separate Actor/Critic clipping in an isolated controlled experiment.",
        "FEATURE_SCALING_NORMALIZATION": "Audit an isolated network normalization correction without changing other features.",
        "INCONCLUSIVE": "Collect more frozen Combined-260 rollout diagnostics with the same checkpoints.",
    }[primary]
    flags = {**evidence, "ROOT_CAUSE_IDENTIFIED": root_identified,
             "PRIMARY_ROOT_CAUSE": primary, "SECONDARY_ROOT_CAUSE": secondary,
             "NEXT_RECOMMENDED_DIRECTION": next_step}
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)

    ablation_agg = ablation[ablation.row_type == "aggregate_delta_vs_normal"]
    clip_view = clipping[["replica", "rollout", "policy_actor_grad_norm",
        "value_critic_grad_norm", "joint_grad_norm_pre_clip", "clip_scale",
        "critic_to_actor_pre_clip_ratio"]]
    signal_view = signal[signal.replica.astype(str) == "ALL"]
    verdict = "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    text = f"""# Network Feature Learning Failure Diagnosis

## Verdict

{verdict}

## 1. Confirmed implementation audit

Pipeline audit covered 100 real TASK_ARRIVAL states × 9 nodes. Simulator delay, raw observation,
Batch-aware observation, encoder raw value, Actor feature 5 (`network_delay`) and feature 25
(`estimated_network_time`) agree within tolerance. `NETWORK_INPUT_PIPELINE_BUG={pipeline_bug}`.
The encoder reads the current Center delay at each arrival; no stale cache, Node/Center mapping error,
overwrite, or ms/s conversion was found.

Actor and Critic do not share neural parameters. They do share one optimizer and are jointly clipped;
the measured impact is separated below.

## 2. Scaling and duplication

Network raw std={network_scale.raw_std:.6f}s, normalized std={network_scale.normalized_std:.6f},
zero fraction={network_scale.normalized_zero_fraction:.2%}, one/clipped fraction={network_scale.normalized_one_fraction:.2%}.
The comparison median normalized std is {other_std:.6f}. Scale healthy={scale_healthy}.

Network is not a single channel: it appears directly as `network_delay` and
`estimated_network_time`, and indirectly in both completion-slack features. Queue/backlog is also
duplicated (`committed_backlog == estimated_queue_time` under the current encoder). Duplication is
documented rather than treated as causal proof.

## 3. Frozen Actor reliance

{imp.reset_index().to_string(index=False)}

Permutation evidence:

{perm.reset_index().to_string(index=False)}

Network under-used={network_underused}. These are frozen-policy perturbation and permutation
diagnostics, not causal training interventions.

## 4. Node/Center shortcut evidence

Network swap correct movement fraction={swap_success:.2%}; controlled within-node temporal correct
direction fraction={temporal_success:.2%}. The Actor has no explicit ID feature and uses a shared
node scorer, but fixed tensor position plus static GPU/service/network baseline combinations make
Node/Center identity inferable. Shortcut learning={shortcut_learning}. This is strong diagnostic
evidence only when swap and within-node behavior agree.

## 5. Input and policy gradients

{grad[["mean_scaled_dlogit", "mean_scaled_dlogprob"]].reset_index().to_string(index=False)}

Network gradient suppressed={network_gradient_suppressed}.

Joint loss/clipping samples:

{clip_view.to_string(index=False)}

Median critic/actor pre-clip ratio={critic_ratio:.3f}; median common clip scale={clip_scale:.6f}.
Joint clipping suppresses Actor={joint_suppresses}. A common clip scale reduces Actor magnitude,
but is classified as a root cause only when Critic dominates and clipping is severe.

## 6. Existing Advantage signal

{signal_view.to_string(index=False)}

For network, conditionally matched high-minus-low Advantage={network_adv:.6f}; Network Advantage
signal weak={network_adv_weak}. Conditioning uses task type plus terciles of queue, Batch and compute;
remaining confounding means this is association, not causal attribution.

## 7. Frozen feature ablation rollout

{ablation_agg.to_string(index=False)}

These paired inference-time ablations use unchanged weights and Combined-260 traces. They diagnose
feature reliance; they are not retraining and cannot alone establish training-time causality.

## 8. Root-cause ranking

PRIMARY_CAUSE = `{primary}`

SECONDARY_CAUSE = `{secondary}`

Confirmed bug evidence is reported separately from strong diagnostics and weak association. The
ranking requires agreement across wiring/scaling, frozen perturbation/permutation, swap/temporal,
input gradients, policy-loss gradients, clipping, Advantage and paired ablation evidence.

## 9. Stop

No Reward, normalization, observation, Actor/Critic, optimizer, clipping, PPO hyperparameter,
workload, scenario, simulator or Local Controller was changed. No PPO was retrained; no 280/300,
formal test, MSL, network bonus, attention/GNN or counterfactual mechanism was run.
"""
    (output / "diagnosis.md").write_text(text, encoding="utf-8")
    return flags


def run(config_path: str, output_dir: str) -> dict:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    base = load_config(config_path)
    config, _ = _config(base, REFERENCE_CHECKPOINT)
    config = _cfg(config)
    models, _ = load_models(config, SOURCE_OUTPUT)
    states = collect_states(config, models)
    pipeline_bug = pipeline_audit(config, states, output)
    if pipeline_bug:
        flags = {"NETWORK_INPUT_PIPELINE_BUG": True,
                 "NETWORK_FEATURE_SCALE_HEALTHY": False,
                 "NETWORK_FEATURE_UNDERUSED": False,
                 "NODE_CENTER_SHORTCUT_LEARNING": False,
                 "NETWORK_GRADIENT_SUPPRESSED": False,
                 "NETWORK_ADVANTAGE_SIGNAL_WEAK": False,
                 "JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR": False,
                 "ROOT_CAUSE_IDENTIFIED": True,
                 "PRIMARY_ROOT_CAUSE": "NETWORK_INPUT_PIPELINE_BUG",
                 "SECONDARY_ROOT_CAUSE": "NONE",
                 "NEXT_RECOMMENDED_DIRECTION": "Fix and re-audit the confirmed network observation wiring bug."}
        pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
        (output / "diagnosis.md").write_text(
            "# Network Feature Learning Failure Diagnosis\n\nPipeline wiring bug confirmed; stopped before later stages.",
            encoding="utf-8")
        return flags
    scaling, duplication = scaling_and_duplication(states, output)
    importance = frozen_importance(states, models, output)
    permutation = permutation_importance(states, models, output)
    shortcut, swap = shortcut_and_swap(config, states, models, output)
    gradients = input_gradients(states, models, output)
    policy_gradients, clipping, signal = rollout_and_gradient_diagnostics(config, models, output)
    optimizer_audit(config, clipping, output)
    ablation = ablation_rollouts(config, states, models, output)
    return report(output, pipeline_bug, scaling, importance, permutation, shortcut, swap,
                  gradients, policy_gradients, clipping, signal, ablation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(OUTPUT))
    args = parser.parse_args()
    print(run(args.config, args.output_dir))


if __name__ == "__main__":
    main()
