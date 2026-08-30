from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import load_config
from src.experiments.global_ppo_dynamic_network_analyze import (
    DEVELOPMENT_SEEDS, DURATION, RATE, WINDOWS, _cfg, load_models,
)
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.experiments import network_feature_learning_failure_diagnosis as previous
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import FIDX, GlobalBatchAwareEncoder
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/center_identity_network_shortcut_diagnosis")
SOURCE_OUTPUT = Path("outputs/global_ppo_dynamic_network_diagnosis")
STATE_CACHE = Path("outputs/network_feature_learning_failure_diagnosis/diagnostic_states.pt")
REPLICAS = (1, 2, 3)
ROLLOUT_SEEDS = DEVELOPMENT_SEEDS[:3]
STATIC_FEATURES = (
    "gpu_A100", "gpu_T4", "t1", "t4", "t4_per_task", "batch_compute_saving",
)
NETWORK_DERIVED = (
    "network_delay", "estimated_network_time", "estimated_fifo_completion_slack",
    "estimated_batch_completion_slack",
)


def _mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    ci = 0.0 if len(values) == 1 else float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, ci


def _rank_desc(values):
    order = np.argsort(-np.asarray(values))
    ranks = np.empty(len(order), dtype=int); ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def _center_values(node_values):
    values = np.asarray(node_values)
    return np.asarray([values[..., start:start + 3].sum(axis=-1)
                       for start in range(0, 9, 3)]).T


def _linear_probe(x_train, y_train, x_test, y_test, classes, seed):
    torch.manual_seed(seed)
    model = nn.Linear(x_train.shape[1], classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=.05, weight_decay=1e-4)
    xt = torch.as_tensor(x_train, dtype=torch.float32)
    yt = torch.as_tensor(y_train, dtype=torch.long)
    for _ in range(500):
        logits = model(xt); loss = nn.functional.cross_entropy(logits, yt)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        train_prediction = model(xt).argmax(1).numpy()
        test_prediction = model(torch.as_tensor(x_test, dtype=torch.float32)).argmax(1).numpy()
    confusion = np.zeros((classes, classes), dtype=int)
    for truth, prediction in zip(y_test, test_prediction):
        confusion[int(truth), int(prediction)] += 1
    return float(np.mean(train_prediction == y_train)), float(np.mean(test_prediction == y_test)), confusion


def topology_data(config):
    centers = config["topology"]["centers"]
    baselines = np.asarray([float(center["base_network_delay_s"]) for center in centers])
    nodes = [node for center in centers for node in center["nodes"]]
    return centers, nodes, baselines


def decomposition(config, states, output):
    _, _, baselines = topology_data(config); rows = []
    for state in states:
        for node, raw in enumerate(state["raw_nodes"]):
            center = node // 3; current = float(raw["network_delay"])
            rows.append({"replica": state["replica"], "environment_seed": state["seed"],
                "state_ordinal": state["ordinal"], "timestamp": state["time"],
                "node_id": raw["node_id"], "center_id": raw["center_id"],
                "baseline_delay": baselines[center],
                "dynamic_component": current - baselines[center],
                "current_delay": current,
                "decomposition_error": current - (baselines[center] + current - baselines[center]),
                "trace_semantics": "absolute step trace; residual=current-baseline"})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "network_delay_decomposition.csv", index=False)
    return frame


def identifiability_probe(states, output):
    # Use one replica only because observation contents are environment states, not model-dependent.
    unique_states = [state for state in states if state["replica"] == 1]
    rows = []
    for state in unique_states:
        for node in range(9):
            rows.append({"seed": state["seed"], "node": node, "center": node // 3,
                "features": state["features"][node, [FIDX[name] for name in STATIC_FEATURES]]})
    train = [row for row in rows if row["seed"] in ROLLOUT_SEEDS[:2]]
    test = [row for row in rows if row["seed"] == ROLLOUT_SEEDS[2]]
    x_train = np.asarray([row["features"] for row in train], np.float32)
    x_test = np.asarray([row["features"] for row in test], np.float32)
    summaries, confusion_rows = [], []
    for label, classes in (("center", 3), ("node", 9)):
        y_train = np.asarray([row[label] for row in train]); y_test = np.asarray([row[label] for row in test])
        train_acc, test_acc, confusion = _linear_probe(
            x_train, y_train, x_test, y_test, classes, 20260901 + classes)
        summaries.append({"probe": f"{label}_from_static_content", "classifier": "linear_softmax",
            "retained_features": "|".join(STATIC_FEATURES), "train_seed_count": 2,
            "test_seed_count": 1, "train_samples": len(train), "test_samples": len(test),
            "train_accuracy": train_acc, "test_accuracy": test_acc,
            "majority_class_baseline": float(np.bincount(y_test, minlength=classes).max() / len(y_test)),
            "shared_actor_can_access_row_slot": False})
        for truth in range(classes):
            for prediction in range(classes):
                confusion_rows.append({"probe": label, "true_class": truth + 1,
                    "predicted_class": prediction + 1, "count": int(confusion[truth, prediction])})
    # Row slot is an external upper bound, not an Actor input feature.
    summaries.append({"probe": "node_from_external_row_slot_upper_bound",
        "classifier": "identity_lookup", "retained_features": "external row slot",
        "train_seed_count": 2, "test_seed_count": 1, "train_samples": len(train),
        "test_samples": len(test), "train_accuracy": 1.0, "test_accuracy": 1.0,
        "majority_class_baseline": 1 / 9, "shared_actor_can_access_row_slot": False})
    summary = pd.DataFrame(summaries); confusion_frame = pd.DataFrame(confusion_rows)
    summary.to_csv(output / "center_identifiability_summary.csv", index=False)
    confusion_frame.to_csv(output / "center_identifiability_confusion.csv", index=False)
    return summary, confusion_frame


def transform_network(config, state, new_baselines=None, new_residuals=None):
    encoder = GlobalBatchAwareEncoder(config)
    _, _, baselines = topology_data(config)
    features = state["features"].copy(); audit = []
    for node, raw in enumerate(state["raw_nodes"]):
        center = node // 3; old_current = float(raw["network_delay"])
        residual = old_current - baselines[center]
        baseline = baselines[center] if new_baselines is None else float(new_baselines[center])
        dynamic = residual if new_residuals is None else float(new_residuals[center])
        new_current = baseline + dynamic
        fifo_slack = float(raw["estimated_fifo_completion_slack"]) - (new_current - old_current)
        batch_slack = float(raw["estimated_batch_completion_slack"]) - (new_current - old_current)
        expected = {
            "network_delay": encoder._clip(new_current, encoder.network_scale),
            "estimated_network_time": encoder._clip(new_current, encoder.max_slo),
            "estimated_fifo_completion_slack": encoder._slack(fifo_slack, state["task_slo"]),
            "estimated_batch_completion_slack": encoder._slack(batch_slack, state["task_slo"]),
        }
        for name, value in expected.items():
            features[node, FIDX[name]] = value
        reconstructed_fifo = state["task_slo"] - new_current - raw["committed_backlog"] - raw["adjusted_t1"]
        post_same = raw["post_dispatch_same_type_count"]
        service = raw["adjusted_t4"] if post_same >= encoder.batch_size else raw["adjusted_t1"]
        reconstructed_batch = state["task_slo"] - new_current - raw["committed_backlog"] - service
        audit.append({"node_id": raw["node_id"], "center_id": raw["center_id"],
            "old_current_delay": old_current, "new_baseline": baseline,
            "preserved_dynamic_residual": dynamic, "new_current_delay": new_current,
            "expected_network_delay_feature": expected["network_delay"],
            "actual_network_delay_feature": features[node, FIDX["network_delay"]],
            "expected_estimated_network_time": expected["estimated_network_time"],
            "actual_estimated_network_time": features[node, FIDX["estimated_network_time"]],
            "expected_fifo_slack_feature": expected["estimated_fifo_completion_slack"],
            "actual_fifo_slack_feature": features[node, FIDX["estimated_fifo_completion_slack"]],
            "expected_batch_slack_feature": expected["estimated_batch_completion_slack"],
            "actual_batch_slack_feature": features[node, FIDX["estimated_batch_completion_slack"]],
            "fifo_slack_reconstruction_error": fifo_slack - reconstructed_fifo,
            "batch_slack_reconstruction_error": batch_slack - reconstructed_batch})
    return features, audit


def model_outputs(model, features, mask):
    with torch.no_grad():
        tensor = torch.as_tensor(features).unsqueeze(0)
        logits = model.logits(tensor).squeeze(0).numpy()
        probability = model.distribution(tensor, torch.as_tensor(mask).unsqueeze(0)).probs.squeeze(0).numpy()
    return logits, probability


def counterfactual_analysis(config, states, models, output):
    _, _, baselines = topology_data(config)
    permutations = list(itertools.permutations(baselines.tolist()))
    permutation_rows, equal_rows, residual_rows, audit_rows, score_rows = [], [], [], [], []
    score_state_keys = set((state["replica"], state["seed"], state["ordinal"])
        for replica in REPLICAS for state in [s for s in states if s["replica"] == replica][:100])
    for state in states:
        replica = state["replica"]; model = models[(replica, 72)]
        original_logits, original_probability = model_outputs(model, state["features"], state["mask"])
        original_center = _center_values(original_probability).reshape(-1)
        original_rank = _rank_desc(original_center)
        residuals = np.asarray([state["raw_nodes"][center * 3]["network_delay"] - baselines[center]
                                for center in range(3)])
        metadata = {"replica": replica, "environment_seed": state["seed"],
            "state_ordinal": state["ordinal"], "timestamp": state["time"],
            "task_type": state["task_type"]}

        if (replica, state["seed"], state["ordinal"]) in score_state_keys:
            for node in range(9):
                score_rows.append({**metadata, "variant": "original", "node_id": f"N{node+1}",
                    "center_id": f"C{node//3+1}", "network_delay": state["raw_nodes"][node]["network_delay"],
                    "actor_logit": original_logits[node], "probability": original_probability[node],
                    "score_rank": int(_rank_desc(original_logits)[node]),
                    "probability_rank": int(_rank_desc(original_probability)[node])})

        for permutation_index, permutation in enumerate(permutations):
            transformed, audit = transform_network(config, state, new_baselines=permutation)
            logits, probability = model_outputs(model, transformed, state["mask"])
            centers = _center_values(probability).reshape(-1); ranks = _rank_desc(centers)
            label = "identity" if np.allclose(permutation, baselines) else f"perm_{permutation_index}"
            if state is states[0]:
                for row in audit:
                    audit_rows.append({"variant": label, **row})
            for center in range(3):
                delta_baseline = float(permutation[center] - baselines[center])
                delta_probability = float(centers[center] - original_center[center])
                moved = abs(delta_baseline) > 1e-12
                correct = (delta_probability < 0 if delta_baseline > 0 else
                           delta_probability > 0 if delta_baseline < 0 else True)
                permutation_rows.append({**metadata, "permutation": label,
                    "baseline_mapping": json.dumps(list(permutation)), "center_id": f"C{center+1}",
                    "original_baseline": baselines[center], "permuted_baseline": permutation[center],
                    "dynamic_residual": residuals[center],
                    "original_current_delay": baselines[center] + residuals[center],
                    "permuted_current_delay": permutation[center] + residuals[center],
                    "original_center_probability": original_center[center],
                    "permuted_center_probability": centers[center],
                    "probability_movement": delta_probability, "baseline_moved": moved,
                    "correct_network_following_direction": bool(correct),
                    "identity_sticking_direction": bool(moved and not correct),
                    "original_center_rank": int(original_rank[center]),
                    "permuted_center_rank": int(ranks[center]),
                    "center_rank_preserved": bool(original_rank[center] == ranks[center])})
            if ((replica, state["seed"], state["ordinal"]) in score_state_keys
                    and label != "identity"):
                for node in range(9):
                    score_rows.append({**metadata, "variant": label, "node_id": f"N{node+1}",
                        "center_id": f"C{node//3+1}",
                        "network_delay": permutation[node//3] + residuals[node//3],
                        "actor_logit": logits[node], "probability": probability[node],
                        "score_rank": int(_rank_desc(logits)[node]),
                        "probability_rank": int(_rank_desc(probability)[node])})

        equal_baseline = np.repeat(np.median(baselines), 3)
        equal_features, audit = transform_network(config, state, new_baselines=equal_baseline)
        equal_logits, equal_probability = model_outputs(model, equal_features, state["mask"])
        equal_center = _center_values(equal_probability).reshape(-1); equal_rank = _rank_desc(equal_center)
        for center in range(3):
            equal_rows.append({**metadata, "center_id": f"C{center+1}",
                "original_baseline": baselines[center], "equalized_baseline": equal_baseline[center],
                "dynamic_residual": residuals[center],
                "original_center_probability": original_center[center],
                "equalized_center_probability": equal_center[center],
                "probability_movement": equal_center[center] - original_center[center],
                "original_center_rank": int(original_rank[center]),
                "equalized_center_rank": int(equal_rank[center]),
                "rank_preserved": bool(original_rank[center] == equal_rank[center])})
        if (replica, state["seed"], state["ordinal"]) in score_state_keys:
            for node in range(9):
                score_rows.append({**metadata, "variant": "equalized", "node_id": f"N{node+1}",
                    "center_id": f"C{node//3+1}",
                    "network_delay": equal_baseline[node//3] + residuals[node//3],
                    "actor_logit": equal_logits[node], "probability": equal_probability[node],
                    "score_rank": int(_rank_desc(equal_logits)[node]),
                    "probability_rank": int(_rank_desc(equal_probability)[node])})

        affected = np.where(residuals > 1e-9)[0]
        if len(affected) == 1:
            bad_center = int(affected[0])
            for recipient in range(3):
                if recipient == bad_center:
                    continue
                swapped_residual = residuals.copy()
                swapped_residual[bad_center], swapped_residual[recipient] = (
                    swapped_residual[recipient], swapped_residual[bad_center])
                residual_features, _ = transform_network(config, state, new_residuals=swapped_residual)
                residual_logits, residual_probability = model_outputs(model, residual_features, state["mask"])
                residual_center = _center_values(residual_probability).reshape(-1)
                for center in (bad_center, recipient):
                    delta_residual = swapped_residual[center] - residuals[center]
                    delta_probability = residual_center[center] - original_center[center]
                    correct = delta_probability < 0 if delta_residual > 0 else delta_probability > 0
                    residual_rows.append({**metadata, "swap": f"C{bad_center+1}_C{recipient+1}",
                        "center_id": f"C{center+1}", "original_residual": residuals[center],
                        "swapped_residual": swapped_residual[center],
                        "residual_movement": delta_residual,
                        "original_center_probability": original_center[center],
                        "swapped_center_probability": residual_center[center],
                        "probability_movement": delta_probability,
                        "correct_residual_following_direction": bool(correct)})
                if (replica, state["seed"], state["ordinal"]) in score_state_keys:
                    for node in range(9):
                        score_rows.append({**metadata, "variant": f"residual_C{bad_center+1}_C{recipient+1}",
                            "node_id": f"N{node+1}", "center_id": f"C{node//3+1}",
                            "network_delay": baselines[node//3] + swapped_residual[node//3],
                            "actor_logit": residual_logits[node], "probability": residual_probability[node],
                            "score_rank": int(_rank_desc(residual_logits)[node]),
                            "probability_rank": int(_rank_desc(residual_probability)[node])})

    permutations_frame = pd.DataFrame(permutation_rows)
    equal_frame = pd.DataFrame(equal_rows); residual_frame = pd.DataFrame(residual_rows)
    audit_frame = pd.DataFrame(audit_rows); score_frame = pd.DataFrame(score_rows)
    for column in [c for c in audit_frame if c.endswith("error")]:
        audit_frame[column] = audit_frame[column].abs()
    audit_frame["features_consistent"] = audit_frame[[
        c for c in audit_frame if c.endswith("error")]].max(axis=1) < 1e-6
    permutations_frame.to_csv(output / "center_baseline_permutation.csv", index=False)
    equal_frame.to_csv(output / "equalized_baseline_response.csv", index=False)
    residual_frame.to_csv(output / "dynamic_residual_swap.csv", index=False)
    audit_frame.to_csv(output / "counterfactual_consistency_audit.csv", index=False)
    score_frame.to_csv(output / "actor_score_rank_response.csv", index=False)
    return permutations_frame, equal_frame, residual_frame, audit_frame, score_frame


class CounterfactualPolicy:
    name = "frozen_counterfactual_global_ppo"

    def __init__(self, config, model, mode, seed, baseline_permutation):
        self.config = config; self.model = model; self.mode = mode
        self.encoder = GlobalBatchAwareEncoder(config)
        self.generator = torch.Generator().manual_seed(seed)
        self.baseline_permutation = baseline_permutation

    def reset(self):
        pass

    def select_node(self, task, simulator):
        encoded = self.encoder.encode(simulator, task, DURATION)
        state = {"features": encoded.node_features, "raw_nodes": encoded.raw_nodes,
                 "task_slo": float(task.slo_s)}
        if self.mode == "normal":
            features = encoded.node_features
        elif self.mode == "baseline_permutation":
            features, _ = transform_network(self.config, state,
                                             new_baselines=self.baseline_permutation)
        else:
            _, _, baselines = topology_data(self.config)
            features, _ = transform_network(self.config, state,
                                             new_baselines=np.repeat(np.median(baselines), 3))
        with torch.no_grad():
            probability = self.model.distribution(
                torch.as_tensor(features).unsqueeze(0),
                torch.as_tensor(encoded.action_mask).unsqueeze(0)).probs.squeeze(0)
            return int(torch.multinomial(probability, 1, generator=self.generator).item())


def counterfactual_rollout(config, models, output):
    _, _, baselines = topology_data(config)
    baseline_permutation = np.asarray([baselines[1], baselines[2], baselines[0]])
    rows = []
    for replica in REPLICAS:
        model = models[(replica, 72)]
        for seed in ROLLOUT_SEEDS:
            workload = generate_workload_trace(
                RATE, DURATION, config["workload"]["task_mix"], config["workload"]["slo_s"], seed)
            for mode in ("normal", "baseline_permutation", "equalized_baseline"):
                network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
                policy = CounterfactualPolicy(
                    config, model, mode, seed + replica * 100000, baseline_permutation)
                result = SafeReorderGlobalSimulator(config, workload, policy, network, compute).run(
                    RATE, None, 180.0, "combined")
                rows.append({"row_type": "run", "replica": replica,
                    "environment_seed": seed, "mode": mode,
                    **{metric: result.summary[metric] for metric in (
                        "slo_goodput", "violation_rate", "p99_e2e",
                        "mean_queue_wait", "mean_queue_depth")}})
        print(f"counterfactual rollout replica={replica} complete", flush=True)
    frame = pd.DataFrame(rows); aggregate = []
    normal = frame[frame.mode == "normal"].set_index(["replica", "environment_seed"])
    for mode in ("baseline_permutation", "equalized_baseline"):
        changed = frame[frame.mode == mode].set_index(["replica", "environment_seed"])
        row = {"row_type": "aggregate_delta_vs_normal", "replica": "ALL",
               "environment_seed": "ALL", "mode": mode}
        for metric in ("slo_goodput", "violation_rate", "p99_e2e",
                       "mean_queue_wait", "mean_queue_depth"):
            mean, ci = _mean_ci(changed[metric] - normal[metric])
            row[f"delta_{metric}_mean"] = mean; row[f"delta_{metric}_ci95"] = ci
        aggregate.append(row)
    final = pd.concat([frame, pd.DataFrame(aggregate)], ignore_index=True, sort=False)
    final.to_csv(output / "frozen_counterfactual_rollout.csv", index=False)
    return final


def summarize_and_report(identifiability, permutations, equalized, residual, audit,
                         score, rollouts, output):
    moved = permutations[permutations.baseline_moved.astype(bool)]
    replica_rows = []
    for replica in REPLICAS:
        local = moved[moved.replica == replica]
        residual_local = residual[residual.replica == replica]
        replica_rows.append({"replica": replica,
            "baseline_network_following_fraction": float(local.correct_network_following_direction.mean()),
            "center_identity_sticking_fraction": float(local.identity_sticking_direction.mean()),
            "center_rank_preserved_fraction": float(local.center_rank_preserved.mean()),
            "mean_abs_baseline_probability_movement": float(local.probability_movement.abs().mean()),
            "dynamic_residual_following_fraction": float(
                residual_local.correct_residual_following_direction.mean()),
            "mean_abs_residual_probability_movement": float(
                residual_local.probability_movement.abs().mean()),
            "network_following": bool(local.correct_network_following_direction.mean() > .60),
            "identity_sticking": bool(local.correct_network_following_direction.mean() < .40)})
    replica_summary = pd.DataFrame(replica_rows)
    replica_summary.to_csv(output / "replica_network_following_summary.csv", index=False)

    center_acc = float(identifiability[identifiability.probe ==
        "center_from_static_content"].test_accuracy.iloc[0])
    node_acc = float(identifiability[identifiability.probe ==
        "node_from_static_content"].test_accuracy.iloc[0])
    static_inferable = bool(center_acc >= .80 or node_acc >= .80)
    consistent = bool(audit.features_consistent.all())
    baseline_follow = float(moved.correct_network_following_direction.mean())
    identity_sticking = float(moved.identity_sticking_direction.mean())
    residual_follow = float(residual.correct_residual_following_direction.mean())
    baseline_movement = float(moved.probability_movement.abs().mean())
    residual_movement = float(residual.probability_movement.abs().mean())
    residual_used = bool(residual_follow > .60)
    baseline_dominates = bool(baseline_movement > 1.5 * residual_movement)
    following_flags = replica_summary.network_following.tolist()
    sticking_flags = replica_summary.identity_sticking.tolist()
    multiple = bool(any(following_flags) and any(sticking_flags))
    # Shortcut confirmation uses direct frozen-policy behavior. Static non-network
    # identifiability is supporting evidence but not mandatory because the fixed
    # network baseline itself can serve as the Center proxy under test.
    shortcut_confirmed = bool(identity_sticking > .60 and residual_follow < .50
                              and (multiple or sum(sticking_flags) >= 2))
    confidence = "HIGH" if shortcut_confirmed and consistent else (
        "MEDIUM" if identity_sticking > .50 else "LOW")
    next_direction = ("TRAIN_WITH_NETWORK_IDENTITY_DECORRELATION"
        if shortcut_confirmed or multiple else "ISOLATE_ACTOR_CRITIC_GRADIENT_CLIPPING")
    flags = {
        "CENTER_IDENTITY_INFERABLE_FROM_STATIC_FEATURES": static_inferable,
        "COUNTERFACTUAL_NETWORK_FEATURES_CONSISTENT": consistent,
        "CENTER_SHORTCUT_CONFIRMED": shortcut_confirmed,
        "DYNAMIC_NETWORK_RESIDUAL_USED": residual_used,
        "CENTER_BASELINE_DOMINATES_DYNAMIC_NETWORK": baseline_dominates,
        "MULTIPLE_POLICY_SOLUTIONS_FOUND": multiple,
        "REPLICA1_NETWORK_FOLLOWING": following_flags[0],
        "REPLICA2_NETWORK_FOLLOWING": following_flags[1],
        "REPLICA3_NETWORK_FOLLOWING": following_flags[2],
        "ROOT_CAUSE_CONFIDENCE": confidence,
        "NEXT_RECOMMENDED_DIRECTION": next_direction,
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    equal_summary = equalized.groupby(["replica", "center_id"], as_index=False).agg(
        mean_probability_movement=("probability_movement", "mean"),
        mean_absolute_probability_movement=("probability_movement", lambda x: x.abs().mean()),
        rank_preserved_fraction=("rank_preserved", "mean"))
    rollout_summary = rollouts[rollouts.row_type == "aggregate_delta_vs_normal"]
    verdict = "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    text = f"""# Center Identity / Randomized Network Baseline Diagnosis

## Final verdict

{verdict}

## 1. Actual Network decomposition

The simulator consumes an absolute step trace. Configured baselines are C1=5 ms, C2=15 ms,
C3=30 ms; the affected Center is overwritten by `baseline + 20 ms` during disturbance and returns
to baseline afterward. The exact diagnostic decomposition is therefore
`dynamic_residual = current_delay - configured_baseline`. No additive model beyond the actual trace
semantics was assumed.

## 2. Can Center/Node be identified without current Network?

{identifiability.to_string(index=False)}

The shared Actor receives stable content `{ '|'.join(STATIC_FEATURES) }`, but not the external row
slot as a feature. Center test accuracy={center_acc:.2%}; Node test accuracy={node_acc:.2%}.
Therefore `CENTER_IDENTITY_INFERABLE_FROM_STATIC_FEATURES={static_inferable}`. The external row slot
would identify Node perfectly, but the shared node scorer is permutation-equivariant and cannot
read that slot; it is reported only as an upper bound.

## 3. Are counterfactual observations internally consistent?

Consistency audit rows={len(audit)}; all four Network-dependent channels were recomputed:
`network_delay`, `estimated_network_time`, `estimated_fifo_completion_slack`, and
`estimated_batch_completion_slack`. All reconstruction errors are below 1e-6, so
`COUNTERFACTUAL_NETWORK_FEATURES_CONSISTENT={consistent}`.

## 4. Does preference follow reassigned baseline?

{replica_summary.to_string(index=False)}

Across complete 3! baseline permutations, Network-following fraction={baseline_follow:.2%} and
identity-sticking fraction={identity_sticking:.2%}. Mean absolute Center probability movement is
{baseline_movement:.6f}. `center_baseline_permutation.csv` retains state-level movements by replica,
Center, task type, and permutation.

## 5. Equalized baseline

{equal_summary.to_string(index=False)}

Equalizing all baselines to the median removes the fixed low/medium/high network cue while preserving
the original residual. Rank-preservation and probability movements show whether the original Center
preference weakens; this is frozen inference, not benchmark performance.

## 6. Dynamic residual utilization

Residual-swap direction fraction={residual_follow:.2%}; mean absolute Center probability movement
is {residual_movement:.6f}. Thus `DYNAMIC_NETWORK_RESIDUAL_USED={residual_used}` and
`CENTER_BASELINE_DOMINATES_DYNAMIC_NETWORK={baseline_dominates}`.

## 7. Replica consistency

Replica classifications above directly test the earlier hypothesis that Replica 1 is Network-aware
while Replicas 2/3 use a shortcut. `MULTIPLE_POLICY_SOLUTIONS_FOUND={multiple}`. The classification
requires >60% correct movement for Network-following and <40% for identity-sticking; intermediate
replicas are left mixed rather than forced into a class.

## 8. Actor scores and paired frozen rollouts

`actor_score_rank_response.csv` contains original, all non-identity baseline permutations,
equalization and residual swaps for representative real states, including raw logits,
probabilities and ranks. Paired frozen rollout deltas are diagnostic only:

{rollout_summary.to_string(index=False)}

These counterfactual observations are not formal environments and no performance superiority claim
is made.

## 9. Does this directly support the prior shortcut hypothesis?

`CENTER_SHORTCUT_CONFIRMED={shortcut_confirmed}` with confidence `{confidence}`. Static non-Network
content inferability, baseline permutations, equalization, residual swaps and replica separation are
reported independently. Failure to follow a counterfactual Network value is diagnostic evidence of
reliance on the unchanged state/identity proxy; it is not formal causal proof of training dynamics.

## 10. Next direction and stop

`NEXT_RECOMMENDED_DIRECTION={next_direction}`.

No PPO was retrained. No topology, observation, Reward, optimizer, clipping, LR, entropy, simulator,
Batch profile, workload or Local Controller was modified. No 280/300, formal evaluation, MSL,
attention/GNN, Network bonus or counterfactual-credit mechanism was run.
"""
    (output / "diagnosis.md").write_text(text, encoding="utf-8")
    return flags


def run(config_path, output_dir):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config, _ = _config(load_config(config_path), REFERENCE_CHECKPOINT); config = _cfg(config)
    models, _ = load_models(config, SOURCE_OUTPUT)
    states = torch.load(STATE_CACHE, map_location="cpu", weights_only=False)
    decomp = decomposition(config, states, output)
    identifiability, confusion = identifiability_probe(states, output)
    permutations, equalized, residual, audit, score = counterfactual_analysis(
        config, states, models, output)
    if not audit.features_consistent.all():
        flags = {"CENTER_IDENTITY_INFERABLE_FROM_STATIC_FEATURES": False,
            "COUNTERFACTUAL_NETWORK_FEATURES_CONSISTENT": False,
            "CENTER_SHORTCUT_CONFIRMED": False, "DYNAMIC_NETWORK_RESIDUAL_USED": False,
            "CENTER_BASELINE_DOMINATES_DYNAMIC_NETWORK": False,
            "MULTIPLE_POLICY_SOLUTIONS_FOUND": False,
            "REPLICA1_NETWORK_FOLLOWING": False, "REPLICA2_NETWORK_FOLLOWING": False,
            "REPLICA3_NETWORK_FOLLOWING": False, "ROOT_CAUSE_CONFIDENCE": "LOW",
            "NEXT_RECOMMENDED_DIRECTION": "ISOLATE_ACTOR_CRITIC_GRADIENT_CLIPPING"}
        pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
        (output / "diagnosis.md").write_text(
            "# Diagnosis stopped\n\nCounterfactual feature consistency failed; no shortcut verdict.",
            encoding="utf-8")
        return flags
    rollouts = counterfactual_rollout(config, models, output)
    return summarize_and_report(identifiability, permutations, equalized, residual,
                                audit, score, rollouts, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(OUTPUT))
    args = parser.parse_args(); print(run(args.config, args.output_dir))


if __name__ == "__main__":
    main()
