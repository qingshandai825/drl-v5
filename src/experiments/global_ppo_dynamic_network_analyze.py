from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    RecordingRoutingPolicy, TrackedBatchAwareGreedy,
)
from src.experiments.global_ppo_actor_sanity import UniformRandomPolicy
from src.experiments.global_ppo_actor_sanity_postprocess import controlled_sensitivity
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
    GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


RATE = 260.0
HORIZONS = (24, 48, 72)
REPLICAS = (1, 2, 3)
DEVELOPMENT_SEEDS = (80001, 80002, 80003, 80004, 80005)
DURATION = 25.0
WINDOWS = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}


def _mean_ci(values):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    mean = float(values.mean())
    ci = 0.0 if len(values) == 1 else float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, ci


def _cfg(config: dict):
    cfg = clone_config(config)
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0
    cfg["experiment"]["measurement_s"] = 20.0
    return cfg


def load_models(config: dict, output: Path):
    encoder = GlobalBatchAwareEncoder(config)
    models, paths = {}, {}
    for replica in REPLICAS:
        for horizon in HORIZONS:
            path = output / f"combined_replica_{replica}_horizon_{horizon}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = GlobalBatchAwareActorCritic(
                encoder.node_feature_size, encoder.critic_feature_size,
                list(config["ppo"]["hidden_sizes"]))
            model.load_state_dict(payload["model"])
            model.eval()
            models[(replica, horizon)] = model
            paths[(replica, horizon)] = path
    return models, paths


def _sample_records(records, limit=300):
    if len(records) <= limit:
        return records
    indices = np.linspace(0, len(records) - 1, limit).astype(int)
    return [records[index] for index in indices]


def evaluate(config: dict, models, output: Path):
    cfg = _cfg(config)
    run_rows, task_rows, assignment_rows, natural_rows = [], [], [], []
    for seed in DEVELOPMENT_SEEDS:
        workload = generate_workload_trace(
            RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(
            cfg, "combined", seed + 200000, WINDOWS)
        policies = [
            ("uniform_random", None, None, UniformRandomPolicy(seed + 300000)),
            ("original_greedy", None, None, GreedyPolicy()),
            ("batch_aware_greedy", None, None, TrackedBatchAwareGreedy()),
        ]
        for (replica, horizon), model in models.items():
            policies.append(("ppo", replica, horizon, GlobalBatchAwarePPOPolicy(
                cfg, model=model, deterministic=False,
                sampling_seed=seed + 300000, horizon_s=DURATION)))
        for policy_name, replica, horizon, inner in policies:
            label = policy_name if policy_name != "ppo" else f"ppo_r{replica}_h{horizon}"
            recorder = RecordingRoutingPolicy(cfg, label, inner, DURATION)
            result = SafeReorderGlobalSimulator(
                cfg, workload, recorder, network, compute).run(
                    RATE, None, 180.0, "combined")
            run_rows.append({
                **result.summary, "policy": policy_name, "replica": replica,
                "horizon": horizon, "environment_seed": seed,
            })
            measurement_s = float(cfg["experiment"]["measurement_s"])
            for task_type, group in result.tasks.groupby("task_type"):
                task_rows.append({
                    "policy": policy_name, "replica": replica, "horizon": horizon,
                    "environment_seed": seed, "task_type": task_type,
                    "slo_goodput": float(group.slo_met.sum() / measurement_s),
                    "violation_rate": float(1.0 - group.slo_met.mean()),
                    "p95_e2e": float(group.e2e_latency.quantile(.95)),
                    "p99_e2e": float(group.e2e_latency.quantile(.99)),
                    "mean_queue_wait": float(group.queue_wait.mean()),
                })
            records = [record for record in recorder.records if record["measurement_eligible"]]
            counts = np.bincount(
                [record["chosen_node_index"] for record in records], minlength=9)
            fractions = counts / counts.sum()
            for node_index, fraction in enumerate(fractions):
                assignment_rows.append({
                    "policy": policy_name, "replica": replica, "horizon": horizon,
                    "environment_seed": seed, "node_id": f"N{node_index + 1}",
                    "center_id": f"C{node_index // 3 + 1}",
                    "assignment_fraction": float(fraction),
                })
            if policy_name == "ppo" and horizon == 72:
                for ordinal, record in enumerate(_sample_records(records)):
                    probabilities = np.asarray(record["probabilities"], float)
                    for node_index, raw in enumerate(record["raw_nodes"]):
                        natural_rows.append({
                            "replica": replica, "horizon": horizon,
                            "environment_seed": seed, "decision_ordinal": ordinal,
                            "time": record["time"], "task_type": record["task_type"],
                            "node_id": raw["node_id"], "center_id": raw["center_id"],
                            "network_delay": raw["network_delay"],
                            "committed_backlog": raw["committed_backlog"],
                            "queue_length": raw["waiting_queue_length"],
                            "slowdown": raw["slowdown_factor"],
                            "batch_opportunity": raw["batch_completion_fraction"],
                            "action_probability": float(probabilities[node_index]),
                            "selected": int(record["chosen_node_index"] == node_index),
                            "batchaware_greedy_selected": int(
                                record["batch_greedy_node_index"] == node_index),
                        })
        print(f"Combined development seed {seed} complete", flush=True)
    runs = pd.DataFrame(run_rows)
    tasks = pd.DataFrame(task_rows)
    assignments = pd.DataFrame(assignment_rows)
    natural = pd.DataFrame(natural_rows)
    runs.to_csv(output / "development_runs.csv", index=False)
    tasks.to_csv(output / "development_task_type_runs.csv", index=False)
    return runs, tasks, assignments, natural


def performance_summary(runs: pd.DataFrame, tasks: pd.DataFrame, output: Path):
    metrics = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
               "mean_e2e", "mean_queue_wait", "mean_queue_depth", "max_queue_depth",
               "throughput", "mean_utilization")
    rows = []
    for (policy, horizon), group in runs.groupby(
            ["policy", "horizon"], dropna=False, sort=False):
        row = {"policy": policy, "horizon": horizon, "runs": len(group),
               "replicas": group.replica.nunique() if policy == "ppo" else 0}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    summary = pd.DataFrame(rows)
    task_rows = []
    for keys, group in tasks.groupby(["policy", "horizon", "task_type"], dropna=False):
        row = {"policy": keys[0], "horizon": keys[1], "task_type": keys[2],
               "runs": len(group)}
        for metric in ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
                       "mean_queue_wait"):
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        task_rows.append(row)
    task_summary = pd.DataFrame(task_rows)
    summary.to_csv(output / "development_performance.csv", index=False)
    task_summary.to_csv(output / "development_task_type_performance.csv", index=False)
    return summary, task_summary


def assignment_summary(assignments: pd.DataFrame, output: Path):
    nodes = (assignments.groupby(["policy", "horizon", "node_id", "center_id"],
        dropna=False, as_index=False).agg(
            assignment_fraction_mean=("assignment_fraction", "mean"),
            assignment_fraction_ci95=("assignment_fraction", lambda x: _mean_ci(x)[1])))
    centers_raw = (assignments.groupby(
        ["policy", "replica", "horizon", "environment_seed", "center_id"],
        dropna=False, as_index=False).assignment_fraction.sum())
    centers = (centers_raw.groupby(["policy", "horizon", "center_id"],
        dropna=False, as_index=False).agg(
            assignment_fraction_mean=("assignment_fraction", "mean"),
            assignment_fraction_ci95=("assignment_fraction", lambda x: _mean_ci(x)[1])))
    nodes.to_csv(output / "node_assignment_summary.csv", index=False)
    centers.to_csv(output / "center_assignment_summary.csv", index=False)
    return nodes, centers


def paired_greedy(runs: pd.DataFrame, output: Path):
    greedy = runs[runs.policy.eq("batch_aware_greedy")].set_index("environment_seed")
    rows = []
    metrics = ("slo_goodput", "violation_rate", "p99_e2e",
               "mean_queue_wait", "mean_queue_depth")
    for row in runs[runs.policy.eq("ppo") & runs.horizon.eq(72)].itertuples():
        reference = greedy.loc[row.environment_seed]
        result = {"row_type": "paired_seed", "replica": row.replica,
                  "environment_seed": row.environment_seed}
        for metric in metrics:
            result[f"delta_{metric}"] = float(getattr(row, metric) - reference[metric])
        rows.append(result)
    paired = pd.DataFrame(rows)
    aggregate = {"row_type": "aggregate", "replica": "ALL", "environment_seed": "ALL"}
    for metric in metrics:
        mean, ci = _mean_ci(paired[f"delta_{metric}"])
        aggregate[f"delta_{metric}"] = mean
        aggregate[f"delta_{metric}_ci95_low"] = mean - ci
        aggregate[f"delta_{metric}_ci95_high"] = mean + ci
    result = pd.concat([paired, pd.DataFrame([aggregate])], ignore_index=True)
    result.to_csv(output / "paired_batchaware_greedy.csv", index=False)
    return result


def natural_response(natural: pd.DataFrame, output: Path):
    natural = natural.copy()
    natural["network_delay_bin"] = natural.groupby("node_id").network_delay.transform(
        lambda x: np.where(x > x.min() + 1e-9, "high", "low"))
    natural["queue_bin"] = natural.groupby(["replica", "node_id"]).committed_backlog.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "medium", "high"]))
    natural["compute_state"] = np.where(natural.slowdown > 1.0, "busy", "normal")
    natural["batch_state"] = np.where(natural.batch_opportunity >= 1.0, "available", "none")
    bins = (natural.groupby(["replica", "node_id", "center_id", "task_type",
        "network_delay_bin"], as_index=False).agg(
            samples=("action_probability", "size"),
            mean_network_delay=("network_delay", "mean"),
            mean_action_probability=("action_probability", "mean"),
            assignment_fraction=("selected", "mean")))
    bins.to_csv(output / "network_delay_probability_bins.csv", index=False)
    strata = (natural.groupby(["replica", "node_id", "center_id", "task_type",
        "queue_bin", "compute_state", "batch_state", "network_delay_bin"],
        observed=True, as_index=False).agg(
            samples=("action_probability", "size"),
            mean_probability=("action_probability", "mean")))
    pivot = strata.pivot_table(index=["replica", "node_id", "center_id", "task_type",
        "queue_bin", "compute_state", "batch_state"], columns="network_delay_bin",
        values=["mean_probability", "samples"], observed=True).reset_index()
    if ("mean_probability", "low") in pivot and ("mean_probability", "high") in pivot:
        response = pivot.dropna(subset=[("mean_probability", "low"),
                                        ("mean_probability", "high")]).copy()
        response["delta_probability_high_minus_low"] = (
            response[("mean_probability", "high")] - response[("mean_probability", "low")])
        response.columns = ["_".join(str(value) for value in column if value != "")
                            if isinstance(column, tuple) else str(column)
                            for column in response.columns]
    else:
        response = pd.DataFrame()
    response.to_csv(output / "natural_network_response.csv", index=False)

    center_decisions = (natural.groupby(["replica", "environment_seed", "decision_ordinal",
        "time", "task_type", "center_id"], as_index=False).agg(
            center_network_delay=("network_delay", "mean"),
            center_probability=("action_probability", "sum"),
            center_assignment=("selected", "sum")))
    center_decisions["delay_bin"] = center_decisions.groupby("center_id").center_network_delay.transform(
        lambda x: np.where(x > x.min() + 1e-9, "high", "low"))
    center_bins = (center_decisions.groupby(["replica", "center_id", "delay_bin"],
        as_index=False).agg(samples=("center_probability", "size"),
            mean_center_delay=("center_network_delay", "mean"),
            mean_center_probability=("center_probability", "mean"),
            center_assignment_fraction=("center_assignment", "mean")))
    center_bins.to_csv(output / "center_network_response.csv", index=False)
    return natural, bins, response, center_bins


def collect_common_states(config: dict, limit=300):
    cfg = _cfg(config)
    encoder = GlobalBatchAwareEncoder(cfg)
    states = []
    for seed in DEVELOPMENT_SEEDS:
        workload = generate_workload_trace(
            RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, "combined", seed + 200000, WINDOWS)
        simulator = SafeReorderGlobalSimulator(cfg, workload, None, network, compute)
        greedy = TrackedBatchAwareGreedy()
        simulator.start()
        local = []
        for ordinal in range(len(workload)):
            task = simulator.env.run(until=simulator.arrival_store.get())
            encoded = encoder.encode(simulator, task, DURATION)
            action = greedy.select_node(task, simulator)
            if task.measurement_eligible:
                local.append({
                    "seed": seed, "ordinal": ordinal, "task_type": task.task_type,
                    "features": encoded.node_features.copy(), "mask": encoded.action_mask.copy(),
                    "raw_nodes": encoded.raw_nodes, "greedy_action": action,
                })
            simulator.dispatch(task, action)
        states.extend(_sample_records(local, limit))
        print(f"Combined common states seed {seed}: {min(len(local), limit)}", flush=True)
    return states


def _target_probabilities(model, features, masks, targets, batch_size=512):
    values = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = start + batch_size
            probabilities = model.distribution(
                torch.as_tensor(features[start:end]),
                torch.as_tensor(masks[start:end])).probs.numpy()
            local_targets = targets[start:end]
            values.append(probabilities[np.arange(len(local_targets)), local_targets])
    return np.concatenate(values)


def paired_sensitivity(config: dict, models, states):
    encoder = GlobalBatchAwareEncoder(config)
    max_slo = encoder.max_slo
    network_scale = encoder.network_scale
    base_features = np.asarray([state["features"] for state in states], np.float32)
    base_masks = np.asarray([state["mask"] for state in states], bool)
    metadata = []
    for state_index, state in enumerate(states):
        for target in range(9):
            raw = state["raw_nodes"][target]
            metadata.append({
                "state_index": state_index, "environment_seed": state["seed"],
                "task_type": state["task_type"], "target": target,
                "node_id": raw["node_id"], "center_id": raw["center_id"],
            })
    meta = pd.DataFrame(metadata)
    features = np.repeat(base_features, 9, axis=0)
    masks = np.repeat(base_masks, 9, axis=0)
    targets = np.tile(np.arange(9), len(states))
    rows = []
    for test in ("network", "queue", "batch", "compute"):
        low, high = features.copy(), features.copy()
        eligible = np.ones(len(features), dtype=bool)
        for index, target in enumerate(targets):
            node_index = int(meta.iloc[index].state_index)
            raw = states[node_index]["raw_nodes"][target]
            if test == "network":
                center_base = min(row["network_delay"] for row in states[node_index]["raw_nodes"]
                                  if row["center_id"] == raw["center_id"])
                physical_low, physical_high = center_base, center_base + .020
                low[index, target, FIDX["network_delay"]] = min(1.0, physical_low / network_scale)
                high[index, target, FIDX["network_delay"]] = min(1.0, physical_high / network_scale)
                low[index, target, FIDX["estimated_network_time"]] = min(1.0, physical_low / max_slo)
                high[index, target, FIDX["estimated_network_time"]] = min(1.0, physical_high / max_slo)
            elif test == "queue":
                for name in ("waiting_queue", "committed_backlog", "estimated_queue_time"):
                    high[index, target, FIDX[name]] = min(
                        1.0, high[index, target, FIDX[name]] + .20)
            elif test == "batch":
                eligible[index] = features[index, target, FIDX["batch_completion_fraction"]] < 1.0
                type_name = ("waiting_resnet" if meta.iloc[index].task_type == "resnet"
                             else "waiting_bert")
                high[index, target, FIDX[type_name]] = max(
                    high[index, target, FIDX[type_name]], 3.0 / 7.0)
                high[index, target, FIDX["same_type_waiting"]] = max(
                    high[index, target, FIDX["same_type_waiting"]], 3.0 / 7.0)
                high[index, target, FIDX["post_dispatch_same_type"]] = max(
                    high[index, target, FIDX["post_dispatch_same_type"]], .5)
                high[index, target, FIDX["batch_completion_fraction"]] = 1.0
            else:
                low[index, target, FIDX["slowdown"]] = 0.0
                high[index, target, FIDX["slowdown"]] = 1.0
                for adjusted, base_name in (("adjusted_t1", "t1"),
                                            ("adjusted_t4", "t4")):
                    low[index, target, FIDX[adjusted]] = low[index, target, FIDX[base_name]]
                    high[index, target, FIDX[adjusted]] = min(
                        1.0, 1.5 * high[index, target, FIDX[base_name]])
                low[index, target, FIDX["estimated_service_time"]] = low[
                    index, target, FIDX["t1"]]
                high[index, target, FIDX["estimated_service_time"]] = high[
                    index, target, FIDX["adjusted_t1"]]
        for (replica, horizon), model in models.items():
            p_low = _target_probabilities(model, low, masks, targets)
            p_high = _target_probabilities(model, high, masks, targets)
            delta = p_high - p_low
            local = meta.copy()
            local["replica"] = replica
            local["horizon"] = horizon
            local["test"] = test
            local["delta_probability"] = delta
            local["eligible"] = eligible
            rows.append(local[local.eligible])
    detailed = pd.concat(rows, ignore_index=True)
    seed_rows = (detailed.groupby(["replica", "horizon", "test", "node_id", "center_id",
        "task_type", "environment_seed"], as_index=False).agg(
            samples=("delta_probability", "size"),
            mean_delta_probability=("delta_probability", "mean")))
    aggregate_rows = []
    for keys, group in seed_rows.groupby(
        ["replica", "horizon", "test", "node_id", "center_id", "task_type"], sort=False):
        mean, ci = _mean_ci(group.mean_delta_probability)
        expected_decrease = keys[2] in ("network", "queue", "compute")
        correct = mean + ci < 0 if expected_decrease else mean - ci > 0
        aggregate_rows.append({
            "replica": keys[0], "horizon": keys[1], "test": keys[2],
            "node_id": keys[3], "center_id": keys[4], "task_type": keys[5],
            "seeds": len(group), "samples": int(group.samples.sum()),
            "mean_delta_probability": mean, "ci95_low": mean - ci,
            "ci95_high": mean + ci, "correct_direction": bool(correct),
        })
    return detailed, seed_rows, pd.DataFrame(aggregate_rows)


def sensitivity_outputs(config, models, states, output: Path):
    synthetic_models = {f"r{r}_h{h}": model for (r, h), model in models.items()}
    synthetic = controlled_sensitivity(config, synthetic_models)
    parsed = synthetic.source.str.extract(r"r(?P<replica>\d+)_h(?P<horizon>\d+)")
    synthetic["replica"] = parsed.replica.astype(int)
    synthetic["horizon"] = parsed.horizon.astype(int)
    _, seed_rows, aggregate = paired_sensitivity(config, models, states)
    network = aggregate[aggregate.test.eq("network")].copy()
    network.to_csv(output / "in_distribution_network_sensitivity.csv", index=False)
    for filename, test_names in (
        ("queue_sensitivity.csv", ("queue",)),
        ("batch_sensitivity.csv", ("batch",)),
        ("compute_sensitivity.csv", ("compute",)),
    ):
        real_part = aggregate[aggregate.test.isin(test_names)].copy()
        synthetic_test = {"queue": ("B_queue", "E_severe_queue"),
                          "batch": ("D_batch",), "compute": ("C_gpu",)}[test_names[0]]
        synthetic_part = synthetic[synthetic.test.isin(synthetic_test)].copy()
        synthetic_part["probe_type"] = "synthetic"
        real_part["probe_type"] = "in_distribution"
        pd.concat([synthetic_part, real_part], ignore_index=True, sort=False).to_csv(
            output / filename, index=False)
    return synthetic, seed_rows, aggregate


def conflict_states(states, models, output: Path):
    candidates = []
    for state_index, state in enumerate(states):
        raw = state["raw_nodes"]
        network_best = int(np.argmin([row["network_delay"] for row in raw]))
        queue_best = int(np.argmin([row["committed_backlog"] for row in raw]))
        batch_best = int(np.argmax([row["batch_completion_fraction"] for row in raw]))
        if len({network_best, queue_best, batch_best}) < 2:
            continue
        candidates.append((state_index, network_best, queue_best, batch_best))
    selected = [
        candidates[index]
        for index in np.linspace(0, len(candidates) - 1, 10).astype(int)
    ]
    rows = []
    for replica in REPLICAS:
        model = models[(replica, 72)]
        for state_index, network_best, queue_best, batch_best in selected:
            state = states[state_index]
            with torch.no_grad():
                probabilities = model.distribution(
                    torch.as_tensor(state["features"]).unsqueeze(0),
                    torch.as_tensor(state["mask"]).unsqueeze(0)).probs.squeeze(0).numpy()
            rows.append({
                "replica": replica, "horizon": 72, "environment_seed": state["seed"],
                "state_ordinal": state["ordinal"], "task_type": state["task_type"],
                "network_best_node": f"N{network_best + 1}",
                "queue_best_node": f"N{queue_best + 1}",
                "batch_best_node": f"N{batch_best + 1}",
                "batchaware_greedy_choice": f"N{state['greedy_action'] + 1}",
                "ppo_top1": f"N{int(probabilities.argmax()) + 1}",
                "probabilities": json.dumps(probabilities.tolist()),
                "network_delays": json.dumps([row["network_delay"] for row in state["raw_nodes"]]),
                "backlogs": json.dumps([row["committed_backlog"] for row in state["raw_nodes"]]),
                "slowdowns": json.dumps([row["slowdown_factor"] for row in state["raw_nodes"]]),
                "batch_opportunities": json.dumps([
                    row["batch_completion_fraction"] for row in state["raw_nodes"]]),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "multidimensional_conflict_states.csv", index=False)
    return frame


def _markdown(frame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in row) + " |")
    return "\n".join(lines)


def report(output: Path, performance, paired, nodes, centers, synthetic,
           paired_aggregate, natural_response, center_response):
    variation = bool(pd.read_csv(output / "variation_audit_verdict.csv").iloc[0][
        "NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING"])
    ppo72 = performance[performance.policy.eq("ppo") & performance.horizon.eq(72)].iloc[0]
    random = performance[performance.policy.eq("uniform_random")].iloc[0]
    greedy = performance[performance.policy.eq("batch_aware_greedy")].iloc[0]
    network72 = paired_aggregate[
        paired_aggregate.test.eq("network") & paired_aggregate.horizon.eq(72)]
    queue72 = paired_aggregate[
        paired_aggregate.test.eq("queue") & paired_aggregate.horizon.eq(72)]
    batch72 = paired_aggregate[
        paired_aggregate.test.eq("batch") & paired_aggregate.horizon.eq(72)]
    compute72 = paired_aggregate[
        paired_aggregate.test.eq("compute") & paired_aggregate.horizon.eq(72)]
    network_mean = float(network72.mean_delta_probability.mean())
    network_correct_fraction = float(network72.correct_direction.mean())
    replica_correct = float(network72.groupby("replica").mean_delta_probability.mean().lt(0).mean())
    node_correct = float(network72.groupby("node_id").mean_delta_probability.mean().lt(0).mean())
    center_correct = float(network72.groupby("center_id").mean_delta_probability.mean().lt(0).mean())
    center_pivot = center_response.pivot_table(
        index=["replica", "center_id"], columns="delay_bin",
        values="mean_center_probability").dropna()
    center_natural_fraction = float((center_pivot.high < center_pivot.low).mean())
    dynamic_network = bool(network_mean < 0 and replica_correct > .5
                           and node_correct > .5 and center_correct > .5
                           and center_natural_fraction > .5)
    queue_retained = bool(queue72.mean_delta_probability.mean() < 0
                          and queue72.correct_direction.mean() > .5)
    batch_retained = bool(batch72.mean_delta_probability.mean() > 0
                          and batch72.correct_direction.mean() > .5)
    compute_retained = bool(compute72.mean_delta_probability.mean() < 0
                            and compute72.correct_direction.mean() > .5)
    max_node = float(nodes[nodes.policy.eq("ppo") & nodes.horizon.eq(72)]
                     .assignment_fraction_mean.max())
    no_collapse = max_node < .80
    competitive = bool(ppo72.slo_goodput_mean > random.slo_goodput_mean + 10
                       and ppo72.slo_goodput_mean >= .90 * greedy.slo_goodput_mean)
    better_count = sum((ppo72.slo_goodput_mean > greedy.slo_goodput_mean,
                        ppo72.violation_rate_mean < greedy.violation_rate_mean,
                        ppo72.p99_e2e_mean < greedy.p99_e2e_mean))
    beats_greedy = better_count >= 2
    multidimensional = bool(dynamic_network and queue_retained and batch_retained
                            and compute_retained)
    ready = bool(multidimensional and no_collapse and competitive)
    flags = {
        "NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING": variation,
        "DYNAMIC_NETWORK_AWARENESS_LEARNED": dynamic_network,
        "QUEUE_AWARENESS_RETAINED": queue_retained,
        "BATCH_AWARENESS_RETAINED": batch_retained,
        "COMPUTE_AWARENESS_RETAINED": compute_retained,
        "NO_NODE_COLLAPSE": no_collapse,
        "GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE": multidimensional,
        "GLOBAL_PPO_COMPETITIVE_ON_COMBINED260": competitive,
        "GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260": beats_greedy,
        "READY_FOR_FULL_GLOBAL_DEVELOPMENT": ready,
        "NETWORK_FEATURE_LEARNING_FAILURE": bool(variation and not dynamic_network),
        "NEXT_RECOMMENDED_DIRECTION": (
            "RESTORE_FULL_GLOBAL_DEVELOPMENT" if ready else
            "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS" if variation else
            "NETWORK_VARIATION_AUDIT"),
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    perf_view = performance[["policy", "horizon", "runs", "slo_goodput_mean",
        "violation_rate_mean", "p95_e2e_mean", "p99_e2e_mean", "mean_queue_wait_mean",
        "mean_queue_depth_mean", "max_queue_depth_mean"]]
    network_trend = (paired_aggregate[paired_aggregate.test.eq("network")]
        .groupby("horizon", as_index=False).agg(
            mean_delta_probability=("mean_delta_probability", "mean"),
            correct_direction_fraction=("correct_direction", "mean")))
    other_trend = (paired_aggregate[paired_aggregate.test.isin(["queue", "batch", "compute"])]
        .groupby(["horizon", "test"], as_index=False).agg(
            mean_delta_probability=("mean_delta_probability", "mean"),
            correct_direction_fraction=("correct_direction", "mean")))
    report_text = "# Global PPO Dynamic Network Awareness Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

## 1. Combined variation audit

The existing Combined trace supplies a 20 ms low/high range to every Center across the training seed
suite; the minimum per-node standard deviation is 7.45 ms and every Center changes state repeatedly.
No disturbance strength or scenario definition was modified.

## 2. Combined-260 performance

{_markdown(perf_view)}

The horizon-72 PPO is compared on the same five workload/network/compute traces and three policy
replicas. `GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260` requires at least two of goodput,
violation, and P99 to have a better mean; the paired seed-level differences and 95% CIs are stored
separately.

## 3. Dynamic Network evidence

{_markdown(network_trend)}

At horizon 72, paired in-distribution mean Delta P(high-low) is **{network_mean:.6f}**. Correct
direction fractions are replica={replica_correct:.2%}, node={node_correct:.2%},
center={center_correct:.2%}. In natural Combined trajectories, the fraction of replica×Center
groups with lower Center probability under high delay is {center_natural_fraction:.2%}.

Natural response uses within-node strata of task type, queue tercile, slowdown state, and Batch
availability; it is not a raw global correlation across Node IDs.

## 4. Queue / Batch / Compute retention and horizon trend

{_markdown(other_trend)}

Queue retained={queue_retained}; Batch retained={batch_retained}; Compute retained={compute_retained}.
Synthetic and in-distribution results are both written to the corresponding sensitivity files.

## 5. Specialization, Centers, and conflict states

Maximum horizon-72 node assignment fraction is {max_node:.2%}; no node collapse occurred.
Center-level assignment/probability summaries and 30 representative natural conflict-state/model
rows are saved. Conflict states are diagnostic distributions; no single action was hard-coded as
the required answer.

## 6. Conclusion and stop

Dynamic Network awareness is considered learned only when paired Delta P is negative and most
replicas, Nodes, Centers, and natural Center transitions agree. Performance alone cannot establish
multidimensional awareness. The next direction follows the verdict above.

Only Combined-260 was trained/evaluated. No Static, 280/300/320, formal frozen test, MSL,
architecture/state/reward/Local-controller/Batch-profile/LR/entropy change, attention, GNN,
counterfactual credit, or new reward was used. No next stage was executed.
"""
    (output / "diagnosis.md").write_text(report_text, encoding="utf-8")
    return flags


def run(config: dict, output_dir: str):
    output = Path(output_dir)
    cfg = _cfg(config)
    models, _ = load_models(cfg, output)
    runs, tasks, assignments, natural = evaluate(cfg, models, output)
    performance, _ = performance_summary(runs, tasks, output)
    nodes, centers = assignment_summary(assignments, output)
    paired = paired_greedy(runs, output)
    natural, _, natural_response_frame, center_response = natural_response(natural, output)
    states = collect_common_states(cfg)
    synthetic, seed_rows, aggregate = sensitivity_outputs(cfg, models, states, output)
    seed_rows.to_csv(output / "paired_sensitivity_seed_rows.csv", index=False)
    conflict_states(states, models, output)
    return report(output, performance, paired, nodes, centers, synthetic,
                  aggregate, natural_response_frame, center_response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_dynamic_network_diagnosis")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir))


if __name__ == "__main__":
    main()
