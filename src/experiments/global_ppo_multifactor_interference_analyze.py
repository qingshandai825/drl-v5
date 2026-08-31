from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    RecordingRoutingPolicy, TrackedBatchAwareGreedy,
)
from src.experiments.global_ppo_dynamic_network_analyze import (
    DEVELOPMENT_SEEDS, DURATION, HORIZONS, RATE, REPLICAS, WINDOWS,
    _cfg, _mean_ci, paired_sensitivity,
)
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.experiments.global_ppo_multifactor_interference_train import SCENARIOS
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/global_ppo_multifactor_interference_diagnosis")
NETWORK_SCENARIOS = ("network", "combined")
COMPUTE_SCENARIOS = ("compute", "combined")
METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
           "mean_e2e", "mean_queue_wait", "mean_queue_depth", "max_queue_depth",
           "throughput", "mean_utilization")


def load_models(config, output):
    encoder = GlobalBatchAwareEncoder(config)
    models = {}
    for scenario in SCENARIOS:
        for replica in REPLICAS:
            for horizon in HORIZONS:
                path = output / f"{scenario}_replica_{replica}_horizon_{horizon}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=True)
                model = GlobalBatchAwareActorCritic(
                    encoder.node_feature_size, encoder.critic_feature_size,
                    list(config["ppo"]["hidden_sizes"]))
                model.load_state_dict(payload["model"]); model.eval()
                models[(scenario, replica, horizon)] = model
    return models


def _sample(records, limit=300):
    if len(records) <= limit:
        return records
    return [records[index] for index in np.linspace(0, len(records) - 1, limit).astype(int)]


def collect_common_states(config, scenario, limit=300):
    cfg = _cfg(config); encoder = GlobalBatchAwareEncoder(cfg); states = []
    for seed in DEVELOPMENT_SEEDS:
        workload = generate_workload_trace(
            RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, scenario, seed + 200000, WINDOWS)
        simulator = SafeReorderGlobalSimulator(cfg, workload, None, network, compute)
        greedy = TrackedBatchAwareGreedy(); simulator.start(); local = []
        for ordinal in range(len(workload)):
            task = simulator.env.run(until=simulator.arrival_store.get())
            encoded = encoder.encode(simulator, task, DURATION)
            action = greedy.select_node(task, simulator)
            if task.measurement_eligible:
                local.append({"seed": seed, "ordinal": ordinal,
                    "task_type": task.task_type,
                    "features": encoded.node_features.copy(),
                    "mask": encoded.action_mask.copy(),
                    "raw_nodes": encoded.raw_nodes, "greedy_action": action})
            simulator.dispatch(task, action)
        states.extend(_sample(local, limit))
        print(f"{scenario} common states seed={seed}: {min(limit, len(local))}", flush=True)
    return states


def sensitivity_analysis(config, models, output):
    center_base = {str(center["center_id"]): float(center["base_network_delay_s"])
                   for center in config["topology"]["centers"]}
    parts = []
    for scenario in SCENARIOS:
        states = collect_common_states(config, scenario)
        supported = []
        for state in states:
            copied = dict(state); copied["raw_nodes"] = []
            for raw in state["raw_nodes"]:
                node = dict(raw)
                node["network_delay"] = center_base[str(node["center_id"])]
                copied["raw_nodes"].append(node)
            supported.append(copied)
        local_models = {(replica, horizon): models[(scenario, replica, horizon)]
                        for replica in REPLICAS for horizon in HORIZONS}
        _, _, aggregate = paired_sensitivity(config, local_models, supported)
        aggregate.insert(0, "training_scenario", scenario); parts.append(aggregate)
    frame = pd.concat(parts, ignore_index=True)
    frame[(frame.test == "network") & frame.training_scenario.isin(NETWORK_SCENARIOS)].to_csv(
        output / "network_sensitivity_by_scenario.csv", index=False)
    frame[(frame.test == "compute") & frame.training_scenario.isin(COMPUTE_SCENARIOS)].to_csv(
        output / "compute_sensitivity_by_scenario.csv", index=False)
    frame.to_csv(output / "multifeature_sensitivity_by_scenario.csv", index=False)
    return frame


def evaluate(config, models, output):
    cfg = _cfg(config)
    run_rows, task_rows, natural_rows = [], [], []
    for scenario in SCENARIOS:
        for seed in DEVELOPMENT_SEEDS:
            workload = generate_workload_trace(
                RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
            network, compute, _ = build_scenario(cfg, scenario, seed + 200000, WINDOWS)
            policies = [("batch_aware_greedy", None, None, TrackedBatchAwareGreedy())]
            for replica in REPLICAS:
                for horizon in HORIZONS:
                    policies.append(("ppo", replica, horizon, GlobalBatchAwarePPOPolicy(
                        cfg, model=models[(scenario, replica, horizon)], deterministic=False,
                        sampling_seed=seed + 300000, horizon_s=DURATION)))
            for policy_name, replica, horizon, inner in policies:
                label = policy_name if replica is None else f"{scenario}_r{replica}_h{horizon}"
                recorder = RecordingRoutingPolicy(cfg, label, inner, DURATION)
                result = SafeReorderGlobalSimulator(
                    cfg, workload, recorder, network, compute).run(
                        RATE, None, 180.0, scenario)
                records = [r for r in recorder.records if r["measurement_eligible"]]
                probabilities = np.asarray([r["probabilities"] for r in records], float)
                actions = np.asarray([r["chosen_node_index"] for r in records], int)
                counts = np.bincount(actions, minlength=9)
                metadata = {"scenario": scenario, "policy": policy_name,
                    "replica": replica, "horizon": horizon, "environment_seed": seed}
                run_rows.append({**result.summary, **metadata,
                    "policy_entropy": float(np.mean(-np.sum(
                        probabilities * np.log(probabilities + 1e-12), axis=1))),
                    "mean_max_action_probability": float(probabilities.max(axis=1).mean()),
                    "maximum_node_assignment_fraction": float(counts.max() / counts.sum())})
                for task_type, group in result.tasks.groupby("task_type"):
                    task_rows.append({**metadata, "task_type": task_type,
                        "slo_goodput": float(group.slo_met.sum() /
                                             cfg["experiment"]["measurement_s"]),
                        "violation_rate": float(1.0 - group.slo_met.mean()),
                        "p99_e2e": float(group.e2e_latency.quantile(.99)),
                        "mean_queue_wait": float(group.queue_wait.mean())})
                if policy_name == "ppo" and scenario in NETWORK_SCENARIOS:
                    for ordinal, record in enumerate(_sample(records, 200)):
                        for node_index, raw in enumerate(record["raw_nodes"]):
                            natural_rows.append({**metadata, "decision_ordinal": ordinal,
                                "task_type": record["task_type"], "node_id": raw["node_id"],
                                "center_id": raw["center_id"],
                                "network_delay": raw["network_delay"],
                                "committed_backlog": raw["committed_backlog"],
                                "slowdown": raw["slowdown_factor"],
                                "batch_opportunity": raw["batch_completion_fraction"],
                                "action_probability": float(record["probabilities"][node_index]),
                                "selected": int(record["chosen_node_index"] == node_index)})
            print(f"development {scenario} seed={seed} complete", flush=True)
    runs, tasks, natural = pd.DataFrame(run_rows), pd.DataFrame(task_rows), pd.DataFrame(natural_rows)
    runs.to_csv(output / "development_runs.csv", index=False)
    tasks.to_csv(output / "development_task_type_runs.csv", index=False)
    return runs, tasks, natural


def performance_summary(runs, tasks, output):
    rows = []
    for keys, group in runs.groupby(["scenario", "policy", "replica", "horizon"],
                                    dropna=False, sort=False):
        row = dict(zip(("scenario", "policy", "replica", "horizon"), keys)); row["runs"] = len(group)
        for metric in METRICS + ("policy_entropy", "mean_max_action_probability",
                                  "maximum_node_assignment_fraction"):
            mean, ci = _mean_ci(group[metric]); row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    performance = pd.DataFrame(rows)
    performance.to_csv(output / "development_performance.csv", index=False)
    task_out = []
    for keys, group in tasks.groupby(
            ["scenario", "policy", "replica", "horizon", "task_type"],
            dropna=False, sort=False):
        row = dict(zip(("scenario", "policy", "replica", "horizon", "task_type"), keys))
        row["runs"] = len(group)
        for metric in ("slo_goodput", "violation_rate", "p99_e2e", "mean_queue_wait"):
            mean, ci = _mean_ci(group[metric]); row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        task_out.append(row)
    pd.DataFrame(task_out).to_csv(output / "task_type_summary.csv", index=False)
    return performance


def natural_response(natural, output):
    frame = natural.copy()
    frame["network_bin"] = frame.groupby(["scenario", "node_id"]).network_delay.transform(
        lambda x: np.where(x > x.min() + 1e-9, "high", "low"))
    frame["queue_bin"] = frame.groupby(
        ["scenario", "replica", "horizon", "node_id"]).committed_backlog.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "medium", "high"]))
    frame["compute_state"] = np.where(frame.slowdown > 1.0, "slow", "normal")
    frame["batch_state"] = np.where(frame.batch_opportunity >= 1.0, "available", "none")
    grouped = frame.groupby(["scenario", "replica", "horizon", "node_id", "center_id",
        "task_type", "queue_bin", "compute_state", "batch_state", "network_bin"],
        observed=True, as_index=False).agg(samples=("action_probability", "size"),
                                           mean_probability=("action_probability", "mean"))
    pivot = grouped.pivot_table(index=["scenario", "replica", "horizon", "node_id",
        "center_id", "task_type", "queue_bin", "compute_state", "batch_state"],
        columns="network_bin", values=["mean_probability", "samples"],
        observed=True).reset_index()
    required = [("mean_probability", "low"), ("mean_probability", "high")]
    response = pivot.dropna(subset=required).copy()
    response[("delta_probability_high_minus_low", "")] = (
        response[("mean_probability", "high")] - response[("mean_probability", "low")])
    response.columns = ["_".join(str(v) for v in column if v != "")
                        if isinstance(column, tuple) else column for column in response.columns]
    response.to_csv(output / "natural_network_response_by_scenario.csv", index=False)
    return response


def replica_awareness(sensitivity, natural, output):
    h72 = sensitivity[sensitivity.horizon.eq(72)]
    paired = h72.groupby(["training_scenario", "replica", "test"], as_index=False).agg(
        mean_delta=("mean_delta_probability", "mean"),
        correct_fraction=("correct_direction", "mean"))
    natural72 = natural[natural.horizon.eq(72)].groupby(
        ["scenario", "replica"], as_index=False).agg(
            natural_network_delta=("delta_probability_high_minus_low", "mean"),
            natural_network_correct_fraction=("delta_probability_high_minus_low",
                                               lambda x: float((x < 0).mean())))
    rows = []
    for scenario in SCENARIOS:
        for replica in REPLICAS:
            row = {"scenario": scenario, "replica": replica}
            for test in ("network", "compute", "queue", "batch"):
                value = paired[(paired.training_scenario == scenario) &
                               (paired.replica == replica) & (paired.test == test)].iloc[0]
                row[f"{test}_mean_delta"] = float(value.mean_delta)
                row[f"{test}_correct_fraction"] = float(value.correct_fraction)
                expected = value.mean_delta > 0 if test == "batch" else value.mean_delta < 0
                row[f"{test}_paired_following"] = bool(expected and value.correct_fraction > .5)
            match = natural72[(natural72.scenario == scenario) &
                              (natural72.replica == replica)]
            row["natural_network_delta"] = (float(match.iloc[0].natural_network_delta)
                if len(match) else np.nan)
            row["natural_network_correct_fraction"] = (
                float(match.iloc[0].natural_network_correct_fraction) if len(match) else np.nan)
            row["NETWORK_FOLLOWING"] = (bool(row["network_paired_following"] and
                row["natural_network_delta"] < 0) if scenario in NETWORK_SCENARIOS else np.nan)
            row["COMPUTE_FOLLOWING"] = (bool(row["compute_paired_following"])
                if scenario in COMPUTE_SCENARIOS else np.nan)
            row["QUEUE_FOLLOWING"] = bool(row["queue_paired_following"])
            row["BATCH_FOLLOWING"] = bool(row["batch_paired_following"])
            rows.append(row)
    frame = pd.DataFrame(rows); frame.to_csv(output / "replica_feature_awareness.csv", index=False)
    return frame


def _correlation_with_permutation_p(x, y, rank=False, permutations=20000):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if rank:
        x = pd.Series(x).rank(method="average").to_numpy()
        y = pd.Series(y).rank(method="average").to_numpy()
    observed = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(20260831 + int(rank))
    extreme = 0
    for _ in range(permutations):
        candidate = float(np.corrcoef(x, rng.permutation(y))[0, 1])
        extreme += abs(candidate) >= abs(observed)
    return observed, (extreme + 1.0) / (permutations + 1.0)

def association(sensitivity, runs, output):
    network = sensitivity[(sensitivity.test == "network") &
        sensitivity.training_scenario.isin(NETWORK_SCENARIOS)]
    awareness = network.groupby(
        ["training_scenario", "replica", "horizon"], as_index=False).agg(
            network_awareness_score=("mean_delta_probability", lambda x: -float(x.mean())),
            network_correct_fraction=("correct_direction", "mean"))
    ppo = runs[(runs.policy == "ppo") & runs.scenario.isin(NETWORK_SCENARIOS)]
    performance = ppo.groupby(["scenario", "replica", "horizon"], as_index=False)[
        list(METRICS)].mean()
    observations = awareness.merge(performance, left_on=["training_scenario", "replica", "horizon"],
        right_on=["scenario", "replica", "horizon"]).drop(columns="scenario")
    observations.insert(0, "row_type", "replica_checkpoint")
    rows = [observations]
    correlation_rows = []
    for metric in ("p99_e2e", "mean_queue_wait", "mean_queue_depth",
                   "violation_rate", "slo_goodput"):
        x = observations.network_awareness_score.to_numpy(float)
        y = observations[metric].to_numpy(float)
        pearson_r, pearson_p = _correlation_with_permutation_p(x, y)
        spearman_r, spearman_p = _correlation_with_permutation_p(x, y, rank=True)
        correlation_rows.append({"row_type": "correlation", "metric": metric,
            "samples": len(observations), "pearson_r": pearson_r,
            "pearson_p": pearson_p, "spearman_r": spearman_r,
            "spearman_p": spearman_p})
    correlations = pd.DataFrame(correlation_rows)
    result = pd.concat([observations, correlations], ignore_index=True, sort=False)
    result.to_csv(output / "network_awareness_performance_association.csv", index=False)
    return observations, correlations


def _markdown(frame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in row) + " |")
    return "\n".join(lines)


def report(output, awareness, sensitivity, performance, correlations):
    semantics = bool(pd.read_csv(output / "scenario_semantics_audit.csv")[
        "SCENARIO_SEMANTICS_CORRECT"].all())
    count = lambda scenario, feature: int(awareness[awareness.scenario.eq(scenario)][feature]
                                           .fillna(False).astype(bool).sum())
    network_only_count = count("network", "NETWORK_FOLLOWING")
    combined_network_count = count("combined", "NETWORK_FOLLOWING")
    compute_only_count = count("compute", "COMPUTE_FOLLOWING")
    combined_compute_count = count("combined", "COMPUTE_FOLLOWING")
    network_only = network_only_count >= 2
    combined_network = combined_network_count >= 2
    compute_only = compute_only_count >= 2
    combined_compute = combined_compute_count >= 2
    queue_retained = all(count(scenario, "QUEUE_FOLLOWING") >= 2 for scenario in SCENARIOS)
    batch_retained = all(count(scenario, "BATCH_FOLLOWING") >= 2 for scenario in SCENARIOS)
    multifactor = bool(network_only and not combined_network and combined_compute
                       and queue_retained and batch_retained)
    general = bool(network_only and compute_only and not combined_network and not combined_compute)
    intrinsic = not network_only
    historical_mixed = False
    historical_path = Path("outputs/global_ppo_dynamic_network_diagnosis/verdict_summary.csv")
    if historical_path.exists():
        historical = pd.read_csv(historical_path).iloc[0]
        historical_value = historical.get("DYNAMIC_NETWORK_AWARENESS_LEARNED", False)
        historical_mixed = (historical_value if isinstance(historical_value, (bool, np.bool_))
                            else str(historical_value).strip().lower() == "true")
    mixed_interference = bool(combined_network and not historical_mixed)
    tail_metrics = correlations.set_index("metric")
    tail_support = sum(float(tail_metrics.loc[metric, "pearson_r"]) < -.5 and
                       float(tail_metrics.loc[metric, "pearson_p"]) < .05
                       for metric in ("p99_e2e", "mean_queue_wait", "mean_queue_depth"))
    tail_opposite = sum(float(tail_metrics.loc[metric, "pearson_r"]) > .2 and
                        float(tail_metrics.loc[metric, "pearson_p"]) < .05
                        for metric in ("p99_e2e", "mean_queue_wait", "mean_queue_depth"))
    association_flag = "True" if tail_support >= 2 else "False" if tail_opposite >= 2 else "INCONCLUSIVE"
    if multifactor:
        next_direction = "ISOLATE_MULTIFACTOR_POLICY_OPTIMIZATION"
    elif intrinsic:
        next_direction = "DIAGNOSE_NETWORK_DELAYED_CREDIT"
    elif mixed_interference:
        next_direction = "REDESIGN_GLOBAL_PPO_TRAINING_CURRICULUM"
    else:
        next_direction = "DIAGNOSE_GLOBAL_PPO_TAIL_SACRIFICE"
    decisive_count = (3 - network_only_count if intrinsic
                      else min(network_only_count, 3 - combined_network_count))
    confidence = "HIGH" if decisive_count == 3 else "MEDIUM" if decisive_count >= 2 else "LOW"
    flags = {
        "SCENARIO_SEMANTICS_CORRECT": semantics,
        "NETWORK_ONLY_AWARENESS_REPRODUCIBLE": network_only,
        "COMPUTE_ONLY_AWARENESS_REPRODUCIBLE": compute_only,
        "COMBINED_NETWORK_AWARENESS_REPRODUCIBLE": combined_network,
        "COMBINED_COMPUTE_AWARENESS_REPRODUCIBLE": combined_compute,
        "QUEUE_AWARENESS_RETAINED": queue_retained,
        "BATCH_AWARENESS_RETAINED": batch_retained,
        "MULTIFACTOR_INTERFERENCE_SUPPORTED": multifactor,
        "GENERAL_DYNAMIC_FEATURE_INTERFERENCE": general,
        "NETWORK_INTRINSIC_LEARNING_DIFFICULTY": intrinsic,
        "MIXED_SCENARIO_TRAINING_INTERFERENCE": mixed_interference,
        "NETWORK_AWARENESS_ASSOCIATED_WITH_TAIL_FAILURE": association_flag,
        "ROOT_CAUSE_CONFIDENCE": confidence,
        "NEXT_RECOMMENDED_DIRECTION": next_direction,
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    trend = sensitivity.groupby(["training_scenario", "horizon", "test"], as_index=False).agg(
        mean_delta=("mean_delta_probability", "mean"),
        correct_fraction=("correct_direction", "mean"))
    perf = performance[(performance.policy == "ppo") & performance.horizon.eq(72)].groupby(
        ["scenario", "policy", "horizon"], as_index=False).agg(
            slo_goodput_mean=("slo_goodput_mean", "mean"),
            violation_rate_mean=("violation_rate_mean", "mean"),
            p99_e2e_mean=("p99_e2e_mean", "mean"),
            mean_queue_wait_mean=("mean_queue_wait_mean", "mean"),
            mean_queue_depth_mean=("mean_queue_depth_mean", "mean"))
    baseline = performance[performance.policy == "batch_aware_greedy"][
        ["scenario", "policy", "slo_goodput_mean", "violation_rate_mean", "p99_e2e_mean",
         "mean_queue_wait_mean", "mean_queue_depth_mean"]]
    perf_view = pd.concat([baseline, perf], ignore_index=True, sort=False)
    text = "# Global PPO Multi-Factor Interference Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

## 1. Frozen design and scenario semantics

All three groups use the same topology, workload, SafeBatchReorderHeuristic, reward, CT-GAE,
observation, normalization, node-wise Actor, Critic, joint clipping, shared Adam, hyperparameters,
260 tasks/s rate, 72-rollout horizon, initialization seeds and paired workload/disturbance seeds.
Only the scenario passed to rollout collection differs. The semantic audit passed before training.

## 2. Replica-level feature classification

{_markdown(awareness[["scenario", "replica", "network_mean_delta", "natural_network_delta",
    "NETWORK_FOLLOWING", "compute_mean_delta", "COMPUTE_FOLLOWING",
    "QUEUE_FOLLOWING", "BATCH_FOLLOWING"]])}

Network-following replicas: NETWORK_ONLY={network_only_count}/3, COMBINED={combined_network_count}/3.
Compute-following replicas: COMPUTE_ONLY={compute_only_count}/3, COMBINED={combined_compute_count}/3.
Reproducibility requires a clear majority (at least 2/3) and Network additionally requires both the
paired in-distribution probe and stratified natural-trajectory response to agree.

## 3. Horizon and feature trend

{_markdown(trend)}

Queue and Batch are controls. Multi-factor interference is supported only if Network is reproducible
in NETWORK_ONLY, loses reproducibility in COMBINED, while Combined Compute/Queue/Batch remain
reproducible. If NETWORK_ONLY itself fails, the result is classified as intrinsic Network-learning
difficulty rather than feature competition.

## 4. Development performance (diagnostic, not success criterion)

{_markdown(perf_view)}

All PPO values use five matched development traces per replica; the baseline uses the same five
traces. Performance is not used alone to infer feature awareness or causality.

## 5. Network-awareness / tail association

{_markdown(correlations)}

The association uses 18 scenario×replica×checkpoint observations from NETWORK_ONLY and COMBINED,
after averaging each checkpoint over its five development seeds. It is diagnostic correlation, not
counterfactual evidence. The tri-state verdict requires at least two of P99, queue wait and queue
depth to show a strong statistically supported direction; otherwise it remains INCONCLUSIVE.

## 6. Curriculum question and conclusion

Historical mixed-scenario Dynamic Network awareness was {historical_mixed}. Scenario-isolated
Combined would support mixed-curriculum interference only if it now becomes reproducible. The
reported next direction follows the mutually exclusive decision rules above.

No reward, observation, normalization, architecture, optimizer, clipping, LR, entropy, simulator,
workload, topology, SLO, Batch profile or local-controller mechanism was changed. No 280/300/320,
formal frozen test, MSL, Network bonus, tail penalty, attention/GNN or counterfactual mechanism was
run. The experiment stops here.
"""
    (output / "diagnosis.md").write_text(text, encoding="utf-8")
    return flags


def run(config_path, output_dir):
    output = Path(output_dir); config, _ = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    models = load_models(config, output)
    sensitivity = sensitivity_analysis(config, models, output)
    runs, tasks, natural = evaluate(config, models, output)
    performance = performance_summary(runs, tasks, output)
    natural_frame = natural_response(natural, output)
    awareness = replica_awareness(sensitivity, natural_frame, output)
    _, correlations = association(sensitivity, runs, output)
    return report(output, awareness, sensitivity, performance, correlations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(OUTPUT))
    args = parser.parse_args(); print(run(args.config, args.output_dir))


if __name__ == "__main__":
    main()
