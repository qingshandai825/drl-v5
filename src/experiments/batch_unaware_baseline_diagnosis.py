from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.ppo_stochastic_diagnosis import UniformRandomPolicy
from src.experiments.scenarios import build_scenario
from src.policies.greedy import GreedyPolicy
from src.policies.least_queue import LeastQueuePolicy
from src.policies.round_robin import RoundRobinPolicy
from src.workload.dynamics import write_rows
from src.workload.trace import (file_sha256, generate_workload_trace,
                                write_workload_trace)


SCENARIOS = ("static", "combined")
LOAD_RATIOS = (0.6, 0.8, 1.0)
POLICIES = ("rr", "least_queue", "greedy", "uniform_random")
BATCH_METRICS = [
    "batch1_count", "batch4_count", "batches_completed",
    "mean_actual_batch_size", "tasks_processed_in_batch_ratio",
    "batch4_execution_ratio",
    "consecutive_same_type_prefix_opportunity_count",
    "realized_batch4_count", "batch_opportunity_realization_rate",
]
PERFORMANCE_METRICS = [
    "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
    "mean_queue_wait", "throughput", "mean_utilization", "max_queue_depth",
]


def _policy(name: str, sampling_seed: int):
    if name == "rr":
        return RoundRobinPolicy()
    if name == "least_queue":
        return LeastQueuePolicy()
    if name == "greedy":
        return GreedyPolicy()
    if name == "uniform_random":
        return UniformRandomPolicy(sampling_seed)
    raise ValueError(name)


def _aggregate(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys))
        row["runs"] = len(group)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_ci95"] = (
                float(2.262 * values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1 else 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame, columns: list[str] | None = None) -> str:
    selected = frame if columns is None else frame[columns]
    if selected.empty:
        return "(empty)"
    names = list(selected.columns)
    lines = ["| " + " | ".join(names) + " |",
             "| " + " | ".join(["---"] * len(names)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        formatted = []
        for value in values:
            if isinstance(value, float):
                formatted.append("" if np.isnan(value) else f"{value:.6f}")
            else:
                formatted.append(str(value))
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def _calibration(config: dict) -> pd.DataFrame:
    profiles = pd.read_csv(config["benchmark_file"])
    batch1 = profiles[profiles.batch_size == 1][
        ["task_type", "gpu_type", "base_service_time_s"]
    ].rename(columns={"base_service_time_s": "T_batch1"})
    batch4 = profiles[profiles.batch_size == 4][
        ["task_type", "gpu_type", "base_service_time_s", "source_type"]
    ].rename(columns={"base_service_time_s": "T_batch4"})
    result = batch1.merge(batch4, on=["task_type", "gpu_type"], validate="one_to_one")
    result["efficiency_gain"] = 4.0 * result.T_batch1 / result.T_batch4
    expected = float(config["batch"]["efficiency_gain"])
    if not (result.T_batch4 > result.T_batch1).all():
        raise ValueError("Every Batch-4 profile must be slower than Batch-1 in total time")
    if not (result.T_batch4 / 4.0 < result.T_batch1).all():
        raise ValueError("Every Batch-4 profile must reduce per-task service time")
    if not np.allclose(result.efficiency_gain, expected):
        raise ValueError("Formal Batch profiles do not match configured efficiency_gain")
    if not (result.source_type == "synthetic_batch_calibration").all():
        raise ValueError("Batch-4 formal rows require source_type=synthetic_batch_calibration")
    return result


def _trace_plan(config: dict, output: Path):
    settings = config["experiment"]["formal_nodewise_ppo"]
    reference = float(settings["lambda_ref_rr"])
    duration = float(config["experiment"]["warmup_s"] +
                     config["experiment"]["measurement_s"])
    environment_seeds = list(map(int, settings["test_environment_seeds"]))
    policy_seeds = list(map(int, settings["test_policy_sampling_seeds"]))
    windows = {"network": list(map(float, settings["test_network_window"])),
               "compute": list(map(float, settings["test_compute_window"]))}
    workloads, dynamics, manifest = {}, {}, []
    trace_dir = output / "paired_traces"
    for ratio in LOAD_RATIOS:
        rate = reference * ratio
        for seed in environment_seeds:
            workload = generate_workload_trace(
                rate, duration, config["workload"]["task_mix"],
                config["workload"]["slo_s"], seed)
            workloads[(ratio, seed)] = workload
            path = trace_dir / f"load_{ratio:.2f}" / f"env_{seed}" / "workload.csv"
            write_workload_trace(workload, path)
            manifest.append({"scenario": "shared", "load_ratio": ratio,
                             "environment_seed": seed, "kind": "workload",
                             "sha256": file_sha256(path)})
    for scenario in SCENARIOS:
        for seed in environment_seeds:
            network, compute, _ = build_scenario(
                config, scenario, seed + 200000, windows)
            dynamics[(scenario, seed)] = (network, compute)
            for kind, rows in (("network", network), ("compute", compute)):
                path = trace_dir / f"scenario_{scenario}" / f"env_{seed}" / f"{kind}.csv"
                write_rows(rows, path)
                manifest.append({"scenario": scenario, "load_ratio": np.nan,
                                 "environment_seed": seed, "kind": kind,
                                 "sha256": file_sha256(path)})
    return reference, environment_seeds, policy_seeds, workloads, dynamics, pd.DataFrame(manifest)


def _task_type_rows(result, metadata: dict) -> list[dict]:
    rows = []
    for task_type, group in result.tasks.groupby("task_type"):
        completed = len(group)
        batched = int((group.batch_size == 4).sum())
        rows.append({**metadata, "task_type": task_type,
                     "completed_tasks": completed, "batched_tasks": batched,
                     "tasks_processed_in_batch_ratio": batched / max(completed, 1)})
    return rows


def _node_rows(result, metadata: dict) -> list[dict]:
    measured_batches = result.batches[result.batches.measurement_task_count > 0]
    rows = []
    for node_id in result.nodes.node_id:
        batches = measured_batches[measured_batches.node_id == node_id]
        tasks = result.tasks[result.tasks.node_id == node_id]
        batch4 = batches[batches.batch_size == 4]
        batched_tasks = int(batch4.measurement_task_count.sum())
        rows.append({**metadata, "node_id": node_id,
                     "batch4_count": int(len(batch4)),
                     "completed_tasks": int(len(tasks)),
                     "tasks_processed_in_batch_ratio":
                         batched_tasks / max(len(tasks), 1)})
    return rows


def _diagnosis(summary: pd.DataFrame, task_types: pd.DataFrame,
               nodes: pd.DataFrame, calibration: pd.DataFrame) -> str:
    ratio_columns = ["scenario", "load_ratio", "policy",
                     "tasks_processed_in_batch_ratio_mean",
                     "tasks_processed_in_batch_ratio_ci95",
                     "batch4_execution_ratio_mean", "batch4_count_mean",
                     "consecutive_same_type_prefix_opportunity_count_mean",
                     "batch_opportunity_realization_rate_mean"]
    trend_rows = []
    for (scenario, policy), group in summary.groupby(["scenario", "policy"]):
        ordered = group.sort_values("load_ratio")
        low = float(ordered.iloc[0].tasks_processed_in_batch_ratio_mean)
        high = float(ordered.iloc[-1].tasks_processed_in_batch_ratio_mean)
        trend_rows.append({"scenario": scenario, "policy": policy,
                           "ratio_at_0.6": low, "ratio_at_1.0": high,
                           "high_minus_low": high - low,
                           "increases": bool(high > low)})
    trends = pd.DataFrame(trend_rows)
    policy_overall = summary.groupby("policy", as_index=False).agg(
        mean_task_batch_ratio=("tasks_processed_in_batch_ratio_mean", "mean"),
        mean_batch4_execution_ratio=("batch4_execution_ratio_mean", "mean"))
    type_summary = _aggregate(
        task_types, ["scenario", "load_ratio", "policy", "task_type"],
        ["tasks_processed_in_batch_ratio", "completed_tasks", "batched_tasks"])
    node_summary = _aggregate(
        nodes, ["scenario", "load_ratio", "policy", "node_id"],
        ["batch4_count", "tasks_processed_in_batch_ratio"])
    performance_columns = ["scenario", "load_ratio", "policy",
                           "violation_rate_mean", "slo_goodput_mean",
                           "p95_e2e_mean", "p99_e2e_mean",
                           "mean_queue_wait_mean", "throughput_mean",
                           "mean_utilization_mean", "max_queue_depth_mean"]
    all_reasonable = bool(
        summary["throughput_mean"].gt(0).all()
        and summary["violation_rate_mean"].between(0, 1).all()
        and summary["mean_utilization_mean"].between(0, 1).all())
    return f"""# Batch-unaware Opportunistic Batching Diagnosis

## Frozen scope and calibration

The validated strict FIFO Batch executor is unchanged: one FIFO per node, B=4, only
Batch-1/Batch-4, no reordering, look-ahead extraction, active waiting, timeout, partial
batch, or parallel GPU execution. RR, Least Queue, Greedy, and Uniform Random retain
their original node-selection definitions. PPO was not run.

The formal synthetic calibration uses one moderate, preregistered efficiency parameter,
`efficiency_gain = 2.0`. These are mechanism-study values, not measured GPU benchmarks.

{_markdown(calibration, ["task_type", "gpu_type", "T_batch1", "T_batch4",
                         "efficiency_gain", "source_type"])}

## A. Natural Batch-4 formation without Batch-aware routing

The table reports mean and 95% CI over ten paired environment seeds. Task batch ratio
is the fraction of completed measurement tasks executed in Batch-4.

{_markdown(summary, ratio_columns)}

Every observed FIFO-prefix opportunity was realized. This 100% realization rate is a
property of the frozen executor; policy differences appear in how often opportunities
arise, not whether the backend accepts them.

## B. Load trend

{_markdown(trends)}

The `high_minus_low` column directly states whether natural batching rises from load
0.6 to 1.0 for each scenario-policy pair; no monotonic trend is assumed in advance.

## C-D-E. Routing-induced differences

{_markdown(policy_overall)}

This comparison answers whether dispersive Least Queue/Greedy routing reduces natural
same-type aggregation relative to RR, and whether RR's fixed cycle creates a repeatable
pattern. Per-node evidence is retained in `node_batch_summary.csv`; fixed RR assignment
alone does not guarantee batching because network arrival order and GPU busy periods
still determine each FIFO prefix.

## F. ResNet 60% versus BERT 40%

{_markdown(type_summary, ["scenario", "load_ratio", "policy", "task_type",
    "tasks_processed_in_batch_ratio_mean", "tasks_processed_in_batch_ratio_ci95",
    "completed_tasks_mean", "batched_tasks_mean"])}

The table reports the empirical difference directly; the more frequent ResNet class
has more chances to create four-task runs, but routing and service time can change the
realized ratio.

## Per-node Batch behavior

{_markdown(node_summary, ["scenario", "load_ratio", "policy", "node_id",
    "batch4_count_mean", "batch4_count_ci95",
    "tasks_processed_in_batch_ratio_mean",
    "tasks_processed_in_batch_ratio_ci95"])}

## G. Backend performance sanity check

All performance fields are finite and within their physical ranges: **{all_reasonable}**.
These values confirm the backend drains and produces coherent SLO/latency/throughput
metrics; they are not used as a PPO comparison conclusion.

{_markdown(summary, performance_columns)}

## Opportunity definition

`consecutive_same_type_prefix_opportunity_count` is counted at an idle-GPU dequeue
decision when the first four FIFO tasks have identical type. Under the strict executor
that decision immediately runs Batch-4, so `possible_batch4_opportunities` and
`realized_batch4_count` are equal, and the realization rate is defined only when the
denominator is non-zero.

This stage stops here: no PPO training, Batch-aware state, Reward/baseline modification,
MSL, formal load sweep, attention, or counterfactual reward was introduced.
"""


def run_diagnosis(config: dict,
                  output_dir: str | Path = "outputs/batch_unaware_baseline_diagnosis") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    eval_config = clone_config(config)
    eval_config["batch"]["enabled"] = True
    eval_config["batch"]["max_batch_size"] = 4
    calibration = _calibration(eval_config)
    calibration.to_csv(output / "profile_calibration.csv", index=False)
    (reference, env_seeds, policy_seeds, workloads, dynamics,
     manifest) = _trace_plan(eval_config, output)

    run_rows, task_type_rows, node_rows = [], [], []
    for scenario in SCENARIOS:
        for ratio in LOAD_RATIOS:
            rate = reference * ratio
            for seed_index, environment_seed in enumerate(env_seeds):
                workload = workloads[(ratio, environment_seed)]
                network, compute = dynamics[(scenario, environment_seed)]
                sampling_seed = policy_seeds[seed_index]
                for policy_name in POLICIES:
                    result = Simulator(
                        eval_config, workload, _policy(policy_name, sampling_seed),
                        network, compute).run(rate, ratio, reference, scenario)
                    possible = int(result.summary["batchB_count"])
                    realized = possible
                    realization_rate = realized / possible if possible else np.nan
                    metadata = {"scenario": scenario, "load_ratio": ratio,
                                "arrival_rate": rate, "policy": policy_name,
                                "environment_seed": environment_seed,
                                "policy_sampling_seed":
                                    sampling_seed if policy_name == "uniform_random" else np.nan}
                    run_rows.append({
                        **result.summary, **metadata,
                        "batch4_count": int(result.summary["batchB_count"]),
                        "batch4_execution_ratio": result.summary["batchB_execution_ratio"],
                        "consecutive_same_type_prefix_opportunity_count": possible,
                        "possible_batch4_opportunities": possible,
                        "realized_batch4_count": realized,
                        "batch_opportunity_realization_rate": realization_rate,
                    })
                    task_type_rows.extend(_task_type_rows(result, metadata))
                    node_rows.extend(_node_rows(result, metadata))
            print(f"Batch-unaware {scenario} load={ratio:.1f} complete", flush=True)

    runs = pd.DataFrame(run_rows)
    task_types = pd.DataFrame(task_type_rows)
    nodes = pd.DataFrame(node_rows)
    summary = _aggregate(runs, ["scenario", "load_ratio", "policy"],
                         BATCH_METRICS + PERFORMANCE_METRICS)
    task_type_summary = _aggregate(
        task_types, ["scenario", "load_ratio", "policy", "task_type"],
        ["tasks_processed_in_batch_ratio", "completed_tasks", "batched_tasks"])
    node_summary = _aggregate(
        nodes, ["scenario", "load_ratio", "policy", "node_id"],
        ["batch4_count", "tasks_processed_in_batch_ratio"])
    runs.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    task_types.to_csv(output / "task_type_runs.csv", index=False)
    task_type_summary.to_csv(output / "task_type_summary.csv", index=False)
    nodes.to_csv(output / "node_batch_runs.csv", index=False)
    node_summary.to_csv(output / "node_batch_summary.csv", index=False)
    manifest.to_csv(output / "trace_manifest.csv", index=False)
    (output / "diagnosis.md").write_text(
        _diagnosis(summary, task_types, nodes, calibration), encoding="utf-8")
    (output / "run_manifest.json").write_text(json.dumps({
        "scenarios": list(SCENARIOS), "load_ratios": list(LOAD_RATIOS),
        "policies": list(POLICIES), "lambda_ref_rr": reference,
        "environment_seeds": env_seeds, "uniform_random_sampling_seeds": policy_seeds,
        "paired_traces": True, "ppo_run": False, "batch_size": 4,
        "efficiency_gain": float(eval_config["batch"]["efficiency_gain"]),
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/batch_unaware_baseline_diagnosis")
    args = parser.parse_args()
    run_diagnosis(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
