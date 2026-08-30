from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.greedy import GreedyPolicy
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.workload.dynamics import write_rows
from src.workload.trace import (file_sha256, generate_workload_trace,
                                write_workload_trace)


SCENARIOS = ("static", "combined")
LOAD_RATIOS = (0.6, 0.8, 1.0)
ENVIRONMENT_SEEDS = (31001, 31002, 31003)
VARIANTS = (
    "original_greedy_fifo",
    "batch_aware_greedy_fifo",
    "batch_aware_greedy_reorder",
)
PERFORMANCE_METRICS = (
    "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
    "mean_queue_wait", "throughput", "mean_utilization", "max_queue_depth",
    "max_task_wait", "assignment_top1_ratio", "assignment_cv",
)
BATCH_METRICS = (
    "batch1_count", "batch4_count", "tasks_processed_in_batch_ratio",
    "mean_actual_batch_size", "reorder_batch_count", "fifo_batch_count",
)
BYPASS_METRICS = (
    "bypassed_task_count", "mean_bypassed_wait", "p95_bypassed_wait",
    "max_bypassed_wait", "bypassed_task_violation_rate", "starvation_count",
    "max_task_wait",
)


class HeuristicQueueControlSimulator(QueueControlSimulator):
    """Thin controller adapter; queue-control semantics remain in the frozen simulator."""

    def __init__(self, *args, heuristic: SafeBatchReorderHeuristic, **kwargs):
        self.heuristic = heuristic
        super().__init__(*args, local_controller=None, **kwargs)

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        return self.heuristic.select_action(self, node_index)


def _aggregate(frame: pd.DataFrame, groups: list[str], metrics) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys)); row["runs"] = len(group)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_ci95"] = (
                float(4.303 * values.std(ddof=1) / np.sqrt(len(values)))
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
        formatted = [f"{value:.6f}" if isinstance(value, float) and np.isfinite(value)
                     else "" if isinstance(value, float) else str(value) for value in values]
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def _trace_plan(config: dict, output: Path):
    reference = 180.0
    duration = float(config["experiment"]["warmup_s"]
                     + config["experiment"]["measurement_s"])
    windows = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
    workloads, dynamics, manifest = {}, {}, []
    trace_dir = output / "paired_traces"
    for ratio in LOAD_RATIOS:
        for seed in ENVIRONMENT_SEEDS:
            workload = generate_workload_trace(
                reference * ratio, duration, config["workload"]["task_mix"],
                config["workload"]["slo_s"], seed)
            workloads[(ratio, seed)] = workload
            path = trace_dir / f"load_{ratio:.2f}" / f"env_{seed}" / "workload.csv"
            write_workload_trace(workload, path)
            manifest.append({"scenario": "shared", "load_ratio": ratio,
                             "environment_seed": seed, "kind": "workload",
                             "sha256": file_sha256(path)})
    for scenario in SCENARIOS:
        for seed in ENVIRONMENT_SEEDS:
            network, compute, _ = build_scenario(
                config, scenario, seed + 200000, windows)
            dynamics[(scenario, seed)] = (network, compute)
            for kind, rows in (("network", network), ("compute", compute)):
                path = trace_dir / f"scenario_{scenario}" / f"env_{seed}" / f"{kind}.csv"
                write_rows(rows, path)
                manifest.append({"scenario": scenario, "load_ratio": np.nan,
                                 "environment_seed": seed, "kind": kind,
                                 "sha256": file_sha256(path)})
    return reference, workloads, dynamics, pd.DataFrame(manifest)


def _make_run(config, variant, workload, network, compute):
    if variant == "original_greedy_fifo":
        return QueueControlSimulator(
            config, workload, GreedyPolicy(), network, compute,
            queue_control_mode="fifo"), None
    policy = BatchAwareGreedyFIFO()
    if variant == "batch_aware_greedy_fifo":
        return QueueControlSimulator(
            config, workload, policy, network, compute,
            queue_control_mode="fifo"), None
    heuristic = SafeBatchReorderHeuristic()
    return HeuristicQueueControlSimulator(
        config, workload, policy, network, compute,
        queue_control_mode="batch_reorder", heuristic=heuristic), heuristic


def _measured_queue_action_counts(simulator) -> tuple[int, int]:
    eligible = {task.task_id for task in simulator.tasks if task.measurement_eligible}
    reorder = 0; fifo = 0
    for row in simulator.local_decision_trace:
        measured = any(task_id in eligible for task_id in row["execution_unit"])
        if not measured or len(row["execution_unit"]) != simulator.max_batch_size:
            continue
        if row["action"] == "FIFO_HEAD":
            fifo += 1
        else:
            reorder += 1
    return reorder, fifo


def _task_type_rows(result, metadata):
    rows = []
    for task_type, group in result.tasks.groupby("task_type"):
        bypassed = group.bypassed_count > 0
        rows.append({
            **metadata, "task_type": task_type, "completed_tasks": len(group),
            "violation_rate": float(1.0 - group.slo_met.astype(bool).mean()),
            "p95_e2e": float(np.percentile(group.e2e_latency, 95)),
            "p99_e2e": float(np.percentile(group.e2e_latency, 99)),
            "tasks_processed_in_batch_ratio": float((group.batch_size == 4).mean()),
            "bypassed_task_count": int(bypassed.sum()),
            "bypassed_task_violation_rate": (
                float(1.0 - group.loc[bypassed, "slo_met"].astype(bool).mean())
                if bypassed.any() else 0.0),
        })
    return rows


def _paired_runs(runs: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("batch_aware_routing_minus_original",
         "batch_aware_greedy_fifo", "original_greedy_fifo"),
        ("reorder_minus_fifo",
         "batch_aware_greedy_reorder", "batch_aware_greedy_fifo"),
    )
    metrics = PERFORMANCE_METRICS + BATCH_METRICS + BYPASS_METRICS
    rows = []
    keys = ["scenario", "load_ratio", "environment_seed"]
    indexed = runs.set_index(keys + ["policy"])
    for comparison, left, right in comparisons:
        for key in runs[keys].drop_duplicates().itertuples(index=False, name=None):
            a = indexed.loc[key + (left,)]; b = indexed.loc[key + (right,)]
            for metric in dict.fromkeys(metrics):
                rows.append({"comparison": comparison, **dict(zip(keys, key)),
                             "metric": metric,
                             "difference": float(a[metric] - b[metric])})
    pairs = pd.DataFrame(rows)
    summary = _aggregate(pairs, ["scenario", "load_ratio", "comparison", "metric"],
                         ["difference"])
    return pairs, summary.rename(columns={
        "difference_mean": "mean_paired_difference",
        "difference_std": "std_paired_difference",
        "difference_ci95": "ci95_paired_difference"})


def _diagnosis(policy, batch, task_type, bypass, paired, runs):
    routing = paired[paired.comparison == "batch_aware_routing_minus_original"]
    reorder = paired[paired.comparison == "reorder_minus_fifo"]

    def mean_diff(frame, metric):
        values = frame[frame.metric == metric].mean_paired_difference
        return float(values.mean())

    routing_batch_gain = mean_diff(routing, "tasks_processed_in_batch_ratio")
    routing_violation = mean_diff(routing, "violation_rate")
    routing_queue = mean_diff(routing, "assignment_cv")
    batch_cells = routing[routing.metric == "tasks_processed_in_batch_ratio"]
    routing_batch_evidence = bool(((batch_cells.mean_paired_difference - batch_cells.ci95_paired_difference) > 0).any())
    routing_useful = bool(routing_batch_evidence and routing_violation <= 0.005)
    reorder_batch_gain = mean_diff(reorder, "tasks_processed_in_batch_ratio")
    reorder_goodput = mean_diff(reorder, "slo_goodput")
    reorder_violation = mean_diff(reorder, "violation_rate")
    reorder_p99 = mean_diff(reorder, "p99_e2e")
    reorder_net = bool(reorder_batch_gain > 0 and reorder_goodput > 0
                       and reorder_violation <= 0 and reorder_p99 <= 0)
    reorder_runs = runs[runs.policy == "batch_aware_greedy_reorder"]
    starvation_ok = bool(reorder_runs.starvation_count.sum() == 0)

    type_pivot = task_type.pivot_table(
        index=["scenario", "load_ratio", "task_type"], columns="policy",
        values=["violation_rate_mean", "tasks_processed_in_batch_ratio_mean"])
    type_rows = []
    for index, row in type_pivot.iterrows():
        type_rows.append({
            "scenario": index[0], "load_ratio": index[1], "task_type": index[2],
            "reorder_minus_fifo_violation": row[("violation_rate_mean",
                                                  "batch_aware_greedy_reorder")]
                - row[("violation_rate_mean", "batch_aware_greedy_fifo")],
            "reorder_minus_fifo_batch_ratio": row[("tasks_processed_in_batch_ratio_mean",
                                                    "batch_aware_greedy_reorder")]
                - row[("tasks_processed_in_batch_ratio_mean", "batch_aware_greedy_fifo")],
        })
    type_compare = pd.DataFrame(type_rows)
    type_sacrifice = bool((type_compare.reorder_minus_fifo_violation > 0.02).any())
    ready = bool(reorder_net and starvation_ok and not type_sacrifice)
    key_policy = policy[["scenario", "load_ratio", "policy",
                         "violation_rate_mean", "slo_goodput_mean",
                         "p99_e2e_mean", "assignment_cv_mean"]]
    key_batch = batch[["scenario", "load_ratio", "policy",
                       "tasks_processed_in_batch_ratio_mean",
                       "reorder_batch_count_mean", "fifo_batch_count_mean"]]
    key_bypass = bypass[["scenario", "load_ratio", "policy",
                         "bypassed_task_count_mean",
                         "bypassed_task_violation_rate_mean",
                         "starvation_count_mean"]]
    return f"""# Batch-aware Routing and Restricted Reorder Mechanism Diagnosis

## Verdict

- `BATCH_AWARE_ROUTING_USEFUL = {routing_useful}`
- `QUEUE_REORDER_NET_BENEFIT = {reorder_net}`
- `STARVATION_ACCEPTABLE = {starvation_ok}`
- `READY_FOR_RL_QUEUE_CONTROL = {ready}`

No PPO was trained. Reward, workload, topology, Batch profiles, and the validated
queue-reorder simulator were not modified. This is a small mechanism study, not a
formal load sweep or MSL experiment. Every comparison uses three paired environment
seeds with identical workload/network/compute traces.

## Mechanism definitions

Original Greedy remains `network + committed backlog + estimated service time`.
`BatchAwareGreedyFIFO` subtracts a physical-time benefit with `lambda_batch=1.0`:
`min((same_type_waiting + same_type_inflight + 1)/4, 1) * max(0, T1-T4/4)`.
The benefit is measured in seconds, the same unit as base cost; no normalization or
searched bonus is used. Its local action remains fixed to FIFO_HEAD.

`SafeBatchReorderHeuristic` compares the profile saving `4*T1-T4`, but rejects a type
Batch whenever any actually bypassed task has remaining slack no greater than the
slowdown-adjusted Batch service time. It uses no prediction or lookahead.

## A-B. Batch-aware routing versus Original Greedy

Mean paired Batch-task-ratio change = {routing_batch_gain:.6f}; mean violation change =
{routing_violation:.6f}; mean assignment-CV change = {routing_queue:.6f}. Positive CV
change indicates greater node imbalance.

{_markdown(key_policy)}

## C-E-I. FIFO versus restricted reorder under identical routing

Mean paired changes (reorder minus FIFO): Batch-task ratio {reorder_batch_gain:.6f},
SLO goodput {reorder_goodput:.6f}, violation {reorder_violation:.6f}, P99
{reorder_p99:.6f}. Positive Batch ratio/goodput and negative violation/P99 are beneficial.

{_markdown(key_batch)}

## F. Task-type fairness

No task type is declared sacrificed unless its mean violation increases by more than
0.02 in at least one scenario/load cell. Observed sacrifice = {type_sacrifice}.

{_markdown(type_compare)}

## G-H. Bypass safety and starvation

{_markdown(key_bypass)}

Starvation uses the frozen simulator diagnostic threshold and never intervenes in
scheduling or Reward. The complete per-type and per-cell uncertainty estimates are in
the CSV outputs.

## Stop condition

The experiment stops here. No PPO, Reward change, MSL, formal sweep, attention,
counterfactual reward, or Batch-efficiency tuning was performed.
"""


def run_diagnosis(config: dict, output_dir: str | Path = "outputs/reorder_mechanism_diagnosis"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    eval_config = clone_config(config)
    eval_config["batch"]["enabled"] = True
    eval_config["batch"]["max_batch_size"] = 4
    eval_config["batch"]["starvation_threshold_s"] = 0.100
    eval_config["experiment"]["warmup_s"] = 5.0
    eval_config["experiment"]["measurement_s"] = 20.0
    reference, workloads, dynamics, manifest = _trace_plan(eval_config, output)
    manifest.to_csv(output / "paired_trace_manifest.csv", index=False)

    run_rows, type_rows = [], []
    for scenario in SCENARIOS:
        for ratio in LOAD_RATIOS:
            rate = reference * ratio
            for seed in ENVIRONMENT_SEEDS:
                workload = workloads[(ratio, seed)]
                network, compute = dynamics[(scenario, seed)]
                for variant in VARIANTS:
                    simulator, heuristic = _make_run(
                        eval_config, variant, workload, network, compute)
                    result = simulator.run(rate, ratio, reference, scenario)
                    reorder_count, fifo_count = _measured_queue_action_counts(simulator)
                    assignments = result.nodes.assigned_tasks.to_numpy(float)
                    metadata = {"scenario": scenario, "load_ratio": ratio,
                                "arrival_rate": rate, "environment_seed": seed,
                                "policy": variant}
                    row = {**result.summary, **metadata,
                           "batch4_count": result.summary["batchB_count"],
                           "reorder_batch_count": reorder_count,
                           "fifo_batch_count": fifo_count,
                           "assignment_top1_ratio": assignments.max() / max(assignments.sum(), 1),
                           "assignment_cv": assignments.std() / max(assignments.mean(), 1e-12)}
                    run_rows.append(row)
                    type_rows.extend(_task_type_rows(result, metadata))
            print(f"Reorder mechanism {scenario} load={ratio:.1f} complete", flush=True)

    runs = pd.DataFrame(run_rows)
    type_runs = pd.DataFrame(type_rows)
    policy = _aggregate(runs, ["scenario", "load_ratio", "policy"], PERFORMANCE_METRICS)
    batch = _aggregate(runs, ["scenario", "load_ratio", "policy"], BATCH_METRICS)
    task_type = _aggregate(
        type_runs, ["scenario", "load_ratio", "policy", "task_type"],
        ["violation_rate", "p95_e2e", "p99_e2e",
         "tasks_processed_in_batch_ratio", "bypassed_task_count",
         "bypassed_task_violation_rate"])
    bypass = _aggregate(runs, ["scenario", "load_ratio", "policy"], BYPASS_METRICS)
    pair_runs, paired = _paired_runs(runs)
    runs.to_csv(output / "mechanism_runs.csv", index=False)
    policy.to_csv(output / "policy_summary.csv", index=False)
    batch.to_csv(output / "batch_summary.csv", index=False)
    task_type.to_csv(output / "task_type_summary.csv", index=False)
    bypass.to_csv(output / "bypass_summary.csv", index=False)
    pair_runs.to_csv(output / "paired_run_differences.csv", index=False)
    paired.to_csv(output / "paired_comparison.csv", index=False)
    (output / "diagnosis.md").write_text(
        _diagnosis(policy, batch, task_type, bypass, paired, runs), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "scenarios": SCENARIOS, "load_ratios": LOAD_RATIOS,
        "environment_seeds": ENVIRONMENT_SEEDS, "paired_crn": True,
        "lambda_batch": 1.0, "ppo_trained": False, "reward_modified": False,
        "queue_reorder_simulator_modified": False, "msl_run": False,
    }, indent=2), encoding="utf-8")
    return policy, batch, task_type, bypass, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/reorder_mechanism_diagnosis")
    args = parser.parse_args()
    run_diagnosis(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
