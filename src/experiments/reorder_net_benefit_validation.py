from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.experiments.high_load_batch_opportunity_scan import _queue_growth
from src.experiments.reorder_opportunity_audit import OpportunityAuditSimulator
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.workload.trace import generate_workload_trace


SCENARIOS = ("static", "combined")
ARRIVAL_RATES = (260, 280, 300, 320)
PRIMARY_RATES = (260, 280, 300)
DEVELOPMENT_SEEDS = tuple(range(31001, 31011))
POLICIES = ("ba_greedy_fifo", "ba_greedy_reorder")
SAMPLE_INTERVAL_S = 0.5
T_CRITICAL_95_N10 = 2.262

PERFORMANCE_METRICS = (
    "slo_goodput", "violation_rate", "throughput", "mean_e2e", "p95_e2e",
    "p99_e2e", "mean_queue_wait", "max_queue_depth", "mean_utilization",
)
BATCH_METRICS = (
    "batch1_count", "batch4_count", "fifo_batch_count", "reorder_batch_count",
    "tasks_processed_in_batch_ratio", "mean_actual_batch_size",
)
QUEUE_METRICS = (
    "mean_queue_length", "p95_queue_length", "max_queue_length",
    "measurement_queue_growth", "queue_growth_slope",
)
BYPASS_METRICS = (
    "bypassed_task_count", "mean_bypassed_wait", "p95_bypassed_wait",
    "max_bypassed_wait", "bypassed_task_violation_rate", "starvation_count",
    "max_task_wait",
)
TASK_TYPE_METRICS = (
    "completed_tasks", "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
    "tasks_processed_in_batch_ratio", "bypassed_task_count",
    "bypassed_task_violation_rate", "mean_waiting_time",
)


class PairedQueueSamplingSimulator(OpportunityAuditSimulator):
    """Diagnostic sampler only; execution remains in the frozen simulator."""

    def __init__(self, *args, heuristic=None, sample_interval_s=SAMPLE_INTERVAL_S, **kwargs):
        self.sample_interval_s = float(sample_interval_s)
        self.queue_samples: list[dict] = []
        super().__init__(*args, heuristic=heuristic, **kwargs)

    def start(self) -> None:
        if self._started:
            return
        super().start()
        self.env.process(self._sample_measurement_queue())

    def _sample_measurement_queue(self):
        yield self.env.timeout(max(0.0, self.warmup_s - float(self.env.now)))
        while float(self.env.now) <= self.measurement_end + 1e-12:
            self.queue_samples.append({
                "time": float(self.env.now),
                "measurement_elapsed_s": float(self.env.now - self.warmup_s),
                "total_waiting_queue_length": int(sum(len(node.queue) for node in self.nodes)),
            })
            remaining = self.measurement_end - float(self.env.now)
            if remaining <= 1e-12:
                break
            yield self.env.timeout(min(self.sample_interval_s, remaining))


def _mean_ci(values) -> tuple[float, float, float]:
    series = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if series.empty:
        return np.nan, np.nan, np.nan
    mean = float(series.mean())
    std = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    critical = T_CRITICAL_95_N10 if len(series) == 10 else 4.303 if len(series) == 3 else 1.96
    return mean, std, float(critical * std / np.sqrt(len(series)))


def _aggregate(frame: pd.DataFrame, groups: list[str], metrics) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys)); row["runs"] = len(group)
        for metric in metrics:
            mean, std, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _measured_action_counts(simulator, decisions: pd.DataFrame) -> dict:
    measured_ids = {task.task_id for task in simulator.tasks if task.measurement_eligible}
    fifo_batch = reorder_batch = 0
    for row in simulator.local_decision_trace:
        if len(row["execution_unit"]) != simulator.max_batch_size:
            continue
        if not any(task_id in measured_ids for task_id in row["execution_unit"]):
            continue
        if row["action"] == "FIFO_HEAD":
            fifo_batch += 1
        else:
            reorder_batch += 1
    cross = decisions[decisions.cross_barrier_batch_available]
    selected = cross.selected_action != "FIFO_HEAD"
    return {
        "fifo_batch_count": fifo_batch,
        "reorder_batch_count": reorder_batch,
        "cross_barrier_opportunity_count": len(cross),
        "reorder_selected_count": int(selected.sum()),
        "fifo_selected_at_cross_barrier": int((~selected).sum()),
        "reorder_selection_rate": float(selected.mean()) if len(cross) else 0.0,
        "cross_barrier_opportunity_realization_rate": (
            float(selected.mean()) if len(cross) else 0.0),
        "resnet_batch_selected_at_cross_barrier": int(
            (cross.selected_action == "RESNET_BATCH").sum()),
        "bert_batch_selected_at_cross_barrier": int(
            (cross.selected_action == "BERT_BATCH").sum()),
    }


def _queue_metrics(decisions: pd.DataFrame, samples: pd.DataFrame) -> dict:
    queue = decisions.queue_length.to_numpy(float)
    return {
        "mean_queue_length": float(queue.mean()),
        "p95_queue_length": float(np.percentile(queue, 95)),
        "max_queue_length": int(queue.max()),
        **_queue_growth(samples),
    }


def _task_type_rows(result, metadata: dict, measurement_s: float) -> list[dict]:
    rows = []
    for task_type, group in result.tasks.groupby("task_type"):
        bypassed = group.bypassed_count > 0
        met = group.slo_met.astype(bool)
        rows.append({
            **metadata, "task_type": task_type, "completed_tasks": len(group),
            "violation_rate": float(1.0 - met.mean()),
            "slo_goodput": float(met.sum() / measurement_s),
            "p95_e2e": float(np.percentile(group.e2e_latency, 95)),
            "p99_e2e": float(np.percentile(group.e2e_latency, 99)),
            "tasks_processed_in_batch_ratio": float((group.batch_size == 4).mean()),
            "bypassed_task_count": int(bypassed.sum()),
            "bypassed_task_violation_rate": (
                float(1.0 - group.loc[bypassed, "slo_met"].astype(bool).mean())
                if bypassed.any() else 0.0),
            "mean_waiting_time": float(group.queue_wait.mean()),
        })
    return rows


def _paired_long(frame: pd.DataFrame, metrics, extra_keys=()) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["scenario", "arrival_rate_tasks_per_second", "environment_seed", *extra_keys]
    indexed = frame.set_index(keys + ["policy"])
    rows = []
    for key in frame[keys].drop_duplicates().itertuples(index=False, name=None):
        reorder = indexed.loc[key + ("ba_greedy_reorder",)]
        fifo = indexed.loc[key + ("ba_greedy_fifo",)]
        for metric in metrics:
            rows.append({**dict(zip(keys, key)), "metric": metric,
                         "fifo_value": float(fifo[metric]),
                         "reorder_value": float(reorder[metric]),
                         "paired_difference": float(reorder[metric] - fifo[metric])})
    pairs = pd.DataFrame(rows)
    groups = ["scenario", "arrival_rate_tasks_per_second", *extra_keys, "metric"]
    summary_rows = []
    for keys_value, group in pairs.groupby(groups, sort=False):
        keys_value = keys_value if isinstance(keys_value, tuple) else (keys_value,)
        mean, std, ci = _mean_ci(group.paired_difference)
        summary_rows.append({**dict(zip(groups, keys_value)), "pairs": len(group),
                             "fifo_mean": float(group.fifo_value.mean()),
                             "reorder_mean": float(group.reorder_value.mean()),
                             "mean_paired_difference": mean,
                             "std_paired_difference": std,
                             "ci95_paired_difference": ci,
                             "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pairs, pd.DataFrame(summary_rows)


def _wide_paired(summary: pd.DataFrame, metrics) -> pd.DataFrame:
    rows = []
    for (scenario, rate), group in summary.groupby(
            ["scenario", "arrival_rate_tasks_per_second"], sort=False):
        row = {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
               "condition": "STRESS_POINT" if rate == 320 else "PRIMARY"}
        indexed = group.set_index("metric")
        for metric in metrics:
            if metric not in indexed.index:
                continue
            values = indexed.loc[metric]
            row[f"fifo_{metric}"] = values.fifo_mean
            row[f"reorder_{metric}"] = values.reorder_mean
            row[f"reorder_minus_fifo_{metric}"] = values.mean_paired_difference
            row[f"reorder_minus_fifo_{metric}_ci95"] = values.ci95_paired_difference
        rows.append(row)
    return pd.DataFrame(rows)


def _evidence_flags(performance: pd.DataFrame, batch: pd.DataFrame,
                    bypass_pairs: pd.DataFrame, task_pairs: pd.DataFrame) -> dict:
    primary_batch = batch[
        batch.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)
        & (batch.metric == "tasks_processed_in_batch_ratio")]
    effective_batch = bool(
        (primary_batch.mean_paired_difference > 0).all()
        and ((primary_batch.ci95_lower > 0).sum() >= len(primary_batch) / 2))
    primary_perf = performance[performance.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    beneficial = []
    directions = {"slo_goodput": 1, "violation_rate": -1, "p99_e2e": -1,
                  "mean_queue_wait": -1, "max_queue_depth": -1}
    for metric, direction in directions.items():
        cells = primary_perf[primary_perf.metric == metric]
        signed = direction * cells.mean_paired_difference
        signed_lower = signed - cells.ci95_paired_difference
        beneficial.append(bool((signed > 0).sum() >= len(cells) / 2
                               and (signed_lower > 0).any()))
    quality_benefit = any(beneficial)
    primary_safety = bypass_pairs[
        bypass_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)
        & bypass_pairs.metric.isin(["starvation_count", "max_task_wait"])]
    starvation = primary_safety[primary_safety.metric == "starvation_count"]
    no_additional_starvation = bool(
        (starvation.mean_paired_difference <= 0).all()
        and not (primary_safety.ci95_lower > 0).any())
    type_primary = task_pairs[task_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    type_violation = type_primary[type_primary.metric == "violation_rate"]
    severe_type_sacrifice = bool(
        ((type_violation.ci95_lower > 0) & (type_violation.mean_paired_difference > 0)).
        groupby(type_violation.task_type).sum().max() >= 2)
    safe = bool(no_additional_starvation and not severe_type_sacrifice)
    batch_consistent = bool((primary_batch.mean_paired_difference > 0).all())
    quality_sign_cells = []
    for metric, direction in directions.items():
        cells = primary_perf[primary_perf.metric == metric]
        quality_sign_cells.append(int((direction * cells.mean_paired_difference > 0).sum()))
    consistent = bool(batch_consistent and max(quality_sign_cells, default=0) >= 4)
    net = bool(effective_batch and quality_benefit and safe)
    return {"QUEUE_REORDER_NET_BENEFIT": net, "SAFE_REORDER_BEHAVIOR": safe,
            "REORDER_EFFECT_CONSISTENT": consistent,
            "READY_FOR_RL_QUEUE_CONTROL": bool(net and safe and consistent),
            "effective_batch": effective_batch, "quality_benefit": quality_benefit,
            "no_additional_starvation": no_additional_starvation,
            "severe_task_type_sacrifice": severe_type_sacrifice}


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame[columns]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in values) + " |")
    return "\n".join(lines)


def _diagnosis(flags, batch_wide, opportunity, performance, queue_wide,
               bypass_summary, bypass_pairs, task_pairs, stress):
    primary_batch = batch_wide[batch_wide.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    opp_columns = ["scenario", "arrival_rate_tasks_per_second",
                   "cross_barrier_opportunity_count_mean", "reorder_selection_rate_mean",
                   "resnet_batch_selected_at_cross_barrier_mean",
                   "bert_batch_selected_at_cross_barrier_mean"]
    batch_columns = ["scenario", "arrival_rate_tasks_per_second",
                     "reorder_minus_fifo_batch4_count",
                     "reorder_minus_fifo_tasks_processed_in_batch_ratio",
                     "reorder_minus_fifo_tasks_processed_in_batch_ratio_ci95"]
    perf_key = performance[
        performance.metric.isin(["slo_goodput", "violation_rate", "p99_e2e"])]
    perf_columns = ["scenario", "arrival_rate_tasks_per_second", "metric",
                    "mean_paired_difference", "ci95_paired_difference"]
    queue_columns = ["scenario", "arrival_rate_tasks_per_second",
                     "reorder_minus_fifo_mean_queue_length",
                     "reorder_minus_fifo_p95_queue_length",
                     "reorder_minus_fifo_queue_growth_slope"]
    bypass_columns = ["scenario", "arrival_rate_tasks_per_second", "policy",
                      "bypassed_task_count_mean", "p95_bypassed_wait_mean",
                      "starvation_count_mean", "max_task_wait_mean"]
    bypass_pair_key = bypass_pairs[
        bypass_pairs.metric.isin(["starvation_count", "max_task_wait"])]
    bypass_pair_columns = [
        "scenario", "arrival_rate_tasks_per_second", "metric",
        "mean_paired_difference", "ci95_paired_difference"]
    type_key = task_pairs[
        task_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)
        & task_pairs.metric.isin(["violation_rate", "slo_goodput",
                                  "tasks_processed_in_batch_ratio", "mean_waiting_time"])]
    type_columns = ["scenario", "arrival_rate_tasks_per_second", "task_type", "metric",
                    "mean_paired_difference", "ci95_paired_difference"]
    return f"""# Restricted Queue-Reorder Net Benefit Validation

## Verdict

- `QUEUE_REORDER_NET_BENEFIT = {flags['QUEUE_REORDER_NET_BENEFIT']}`
- `SAFE_REORDER_BEHAVIOR = {flags['SAFE_REORDER_BEHAVIOR']}`
- `REORDER_EFFECT_CONSISTENT = {flags['REORDER_EFFECT_CONSISTENT']}`
- `READY_FOR_RL_QUEUE_CONTROL = {flags['READY_FOR_RL_QUEUE_CONTROL']}`

Global routing is identical `BatchAwareGreedyFIFO` in both arms. The sole experimental
variable is local `FIFO_HEAD` authority versus the unchanged `SafeBatchReorderHeuristic`.
Ten paired development seeds use identical workload/network/compute traces per cell. No PPO,
Reward change, profile change, simulator change, MSL, or formal sweep was performed.

## A and C. Extra effective Batch under Reorder

{_markdown(primary_batch, batch_columns)}

Positive differences mean Reorder produced more Batch-4 executions/tasks than paired FIFO.

## B. Cross-barrier opportunity utilization

{_markdown(opportunity, opp_columns)}

The selection/realization rate is conditioned on real cross-barrier decision states, not on
all local decisions.

## C-F. Translation into service quality and queue pressure

{_markdown(perf_key, perf_columns)}

{_markdown(queue_wide, queue_columns)}

For `slo_goodput`, positive is beneficial. For violation, P99, and queue metrics, negative
is beneficial. Conclusions use paired effects, their 95% CIs, and trends across 260/280/300;
Batch-ratio improvement alone is insufficient.

## G. Bypass and starvation cost

{_markdown(bypass_summary, bypass_columns)}

Paired Reorder-minus-FIFO safety effects:

{_markdown(bypass_pair_key, bypass_pair_columns)}

`no_additional_starvation = {flags['no_additional_starvation']}`. Absolute starvation counts
reflect total queue wait above 100 ms and are already nonzero in FIFO; safety is therefore
attributed using paired increases, not an impossible zero-count requirement at high load.

## H. ResNet/BERT fairness

{_markdown(type_key, type_columns)}

`severe_task_type_sacrifice = {flags['severe_task_type_sacrifice']}`. A sacrifice requires
repeated paired-CI evidence of higher violation for one task type, not merely a noisy mean.

## I. 320 tasks/s stress point

{_markdown(stress, list(stress.columns))}

The stress point is reported separately and cannot by itself establish mechanism validity.

## J. Causal chain and net benefit

- Effective Batch evidence: `{flags['effective_batch']}`.
- At least one primary service-quality/queue benefit with paired evidence: `{flags['quality_benefit']}`.
- Safe behavior without starvation or severe task-type sacrifice: `{flags['SAFE_REORDER_BEHAVIOR']}`.
- Cross-rate consistency: `{flags['REORDER_EFFECT_CONSISTENT']}`.

The experiment stops here. No next-stage mechanism is implemented automatically.
"""


def run_validation(config: dict,
                   output_dir: str | Path = "outputs/reorder_net_benefit_validation"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    eval_config = clone_config(config)
    eval_config["batch"]["enabled"] = True
    eval_config["batch"]["max_batch_size"] = 4
    eval_config["experiment"]["warmup_s"] = 5.0
    eval_config["experiment"]["measurement_s"] = 20.0
    duration = 25.0
    windows = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
    dynamics = {(scenario, seed): build_scenario(
        eval_config, scenario, seed + 200000, windows)[:2]
        for scenario in SCENARIOS for seed in DEVELOPMENT_SEEDS}
    workloads = {(rate, seed): generate_workload_trace(
        rate, duration, eval_config["workload"]["task_mix"],
        eval_config["workload"]["slo_s"], seed)
        for rate in ARRIVAL_RATES for seed in DEVELOPMENT_SEEDS}

    run_rows, task_rows, decision_frames = [], [], []
    for scenario in SCENARIOS:
        for rate in ARRIVAL_RATES:
            for seed in DEVELOPMENT_SEEDS:
                workload = workloads[(rate, seed)]
                network, compute = dynamics[(scenario, seed)]
                for policy in POLICIES:
                    heuristic = (SafeBatchReorderHeuristic()
                                 if policy == "ba_greedy_reorder" else None)
                    mode = "batch_reorder" if heuristic else "fifo"
                    simulator = PairedQueueSamplingSimulator(
                        eval_config, workload, BatchAwareGreedyFIFO(), network, compute,
                        queue_control_mode=mode, heuristic=heuristic)
                    result = simulator.run(rate, None, 180.0, scenario)
                    decisions = pd.DataFrame(simulator.audit_rows)
                    decisions = decisions[decisions.measurement_relevant].copy()
                    samples = pd.DataFrame(simulator.queue_samples)
                    metadata = {"scenario": scenario,
                                "arrival_rate_tasks_per_second": rate,
                                "environment_seed": seed, "policy": policy,
                                "condition": "STRESS_POINT" if rate == 320 else "PRIMARY"}
                    action = _measured_action_counts(simulator, decisions)
                    queue = _queue_metrics(decisions, samples)
                    run_rows.append({**result.summary, **metadata, **action, **queue,
                                     "batch4_count": result.summary["batchB_count"]})
                    task_rows.extend(_task_type_rows(
                        result, metadata, eval_config["experiment"]["measurement_s"]))
                    for key, value in reversed(list(metadata.items())):
                        decisions.insert(0, key, value)
                    decision_frames.append(decisions)
            print(f"Reorder net-benefit {scenario} rate={rate} complete", flush=True)

    runs = pd.DataFrame(run_rows)
    task_runs = pd.DataFrame(task_rows)
    policy_summary = _aggregate(
        runs, ["scenario", "arrival_rate_tasks_per_second", "policy"],
        PERFORMANCE_METRICS + BATCH_METRICS + QUEUE_METRICS)
    performance_pairs_raw, performance_pairs = _paired_long(runs, PERFORMANCE_METRICS)
    batch_pairs_raw, batch_pairs = _paired_long(runs, BATCH_METRICS)
    queue_pairs_raw, queue_pairs = _paired_long(runs, QUEUE_METRICS)
    task_pairs_raw, task_pairs = _paired_long(
        task_runs, TASK_TYPE_METRICS, extra_keys=("task_type",))
    batch_wide = _wide_paired(batch_pairs, BATCH_METRICS)
    batch_wide["extra_batch4_due_to_reorder"] = batch_wide[
        "reorder_minus_fifo_batch4_count"]
    batch_wide["reorder_minus_fifo_batch_task_ratio"] = batch_wide[
        "reorder_minus_fifo_tasks_processed_in_batch_ratio"]
    queue_wide = _wide_paired(queue_pairs, QUEUE_METRICS)
    opportunity_metrics = (
        "cross_barrier_opportunity_count", "reorder_selected_count",
        "fifo_selected_at_cross_barrier", "reorder_selection_rate",
        "cross_barrier_opportunity_realization_rate",
        "resnet_batch_selected_at_cross_barrier",
        "bert_batch_selected_at_cross_barrier",
    )
    opportunity = _aggregate(
        runs[runs.policy == "ba_greedy_reorder"],
        ["scenario", "arrival_rate_tasks_per_second"], opportunity_metrics)
    bypass = _aggregate(
        runs, ["scenario", "arrival_rate_tasks_per_second", "policy"], BYPASS_METRICS)
    bypass_pairs_raw, bypass_pairs = _paired_long(runs, BYPASS_METRICS)
    task_summary = _aggregate(
        task_runs, ["scenario", "arrival_rate_tasks_per_second", "policy", "task_type"],
        TASK_TYPE_METRICS)
    flags = _evidence_flags(performance_pairs, batch_pairs, bypass_pairs, task_pairs)
    stress = pd.concat([
        performance_pairs[performance_pairs.arrival_rate_tasks_per_second == 320],
        batch_pairs[batch_pairs.arrival_rate_tasks_per_second == 320],
        queue_pairs[queue_pairs.arrival_rate_tasks_per_second == 320],
    ], ignore_index=True)
    diagnosis = _diagnosis(flags, batch_wide, opportunity, performance_pairs,
                           queue_wide, bypass, bypass_pairs, task_pairs, stress)

    policy_summary.to_csv(output / "policy_summary.csv", index=False)
    performance_pairs.to_csv(output / "paired_performance.csv", index=False)
    batch_wide.to_csv(output / "batch_comparison.csv", index=False)
    opportunity.to_csv(output / "opportunity_utilization.csv", index=False)
    queue_wide.to_csv(output / "queue_comparison.csv", index=False)
    bypass.to_csv(output / "bypass_summary.csv", index=False)
    bypass_pairs.to_csv(output / "bypass_paired.csv", index=False)
    bypass_pairs_raw.to_csv(output / "bypass_paired_runs.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    stress.to_csv(output / "stress_point_summary.csv", index=False)
    runs.to_csv(output / "validation_runs.csv", index=False)
    task_runs.to_csv(output / "task_type_runs.csv", index=False)
    performance_pairs_raw.to_csv(output / "paired_performance_runs.csv", index=False)
    task_pairs.to_csv(output / "task_type_paired.csv", index=False)
    task_pairs_raw.to_csv(output / "task_type_paired_runs.csv", index=False)
    pd.concat(decision_frames, ignore_index=True).to_csv(
        output / "local_decision_audit.csv.gz", index=False, compression="gzip")
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "scenarios": SCENARIOS, "arrival_rates": ARRIVAL_RATES,
        "primary_rates": PRIMARY_RATES, "stress_rate": 320,
        "development_seeds": DEVELOPMENT_SEEDS, "paired_crn": True,
        "global_policy_both_arms": "BatchAwareGreedyFIFO",
        "fifo_local": "FIFO_HEAD", "reorder_local": "SafeBatchReorderHeuristic",
        "ppo_trained": False, "reward_modified": False,
        "simulator_modified": False, "msl_run": False,
    }, indent=2), encoding="utf-8")
    return flags, performance_pairs, batch_wide


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/reorder_net_benefit_validation")
    args = parser.parse_args()
    run_validation(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
