from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.experiments.reorder_mechanism_diagnosis import ENVIRONMENT_SEEDS
from src.experiments.reorder_opportunity_audit import (
    OpportunityAuditSimulator,
    QUEUE_BINS,
    TYPE_BINS,
    queue_length_bin,
    type_count_bin,
)
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.workload.trace import generate_workload_trace


SCENARIOS = ("static", "combined")
COARSE_RATES = tuple(range(180, 361, 20))
EXTENDED_RATES = tuple(range(380, 601, 20))
SAMPLE_INTERVAL_S = 0.5


class QueueSamplingOpportunitySimulator(OpportunityAuditSimulator):
    """Read-only queue sampler around the frozen FIFO queue-control simulator."""

    def __init__(self, *args, sample_interval_s: float = SAMPLE_INTERVAL_S, **kwargs):
        self.sample_interval_s = float(sample_interval_s)
        self.queue_samples: list[dict] = []
        super().__init__(*args, heuristic=None, **kwargs)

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
                **{f"{node.node_id}_waiting_queue_length": len(node.queue)
                   for node in self.nodes},
            })
            remaining = self.measurement_end - float(self.env.now)
            if remaining <= 1e-12:
                break
            yield self.env.timeout(min(self.sample_interval_s, remaining))


def _mean_ci(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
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


def _scan_distribution(decisions: pd.DataFrame, value_column: str, bins,
                       bin_fn) -> pd.DataFrame:
    groups = ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]
    frame = decisions.copy()
    frame["bucket"] = frame[value_column].map(bin_fn)
    counts = frame.groupby(groups + ["bucket"]).size().rename("count").reset_index()
    totals = frame.groupby(groups).size().rename("total").reset_index()
    cells = totals[groups].assign(_key=1).merge(
        pd.DataFrame({"bucket": list(bins), "_key": 1}), on="_key").drop(columns="_key")
    cells = cells.merge(counts, on=groups + ["bucket"], how="left").fillna({"count": 0})
    cells = cells.merge(totals, on=groups, how="left")
    cells["count"] = cells["count"].astype(int)
    cells["ratio"] = cells["count"] / cells["total"].clip(lower=1)
    return cells


def _queue_growth(samples: pd.DataFrame) -> dict:
    if samples.empty:
        return {
            "queue_length_at_measurement_start": 0.0,
            "queue_length_at_measurement_midpoint": 0.0,
            "queue_length_at_measurement_end": 0.0,
            "measurement_queue_growth": 0.0,
            "queue_growth_slope": 0.0,
            "queue_sample_count": 0,
        }
    elapsed = samples.measurement_elapsed_s.to_numpy(float)
    queue = samples.total_waiting_queue_length.to_numpy(float)
    duration = float(elapsed.max())

    def nearest(target: float) -> float:
        return float(queue[int(np.argmin(np.abs(elapsed - target)))])

    start, midpoint, end = nearest(0.0), nearest(duration / 2.0), nearest(duration)
    slope = float(np.polyfit(elapsed, queue, 1)[0]) if len(samples) >= 2 else 0.0
    return {
        "queue_length_at_measurement_start": start,
        "queue_length_at_measurement_midpoint": midpoint,
        "queue_length_at_measurement_end": end,
        "measurement_queue_growth": end - start,
        "queue_growth_slope": slope,
        "queue_sample_count": len(samples),
    }


def _opportunity_row(decisions: pd.DataFrame, metadata: dict, completed: int) -> dict:
    total = len(decisions)
    counts = {
        "fifo_batch_available_count": int(decisions.fifo_batch_available.sum()),
        "cross_barrier_batch_available_count": int(
            decisions.cross_barrier_batch_available.sum()),
        "no_batch_available_count": int(decisions.no_batch_available.sum()),
        "type_count_sufficient_count": int(decisions.type_count_sufficient.sum()),
    }
    return {
        **metadata, "local_decision_count": total, **counts,
        "fifo_batch_available_ratio": counts["fifo_batch_available_count"] / max(total, 1),
        "cross_barrier_batch_available_ratio": (
            counts["cross_barrier_batch_available_count"] / max(total, 1)),
        "CROSS_BARRIER_OPPORTUNITY_RATE": (
            counts["cross_barrier_batch_available_count"] / max(total, 1)),
        "no_batch_available_ratio": counts["no_batch_available_count"] / max(total, 1),
        "type_count_sufficient_rate": counts["type_count_sufficient_count"] / max(total, 1),
        "completed_measurement_tasks": completed,
    }


def _queue_row(decisions: pd.DataFrame, metadata: dict) -> dict:
    values = decisions.queue_length.to_numpy(float)
    return {
        **metadata,
        "local_decision_count": len(values),
        "mean_queue_length": float(values.mean()),
        "p50_queue_length": float(np.percentile(values, 50)),
        "p95_queue_length": float(np.percentile(values, 95)),
        "p99_queue_length": float(np.percentile(values, 99)),
        "max_queue_length": int(values.max()),
    }


def _node_rows(decisions: pd.DataFrame, nodes: pd.DataFrame, metadata: dict) -> list[dict]:
    rows = []
    indexed = nodes.set_index("node_id")
    for node_id, group in decisions.groupby("node_id", sort=False):
        node = indexed.loc[node_id]
        rows.append({
            **metadata, "node_id": node_id, "center_id": group.center_id.iloc[0],
            "gpu_type": group.gpu_type.iloc[0],
            "assignments": int(node.assigned_tasks), "utilization": float(node.utilization),
            "max_queue_depth": int(node.max_queue_depth),
            "local_decision_count": len(group),
            "mean_queue_length": float(group.queue_length.mean()),
            "p95_queue_length": float(np.percentile(group.queue_length, 95)),
            "max_queue_length": int(group.queue_length.max()),
            "fifo_batch_available_count": int(group.fifo_batch_available.sum()),
            "fifo_batch_available_ratio": float(group.fifo_batch_available.mean()),
            "cross_barrier_batch_available_count": int(
                group.cross_barrier_batch_available.sum()),
            "cross_barrier_batch_available_ratio": float(
                group.cross_barrier_batch_available.mean()),
            "same_type_ge4_rate": float(group.type_count_sufficient.mean()),
        })
    return rows


def _clearly_unstable_at_rate(runs: pd.DataFrame, rate: float) -> bool:
    """Operational scan stop only; final regions use the full continuous evidence."""
    current = runs[runs.arrival_rate_tasks_per_second == rate]
    if current.empty:
        return False
    by_scenario = current.groupby("scenario").agg(
        slope=("queue_growth_slope", "median"),
        growth=("measurement_queue_growth", "median"),
        end_queue=("queue_length_at_measurement_end", "median"),
        violation=("violation_rate", "mean"),
    )
    severe = ((by_scenario.slope > 0.10 * rate)
              & (by_scenario.growth > 0.50 * rate)
              & (by_scenario.violation > 0.50))
    return bool(severe.all())


def _diagnostic_regions(rate_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario, group in rate_summary.groupby("scenario", sort=False):
        group = group.sort_values("arrival_rate_tasks_per_second")
        baseline = group.iloc[0]
        base_queue = max(float(baseline.mean_queue_length_mean), 1e-12)
        base_cross = float(baseline.CROSS_BARRIER_OPPORTUNITY_RATE_mean)
        for row in group.itertuples(index=False):
            queue_multiple = float(row.mean_queue_length_mean) / base_queue
            slope_lower = float(row.queue_growth_slope_mean - row.queue_growth_slope_ci95)
            growing = (slope_lower > 0.0
                       and row.measurement_queue_growth_mean > row.mean_queue_length_mean)
            runaway_growth = (
                row.queue_growth_slope_mean > 0.0
                and row.measurement_queue_growth_mean
                > 5.0 * max(row.mean_queue_length_mean, 1.0))
            severe_performance = (row.violation_rate_mean >= 0.50
                                  and row.p99_e2e_mean >= 2.0 * max(baseline.p99_e2e_mean, 1e-12))
            unstable = bool((growing or runaway_growth) and severe_performance)
            opportunity = bool(
                row.CROSS_BARRIER_OPPORTUNITY_RATE_mean > base_cross
                and row.cross_barrier_batch_available_count_mean > 0)
            buildup = bool(queue_multiple >= 2.0 or row.p95_queue_length_mean >= 4.0)
            if unstable:
                region = "OVERLOADED_UNSTABLE"
            elif buildup and opportunity:
                region = "REORDER_RELEVANT"
            else:
                region = "LIGHT"
            rows.append({
                "scenario": scenario,
                "arrival_rate_tasks_per_second": row.arrival_rate_tasks_per_second,
                "diagnostic_region": region,
                "queue_vs_180_multiple": queue_multiple,
                "cross_barrier_opportunity_rate": row.CROSS_BARRIER_OPPORTUNITY_RATE_mean,
                "type_count_sufficient_rate": row.type_count_sufficient_rate_mean,
                "queue_growth_slope": row.queue_growth_slope_mean,
                "queue_growth_slope_ci95": row.queue_growth_slope_ci95,
                "violation_rate": row.violation_rate_mean,
            })
    return pd.DataFrame(rows)


def _representative_rates(regions: pd.DataFrame) -> list[int]:
    relevant = []
    for rate, group in regions.groupby("arrival_rate_tasks_per_second"):
        if ((group.diagnostic_region == "REORDER_RELEVANT").any()
                and not (group.diagnostic_region == "OVERLOADED_UNSTABLE").any()):
            relevant.append(int(rate))
    if len(relevant) <= 4:
        return relevant
    indices = sorted(set(int(round(value)) for value in np.linspace(0, len(relevant) - 1, 4)))
    return [relevant[index] for index in indices]


def _first_rate(frame: pd.DataFrame, condition) -> str:
    selected = frame.loc[condition(frame), "arrival_rate_tasks_per_second"]
    return "not observed" if selected.empty else f"{int(selected.min())} tasks/s"


def _markdown(frame: pd.DataFrame, columns: list[str]) -> str:
    selected = frame[columns]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in values) + " |")
    return "\n".join(lines)


def _diagnosis(rate_summary: pd.DataFrame, node_summary: pd.DataFrame,
               regions: pd.DataFrame, upper: pd.DataFrame,
               scanned_rates: list[int], extended: bool) -> tuple[str, list[int]]:
    recommended = _representative_rates(regions)
    found = bool(recommended)
    ordered = rate_summary.sort_values(["scenario", "arrival_rate_tasks_per_second"])
    buildup = _first_rate(ordered, lambda x: (x.mean_queue_length_mean >= 2.0 *
        x.groupby("scenario").mean_queue_length_mean.transform("first")) |
        (x.p95_queue_length_mean >= 4.0))
    sufficient = _first_rate(ordered, lambda x: x.type_count_sufficient_rate_mean >= 0.001)
    cross = _first_rate(ordered, lambda x: x.cross_barrier_batch_available_count_mean > 0)
    scenario_first = {}
    for scenario, group in regions.groupby("scenario"):
        selected = group[group.diagnostic_region != "LIGHT"]
        scenario_first[scenario] = ("not observed" if selected.empty
                                    else f"{int(selected.arrival_rate_tasks_per_second.min())} tasks/s")
    gpu = node_summary.groupby(["gpu_type", "arrival_rate_tasks_per_second"], as_index=False).agg(
        mean_queue_length=("mean_queue_length", "mean"),
        cross_count=("cross_barrier_batch_available_count", "sum"))
    gpu_lines = []
    for gpu_type, group in gpu.groupby("gpu_type"):
        queue_base = max(group.sort_values("arrival_rate_tasks_per_second").mean_queue_length.iloc[0], 1e-12)
        buildup_rows = group[(group.mean_queue_length >= 2.0 * queue_base) | (group.cross_count > 0)]
        value = "not observed" if buildup_rows.empty else int(buildup_rows.arrival_rate_tasks_per_second.min())
        gpu_lines.append(f"- {gpu_type}: first relative buildup/opportunity signal = `{value}`")
    first_cross_rows = regions[regions.cross_barrier_opportunity_rate > 0]
    first_unstable_rows = regions[regions.diagnostic_region == "OVERLOADED_UNSTABLE"]
    first_cross = np.inf if first_cross_rows.empty else first_cross_rows.arrival_rate_tasks_per_second.min()
    first_unstable = np.inf if first_unstable_rows.empty else first_unstable_rows.arrival_rate_tasks_per_second.min()
    only_after_collapse = bool(np.isfinite(first_cross) and first_cross >= first_unstable)
    max_upper = float(upper.potential_extra_batch_task_ratio.max()) if len(upper) else 0.0
    reason = ("a stable reorder-relevant interval was identified" if found else
              "opportunity appeared only after clear instability" if only_after_collapse else
              "even the scanned high-load range did not provide stable, material opportunity")
    trend_columns = [
        "scenario", "arrival_rate_tasks_per_second", "mean_queue_length_mean",
        "p95_queue_length_mean", "type_count_sufficient_rate_mean",
        "fifo_batch_available_ratio_mean", "CROSS_BARRIER_OPPORTUNITY_RATE_mean",
        "queue_growth_slope_mean", "violation_rate_mean", "p99_e2e_mean",
    ]
    region_columns = ["scenario", "arrival_rate_tasks_per_second", "diagnostic_region",
                      "queue_vs_180_multiple", "cross_barrier_opportunity_rate",
                      "queue_growth_slope", "violation_rate"]
    return f"""# Higher Arrival-Rate Batch Capacity / Opportunity Scan

## Verdict

- `REORDER_RELEVANT_REGION_FOUND = {found}`
- `RECOMMENDED_REORDER_RATES = {recommended}`
- Reason: {reason}.

This is a development capacity/opportunity diagnosis, not MSL or a policy comparison.
Global routing is frozen to `BatchAwareGreedyFIFO`; local authority is fixed to
`FIFO_HEAD`. PPO, Reward, Batch profiles, Batch size, SLO, workload mix, topology,
and queue-control semantics are unchanged.

## A-C. Onset rates

- First clear relative waiting-queue buildup: **{buildup}**.
- First same-type >=4 rate no longer extremely rare (0.1% diagnostic reference): **{sufficient}**.
- First observed real `CROSS_BARRIER_BATCH_AVAILABLE`: **{cross}**.

The 0.1% value is an onset description only; region selection below combines queue,
opportunity, growth, latency, and SLO trends rather than declaring success from one cutoff.

## D. Continuous rate trend

{_markdown(ordered, trend_columns)}

## E. Static versus Combined

- Static first exits LIGHT: **{scenario_first.get('static', 'not observed')}**.
- Combined first exits LIGHT: **{scenario_first.get('combined', 'not observed')}**.

## F. A100 versus T4

{chr(10).join(gpu_lines)}

No GPU type is presumed to congest first; these entries are derived from node-level traces.

## G-I. Diagnostic regions

{_markdown(regions.sort_values(['scenario', 'arrival_rate_tasks_per_second']), region_columns)}

These are diagnostic labels, not stability proofs or formal MSL claims. `OVERLOADED_UNSTABLE`
requires severe latency/SLO deterioration plus either a positive queue-growth trend whose
95% CI excludes zero or a large positive Measurement growth relative to the observed local
queue scale. `REORDER_RELEVANT` requires relative queue buildup plus observed cross-barrier
opportunity without that combined instability evidence. A recommended absolute rate is
excluded if either scenario is already classified unstable.

## J. Does opportunity appear only after collapse?

`OPPORTUNITY_ONLY_AFTER_CLEAR_INSTABILITY = {only_after_collapse}`. First observed cross-barrier
rate is `{first_cross if np.isfinite(first_cross) else 'not observed'}`; first diagnostically
unstable rate is `{first_unstable if np.isfinite(first_unstable) else 'not observed'}`.

## K. Opportunity upper bound

The largest per-run perfect-controller opportunity upper bound is **{max_upper:.4%}** of
completed measurement tasks. Values above 100% are possible because the same waiting tasks
can appear in multiple consecutive decision-state opportunities; this is deliberately a loose
decision-state opportunity bound, not an independently packable or physically realizable task
fraction, and it does not predict SLO, latency, or throughput improvement.

## L. Recommended FIFO-vs-Reorder rates

`{recommended}` spans at most four observed, non-unstable reorder-relevant rates from onset
through the upper edge of the candidate interval. No policy comparison is run here.

## Scan extent and stop

Scanned absolute rates: `{scanned_rates}`. Extended beyond 360 tasks/s: `{extended}`.
The experiment stops here without PPO training, policy changes, MSL, or a formal sweep.
""", recommended


def run_scan(config: dict, output_dir: str | Path = "outputs/high_load_batch_opportunity_scan"):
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
        for scenario in SCENARIOS for seed in ENVIRONMENT_SEEDS}

    run_rows, queue_rows, opportunity_rows, node_rows = [], [], [], []
    decision_frames, sample_frames = [], []
    scanned_rates: list[int] = []
    rates = list(COARSE_RATES)
    extended = False
    rate_index = 0
    while rate_index < len(rates):
        rate = rates[rate_index]; rate_index += 1; scanned_rates.append(rate)
        workloads = {seed: generate_workload_trace(
            rate, duration, eval_config["workload"]["task_mix"],
            eval_config["workload"]["slo_s"], seed) for seed in ENVIRONMENT_SEEDS}
        for scenario in SCENARIOS:
            for seed in ENVIRONMENT_SEEDS:
                metadata = {"scenario": scenario,
                            "arrival_rate_tasks_per_second": rate,
                            "environment_seed": seed,
                            "policy": "batch_aware_greedy_fifo",
                            "queue_control_mode": "fifo"}
                network, compute = dynamics[(scenario, seed)]
                simulator = QueueSamplingOpportunitySimulator(
                    eval_config, workloads[seed], BatchAwareGreedyFIFO(), network, compute,
                    queue_control_mode="fifo", sample_interval_s=SAMPLE_INTERVAL_S)
                result = simulator.run(rate, None, 180.0, scenario)
                decisions = pd.DataFrame(simulator.audit_rows)
                decisions = decisions[decisions.measurement_relevant].copy()
                for key, value in reversed(list(metadata.items())):
                    decisions.insert(0, key, value)
                samples = pd.DataFrame(simulator.queue_samples)
                for key, value in reversed(list(metadata.items())):
                    samples.insert(0, key, value)
                growth = _queue_growth(samples)
                run_rows.append({**result.summary, **metadata, **growth})
                queue_rows.append({**_queue_row(decisions, metadata),
                                   "max_queue_depth": int(result.summary["max_queue_depth"])})
                opportunity_rows.append(_opportunity_row(
                    decisions, metadata, len(result.tasks)))
                node_rows.extend(_node_rows(decisions, result.nodes, metadata))
                decision_frames.append(decisions); sample_frames.append(samples)
        runs_so_far = pd.DataFrame(run_rows)
        print(f"High-load opportunity scan rate={rate} complete", flush=True)
        if rate == 360 and not _clearly_unstable_at_rate(runs_so_far, rate):
            rates.extend(EXTENDED_RATES); extended = True
        if rate >= 360 and _clearly_unstable_at_rate(runs_so_far, rate):
            break

    runs = pd.DataFrame(run_rows)
    queue = pd.DataFrame(queue_rows)
    opportunity = pd.DataFrame(opportunity_rows)
    nodes = pd.DataFrame(node_rows)
    decisions = pd.concat(decision_frames, ignore_index=True)
    samples = pd.concat(sample_frames, ignore_index=True)
    rate_metrics = [
        "throughput", "slo_goodput", "violation_rate", "mean_e2e", "p95_e2e",
        "p99_e2e", "mean_queue_wait", "mean_utilization", "max_queue_depth",
        "drain_time", "mean_queue_length", "p50_queue_length", "p95_queue_length",
        "p99_queue_length", "max_queue_length", "fifo_batch_available_ratio",
        "CROSS_BARRIER_OPPORTUNITY_RATE", "cross_barrier_batch_available_count",
        "type_count_sufficient_rate", "queue_length_at_measurement_start",
        "queue_length_at_measurement_midpoint", "queue_length_at_measurement_end",
        "measurement_queue_growth", "queue_growth_slope",
    ]
    combined_runs = runs.merge(
        queue.drop(columns=["policy", "queue_control_mode", "max_queue_depth"]),
        on=["scenario", "arrival_rate_tasks_per_second", "environment_seed"])
    combined_runs = combined_runs.merge(
        opportunity.drop(columns=["policy", "queue_control_mode", "completed_measurement_tasks"]),
        on=["scenario", "arrival_rate_tasks_per_second", "environment_seed"])
    rate_summary = _mean_ci(
        combined_runs, ["scenario", "arrival_rate_tasks_per_second"], rate_metrics)
    queue_distribution = _scan_distribution(
        decisions, "queue_length", QUEUE_BINS, queue_length_bin)
    type_frames = []
    for task_type, column in (("resnet", "waiting_resnet_count"),
                              ("bert", "waiting_bert_count")):
        frame = _scan_distribution(decisions, column, TYPE_BINS, type_count_bin)
        frame.insert(3, "task_type", task_type); type_frames.append(frame)
    task_type_waiting = pd.concat(type_frames, ignore_index=True)
    upper = opportunity[["scenario", "arrival_rate_tasks_per_second", "environment_seed",
                         "completed_measurement_tasks",
                         "cross_barrier_batch_available_count"]].copy()
    upper["maximum_possible_extra_reorder_batches"] = upper.cross_barrier_batch_available_count
    upper["maximum_possible_extra_batched_tasks"] = 4 * upper.maximum_possible_extra_reorder_batches
    upper["potential_extra_batch_task_ratio"] = (
        upper.maximum_possible_extra_batched_tasks
        / upper.completed_measurement_tasks.clip(lower=1))
    regions = _diagnostic_regions(rate_summary)
    diagnosis, recommended = _diagnosis(
        rate_summary, nodes, regions, upper, scanned_rates, extended)
    regions["recommended_for_fifo_vs_reorder"] = regions[
        "arrival_rate_tasks_per_second"].isin(recommended)

    rate_summary.to_csv(output / "rate_summary.csv", index=False)
    queue.to_csv(output / "queue_summary.csv", index=False)
    queue_distribution.to_csv(output / "queue_distribution.csv", index=False)
    opportunity.to_csv(output / "opportunity_summary.csv", index=False)
    nodes.to_csv(output / "node_summary.csv", index=False)
    task_type_waiting.to_csv(output / "task_type_waiting_summary.csv", index=False)
    runs[["scenario", "arrival_rate_tasks_per_second", "environment_seed",
          "queue_length_at_measurement_start", "queue_length_at_measurement_midpoint",
          "queue_length_at_measurement_end", "measurement_queue_growth",
          "queue_growth_slope", "queue_sample_count"]].to_csv(
              output / "queue_growth_summary.csv", index=False)
    upper.to_csv(output / "opportunity_upper_bound.csv", index=False)
    regions.to_csv(output / "candidate_region.csv", index=False)
    decisions.to_csv(output / "local_decision_audit.csv.gz", index=False, compression="gzip")
    samples.to_csv(output / "measurement_queue_samples.csv.gz", index=False, compression="gzip")
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "scenarios": SCENARIOS, "arrival_rates": scanned_rates,
        "development_seeds": list(ENVIRONMENT_SEEDS), "paired_crn": True,
        "global_policy": "BatchAwareGreedyFIFO", "local_action": "FIFO_HEAD",
        "sample_interval_s": SAMPLE_INTERVAL_S, "extended_beyond_360": extended,
        "ppo_trained": False, "reward_modified": False,
        "queue_reorder_simulator_modified": False, "msl_run": False,
    }, indent=2), encoding="utf-8")
    return rate_summary, regions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/high_load_batch_opportunity_scan")
    args = parser.parse_args()
    run_scan(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
