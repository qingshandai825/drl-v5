from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.experiments.reorder_mechanism_diagnosis import (
    ENVIRONMENT_SEEDS, LOAD_RATIOS, SCENARIOS, VARIANTS,
)
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.greedy import GreedyPolicy
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.workload.trace import generate_workload_trace


QUEUE_BINS = ("1", "2", "3", "4", "5-7", "8-15", "16-31", ">=32")
TYPE_BINS = ("0", "1", "2", "3", "4", "5-7", "8+")


def classify_local_queue(tasks, batch_size: int = 4) -> dict:
    counts = Counter(task.task_type for task in tasks)
    fifo = (len(tasks) >= batch_size
            and len({task.task_type for task in tasks[:batch_size]}) == 1)
    resnet = counts["resnet"] >= batch_size
    bert = counts["bert"] >= batch_size
    cross = not fifo and (resnet or bert)
    return {
        "state_class": ("FIFO_BATCH_AVAILABLE" if fifo else
                        "CROSS_BARRIER_BATCH_AVAILABLE" if cross else
                        "NO_BATCH_AVAILABLE"),
        "fifo_batch_available": fifo,
        "cross_barrier_batch_available": cross,
        "no_batch_available": not fifo and not cross,
        "both_reorder_types_available": cross and resnet and bert,
        "type_count_sufficient": resnet or bert,
        "waiting_resnet_count": int(counts["resnet"]),
        "waiting_bert_count": int(counts["bert"]),
    }


def queue_length_bin(value: int) -> str:
    if value <= 4:
        return str(value)
    if value <= 7:
        return "5-7"
    if value <= 15:
        return "8-15"
    if value <= 31:
        return "16-31"
    return ">=32"


def type_count_bin(value: int) -> str:
    if value <= 4:
        return str(value)
    if value <= 7:
        return "5-7"
    return "8+"


class OpportunityAuditSimulator(QueueControlSimulator):
    """Read-only instrumentation around the frozen local execution interface."""

    def __init__(self, *args, heuristic: SafeBatchReorderHeuristic | None = None,
                 **kwargs):
        self.heuristic = heuristic
        self.audit_rows: list[dict] = []
        super().__init__(*args, local_controller=None, **kwargs)

    def _controller_action(self, node_index: int) -> LocalBatchAction:
        if self.queue_control_mode == "fifo" or self.heuristic is None:
            return LocalBatchAction.FIFO_HEAD
        return self.heuristic.select_action(self, node_index)

    def select_execution_unit(self, node_index: int, action=None):
        node = self.nodes[node_index]
        before = list(node.queue)
        if not before or node.busy:
            return super().select_execution_unit(node_index, action)
        classification = classify_local_queue(before, self.max_batch_size)
        observation = self.local_observation(node_index)
        mask = self.local_action_mask(node_index).copy()
        heuristic_before = len(self.heuristic.decision_trace) if self.heuristic else 0
        execution = super().select_execution_unit(node_index, action)
        selected_action = self.local_decision_trace[-1]["action"]
        heuristic_decision = None
        if self.heuristic and len(self.heuristic.decision_trace) > heuristic_before:
            heuristic_decision = self.heuristic.decision_trace[-1]
        reason = "NOT_APPLICABLE"
        detail = ""
        if classification["cross_barrier_batch_available"] and selected_action == "FIFO_HEAD":
            expected_actions = []
            if classification["waiting_resnet_count"] >= self.max_batch_size:
                expected_actions.append(LocalBatchAction.RESNET_BATCH)
            if classification["waiting_bert_count"] >= self.max_batch_size:
                expected_actions.append(LocalBatchAction.BERT_BATCH)
            if any(not mask[candidate] for candidate in expected_actions):
                reason = "BATCH_ACTION_MASK_INVALID"
                detail = "waiting count sufficient but corresponding mask was false"
            elif heuristic_decision is not None:
                candidates = heuristic_decision["candidates"]
                if candidates and all(row["immediate_deadline_risk"] for row in candidates):
                    reason = "BYPASS_DEADLINE_RISK"
                    detail = ";".join(
                        f"{row['task_type']}:min_slack={row['minimum_bypassed_slack']}:"
                        f"service={row['batch_service_time']}" for row in candidates)
                else:
                    reason = "OTHER"
                    detail = "valid safe Batch existed but heuristic returned FIFO_HEAD"
            else:
                reason = "FIXED_FIFO_AUTHORITY"
                detail = "baseline queue-control mode exposes FIFO_HEAD only"
        task_details = [{
            "task_id": task.task_id, "task_type": task.task_type,
            "queue_enter_time": task.queue_enter_time,
            "original_fifo_sequence_number": task.original_fifo_sequence_number,
            "current_slack": float(task.arrival_time + task.slo_s - self.env.now),
        } for task in before]
        self.audit_rows.append({
            "time": float(self.env.now), "node_id": node.node_id,
            "center_id": node.center_id, "gpu_type": node.gpu_type,
            "queue_length": len(before),
            "queue_type_sequence": " ".join(
                "R" if task.task_type == "resnet" else "B" for task in before),
            "task_ids": " ".join(task.task_id for task in before),
            "task_details": json.dumps(task_details, separators=(",", ":")),
            **classification,
            "fifo_head_type": observation["fifo_head_type"],
            "oldest_resnet_wait": observation["oldest_resnet_wait"],
            "oldest_bert_wait": observation["oldest_bert_wait"],
            "minimum_resnet_slack": observation["minimum_resnet_slack"],
            "minimum_bert_slack": observation["minimum_bert_slack"],
            "resnet_batch_valid": bool(mask[LocalBatchAction.RESNET_BATCH]),
            "bert_batch_valid": bool(mask[LocalBatchAction.BERT_BATCH]),
            "action_mask": json.dumps(mask.tolist()),
            "selected_action": selected_action,
            "reorder_rejection_reason": reason,
            "reorder_rejection_detail": detail,
            "execution_unit": " ".join(task.task_id for task in execution),
            "queue_after": " ".join(task.task_id for task in node.queue),
            "measurement_relevant": any(task.measurement_eligible for task in execution),
        })
        return execution


def _policy_and_simulator(config, variant, workload, network, compute):
    if variant == "original_greedy_fifo":
        policy, mode, heuristic = GreedyPolicy(), "fifo", None
    elif variant == "batch_aware_greedy_fifo":
        policy, mode, heuristic = BatchAwareGreedyFIFO(), "fifo", None
    else:
        policy, mode = BatchAwareGreedyFIFO(), "batch_reorder"
        heuristic = SafeBatchReorderHeuristic()
    return OpportunityAuditSimulator(
        config, workload, policy, network, compute,
        queue_control_mode=mode, heuristic=heuristic)


def _aggregate_opportunities(decisions: pd.DataFrame) -> pd.DataFrame:
    groups = ["policy", "scenario", "load_ratio", "environment_seed"]
    rows = []
    for keys, group in decisions.groupby(groups, sort=False):
        total = len(group)
        row = dict(zip(groups, keys))
        row.update({
            "local_decision_count": total,
            "mean_queue_length": float(group.queue_length.mean()),
            "p95_queue_length": float(np.percentile(group.queue_length, 95)),
            "max_queue_length": int(group.queue_length.max()),
            "fifo_batch_available_count": int(group.fifo_batch_available.sum()),
            "cross_barrier_batch_available_count": int(
                group.cross_barrier_batch_available.sum()),
            "no_batch_available_count": int(group.no_batch_available.sum()),
            "both_reorder_types_available_count": int(
                group.both_reorder_types_available.sum()),
            "type_count_sufficient_count": int(group.type_count_sufficient.sum()),
            "completed_measurement_tasks": int(group.completed_measurement_tasks.iloc[0]),
        })
        for name in ("fifo_batch_available", "cross_barrier_batch_available",
                     "no_batch_available", "type_count_sufficient"):
            row[f"{name}_ratio"] = float(group[name].mean())
        row["CROSS_BARRIER_OPPORTUNITY_RATE"] = row[
            "cross_barrier_batch_available_ratio"]
        rows.append(row)
    return pd.DataFrame(rows)


def _distribution(decisions: pd.DataFrame, value_column: str, bins, bin_fn,
                  extra_groups=None) -> pd.DataFrame:
    groups = ["policy", "scenario", "load_ratio"] + list(extra_groups or [])
    frame = decisions.copy()
    frame["bucket"] = frame[value_column].map(bin_fn)
    counts = frame.groupby(groups + ["bucket"]).size().rename("count").reset_index()
    totals = frame.groupby(groups).size().rename("total").reset_index()
    full_index = pd.MultiIndex.from_product(
        [frame[column].drop_duplicates() for column in groups] + [list(bins)],
        names=groups + ["bucket"])
    # Only retain combinations that exist in the observed group space.
    expanded = counts.set_index(groups + ["bucket"]).reindex(full_index, fill_value=0).reset_index()
    expanded = expanded.merge(totals, on=groups, how="inner")
    expanded["ratio"] = expanded["count"] / expanded["total"]
    return expanded


def _node_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = ["policy", "scenario", "load_ratio", "node_id", "center_id", "gpu_type"]
    for keys, group in decisions.groupby(groups, sort=False):
        rows.append({**dict(zip(groups, keys)), "local_decision_count": len(group),
                     "mean_queue_length": float(group.queue_length.mean()),
                     "p95_queue_length": float(np.percentile(group.queue_length, 95)),
                     "max_queue_length": int(group.queue_length.max()),
                     "fifo_batch_available_ratio": float(group.fifo_batch_available.mean()),
                     "cross_barrier_batch_available_ratio": float(
                         group.cross_barrier_batch_available.mean()),
                     "no_batch_available_ratio": float(group.no_batch_available.mean())})
    return pd.DataFrame(rows)


def _reorder_summary(decisions: pd.DataFrame):
    reorder = decisions[decisions.policy == "batch_aware_greedy_reorder"]
    cross = reorder[reorder.cross_barrier_batch_available]
    groups = ["scenario", "load_ratio", "environment_seed"]
    rows, rejection_rows = [], []
    for keys, group in cross.groupby(groups, sort=False):
        selected = group.selected_action != "FIFO_HEAD"
        rows.append({**dict(zip(groups, keys)),
                     "cross_barrier_opportunity_count": len(group),
                     "cross_barrier_reorder_selected_count": int(selected.sum()),
                     "cross_barrier_fifo_selected_count": int((~selected).sum()),
                     "reorder_selection_rate": float(selected.mean())})
        rejected = group[~selected]
        for reason, reason_group in rejected.groupby("reorder_rejection_reason"):
            rejection_rows.append({**dict(zip(groups, keys)), "reason": reason,
                                   "count": len(reason_group),
                                   "ratio_within_rejected": len(reason_group) / max(len(rejected), 1),
                                   "detail_examples": " | ".join(
                                       reason_group.reorder_rejection_detail.drop_duplicates().head(3))})
    reorder_columns = [
        "scenario", "load_ratio", "environment_seed",
        "cross_barrier_opportunity_count",
        "cross_barrier_reorder_selected_count",
        "cross_barrier_fifo_selected_count", "reorder_selection_rate",
    ]
    rejection_columns = [
        "scenario", "load_ratio", "environment_seed", "reason", "count",
        "ratio_within_rejected", "detail_examples",
    ]
    return (pd.DataFrame(rows, columns=reorder_columns),
            pd.DataFrame(rejection_rows, columns=rejection_columns))


def _upper_bound(summary: pd.DataFrame) -> pd.DataFrame:
    frame = summary.copy()
    frame["maximum_possible_extra_reorder_batches"] = frame[
        "cross_barrier_batch_available_count"]
    frame["maximum_possible_extra_batched_tasks"] = 4 * frame[
        "maximum_possible_extra_reorder_batches"]
    frame["potential_extra_batch_task_ratio"] = (
        frame.maximum_possible_extra_batched_tasks
        / frame.completed_measurement_tasks.clip(lower=1))
    return frame[["policy", "scenario", "load_ratio", "environment_seed",
                  "completed_measurement_tasks",
                  "maximum_possible_extra_reorder_batches",
                  "maximum_possible_extra_batched_tasks",
                  "potential_extra_batch_task_ratio"]]


def _markdown(frame: pd.DataFrame, columns=None) -> str:
    selected = frame if columns is None else frame[columns]
    if selected.empty:
        return "(empty)"
    names = list(selected.columns)
    lines = ["| " + " | ".join(names) + " |",
             "| " + " | ".join(["---"] * len(names)) + " |"]
    for row in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value)
            else str(value) for value in row) + " |")
    return "\n".join(lines)


def _diagnosis(opportunity, queue_dist, node, reorder, rejection, upper):
    target = opportunity[opportunity.policy == "batch_aware_greedy_reorder"]
    total_decisions = int(target.local_decision_count.sum())
    mean_queue = float(np.average(target.mean_queue_length,
                                  weights=target.local_decision_count))
    cross_rate = float(target.cross_barrier_batch_available_count.sum()
                       / max(total_decisions, 1))
    fifo_rate = float(target.fifo_batch_available_count.sum() / max(total_decisions, 1))
    sufficient_rate = float(target.type_count_sufficient_count.sum() / max(total_decisions, 1))
    qtarget = queue_dist[queue_dist.policy == "batch_aware_greedy_reorder"]
    short_ratio = float(qtarget[qtarget.bucket.isin(["1", "2", "3"])]["count"].sum()
                        / max(qtarget["count"].sum(), 1))
    dominant = qtarget.groupby("bucket")["count"].sum().idxmax()
    reorder_count = int(reorder.cross_barrier_opportunity_count.sum()) if len(reorder) else 0
    reorder_selected = int(reorder.cross_barrier_reorder_selected_count.sum()) if len(reorder) else 0
    selection_rate = reorder_selected / max(reorder_count, 1)
    risk_count = int(rejection.loc[rejection.reason == "BYPASS_DEADLINE_RISK", "count"].sum()) if len(rejection) else 0
    rejected_count = int(rejection["count"].sum()) if len(rejection) else 0
    risk_ratio = risk_count / max(rejected_count, 1)
    potential = float(upper[upper.policy == "batch_aware_greedy_reorder"].
                      potential_extra_batch_task_ratio.mean())
    if cross_rate < 0.01 and short_ratio >= 0.80:
        limitation = "OPPORTUNITY_SCARCITY"
    elif cross_rate >= 0.01 and selection_rate < 0.20 and risk_ratio >= 0.80:
        limitation = "HEURISTIC_TOO_CONSERVATIVE"
    elif cross_rate >= 0.01 and selection_rate >= 0.20:
        limitation = "OPPORTUNITY_EXISTS_BUT_NO_VALUE"
    else:
        limitation = "MIXED"
    signal = bool(cross_rate >= 0.01 and potential >= 0.01)
    top_nodes = node[node.policy == "batch_aware_greedy_reorder"].groupby(
        ["node_id", "gpu_type"], as_index=False).apply(
            lambda group: pd.Series({
                "cross_opportunities": float((group.cross_barrier_batch_available_ratio
                                               * group.local_decision_count).sum()),
                "decisions": int(group.local_decision_count.sum())})).reset_index(drop=True)
    top_nodes["cross_rate"] = top_nodes.cross_opportunities / top_nodes.decisions.clip(lower=1)
    top_nodes = top_nodes.sort_values("cross_opportunities", ascending=False)
    load_trend = target.groupby("load_ratio", as_index=False).agg(
        decisions=("local_decision_count", "sum"),
        cross_count=("cross_barrier_batch_available_count", "sum"),
        sufficient_count=("type_count_sufficient_count", "sum"))
    for index, row in load_trend.iterrows():
        group = target[target.load_ratio == row.load_ratio]
        load_trend.loc[index, "mean_queue_length"] = np.average(
            group.mean_queue_length, weights=group.local_decision_count)
        load_trend.loc[index, "mean_seed_p95_queue_length"] = np.average(
            group.p95_queue_length, weights=group.local_decision_count)
    load_trend["cross_rate"] = load_trend.cross_count / load_trend.decisions
    load_trend["type_count_sufficient_rate"] = load_trend.sufficient_count / load_trend.decisions
    recommendation = (
        "Run a higher arrival-rate Batch capacity/opportunity scan before any RL training."
        if limitation == "OPPORTUNITY_SCARCITY" else
        "Keep RL paused and analyze the local bypass-risk trade-off."
        if limitation == "HEURISTIC_TOO_CONSERVATIVE" else
        "Audit Batch saving strength and SLO value without changing mechanisms in this round."
        if limitation == "OPPORTUNITY_EXISTS_BUT_NO_VALUE" else
        "Collect more targeted opportunity evidence before choosing the next mechanism.")
    return f"""# Reorder Opportunity Audit

## Verdict

- `PRIMARY_LIMITATION = {limitation}`
- `REORDER_SIGNAL_SUFFICIENT_FOR_RL = {signal}`

This audit is read-only instrumentation over real simulation decisions. PPO, Reward,
routing, Greedy, SafeBatchReorderHeuristic, queue-control semantics, profiles, workload,
topology, and SLO are unchanged. No MSL or formal sweep was run.

## A-C. Queue length and same-type availability

For BatchAwareGreedy + SafeBatchReorder, the weighted mean queue length is
{mean_queue:.4f}. The dominant queue-length bucket is `{dominant}`; queues of length
1-3 account for {short_ratio:.4%} of local decisions. A waiting type count >=4 appears
in {sufficient_rate:.4%} of decisions.

## D-E. FIFO versus true cross-barrier opportunity

FIFO_BATCH_AVAILABLE rate = {fifo_rate:.4%}. CROSS_BARRIER_OPPORTUNITY_RATE =
{cross_rate:.4%}. This distinguishes an already batchable FIFO prefix from an additional
opportunity created only by restricted reorder.

## F. Primary cause of missing reorder value

The declared limitation is **{limitation}**, using preregistered diagnostic cutoffs:
cross-barrier <1% plus at least 80% queue length 1-3 means scarcity; >=1% opportunity,
<20% selection, and >=80% deadline-risk rejection means conservative heuristic.

## G-H. Heuristic use and rejection reasons

Across {reorder_count} real cross-barrier states, SafeBatchReorderHeuristic selected a
reorder action {reorder_selected} times ({selection_rate:.4%}). Among rejected cases,
the BYPASS_DEADLINE_RISK share is {risk_ratio:.4%}. `OTHER` rows, if any, retain concrete
details in `reorder_rejection_summary.csv`.
The real-case count is {reorder_count}; when it is zero, `cross_barrier_examples.csv`
contains the complete trace schema but no artificial examples.

{_markdown(rejection)}

## I. Node concentration

{_markdown(top_nodes)}

This table directly shows whether opportunities concentrate on T4 nodes rather than
assuming that slower GPUs are responsible.

## J. Load trend

{_markdown(load_trend, ["load_ratio", "decisions", "mean_queue_length",
                        "mean_seed_p95_queue_length", "cross_rate", "type_count_sufficient_rate"])}

## K. Perfect-controller opportunity upper bound

The mean decision-state upper bound on extra Batch-task ratio is {potential:.4%}. It is
an opportunity count only, not a prediction of latency, SLO, throughput, or independently
packable counterfactual batches.

## Recommendation

{recommendation}

The audit stops here and does not implement the recommendation automatically.
"""


def run_audit(config: dict, output_dir: str | Path = "outputs/reorder_opportunity_audit"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    eval_config = clone_config(config)
    eval_config["batch"]["enabled"] = True
    eval_config["batch"]["max_batch_size"] = 4
    eval_config["batch"]["starvation_threshold_s"] = 0.100
    eval_config["experiment"]["warmup_s"] = 5.0
    eval_config["experiment"]["measurement_s"] = 20.0
    reference = 180.0
    duration = 25.0
    windows = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
    workloads = {(ratio, seed): generate_workload_trace(
        reference * ratio, duration, eval_config["workload"]["task_mix"],
        eval_config["workload"]["slo_s"], seed)
        for ratio in LOAD_RATIOS for seed in ENVIRONMENT_SEEDS}
    dynamics = {(scenario, seed): build_scenario(
        eval_config, scenario, seed + 200000, windows)[:2]
        for scenario in SCENARIOS for seed in ENVIRONMENT_SEEDS}
    all_decisions = []
    for scenario in SCENARIOS:
        for ratio in LOAD_RATIOS:
            for seed in ENVIRONMENT_SEEDS:
                workload = workloads[(ratio, seed)]
                network, compute = dynamics[(scenario, seed)]
                for variant in VARIANTS:
                    simulator = _policy_and_simulator(
                        eval_config, variant, workload, network, compute)
                    result = simulator.run(reference * ratio, ratio, reference, scenario)
                    frame = pd.DataFrame(simulator.audit_rows)
                    frame = frame[frame.measurement_relevant].copy()
                    frame.insert(0, "completed_measurement_tasks", len(result.tasks))
                    frame.insert(0, "environment_seed", seed)
                    frame.insert(0, "load_ratio", ratio)
                    frame.insert(0, "scenario", scenario)
                    frame.insert(0, "policy", variant)
                    all_decisions.append(frame)
            print(f"Opportunity audit {scenario} load={ratio:.1f} complete", flush=True)
    decisions = pd.concat(all_decisions, ignore_index=True)
    opportunity = _aggregate_opportunities(decisions)
    queue_dist = _distribution(decisions, "queue_length", QUEUE_BINS, queue_length_bin)
    type_frames = []
    for task_type, column in (("resnet", "waiting_resnet_count"),
                              ("bert", "waiting_bert_count")):
        frame = _distribution(decisions, column, TYPE_BINS, type_count_bin)
        frame.insert(3, "task_type", task_type)
        type_frames.append(frame)
    type_dist = pd.concat(type_frames, ignore_index=True)
    node = _node_summary(decisions)
    reorder, rejection = _reorder_summary(decisions)
    examples = decisions[
        (decisions.policy == "batch_aware_greedy_reorder")
        & decisions.cross_barrier_batch_available].head(50).copy()
    upper = _upper_bound(opportunity)
    opportunity.to_csv(output / "opportunity_summary.csv", index=False)
    queue_dist.to_csv(output / "queue_length_distribution.csv", index=False)
    type_dist.to_csv(output / "type_count_distribution.csv", index=False)
    node.to_csv(output / "node_opportunity_summary.csv", index=False)
    reorder.to_csv(output / "reorder_decision_summary.csv", index=False)
    rejection.to_csv(output / "reorder_rejection_summary.csv", index=False)
    examples.to_csv(output / "cross_barrier_examples.csv", index=False)
    upper.to_csv(output / "opportunity_upper_bound.csv", index=False)
    decisions.to_csv(output / "local_decision_audit.csv.gz", index=False,
                     compression="gzip")
    (output / "diagnosis.md").write_text(
        _diagnosis(opportunity, queue_dist, node, reorder, rejection, upper),
        encoding="utf-8")
    return opportunity, reorder, upper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/reorder_opportunity_audit")
    args = parser.parse_args()
    run_audit(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
