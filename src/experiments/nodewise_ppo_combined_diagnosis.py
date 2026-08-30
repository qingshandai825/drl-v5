from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.ppo_dynamic_diagnosis import (
    _aggregate, _assignment_ratios, _markdown_table, _phase,
)
from src.experiments.ppo_nodewise_dynamic import RecordingNodeWisePPOPolicy
from src.experiments.ppo_stochastic_diagnosis import UniformRandomPolicy
from src.experiments.scenarios import build_scenario
from src.policies.greedy import GreedyPolicy
from src.policies.least_queue import LeastQueuePolicy
from src.policies.round_robin import RoundRobinPolicy
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, generate_workload_trace, write_workload_trace


METRICS = [
    "violation_rate", "slo_goodput", "mean_e2e", "p95_e2e", "p99_e2e",
    "mean_queue_wait", "throughput", "mean_utilization", "max_queue_depth",
    "top1_assignment_ratio", "top2_assignment_ratio", "policy_entropy",
]


class CombinedRecordingPPOPolicy(RecordingNodeWisePPOPolicy):
    def select_node(self, task, simulator) -> int:
        action = super().select_node(task, simulator)
        observation = simulator.observe(task)
        self.decisions[-1].update({
            f"backlog_N{index + 1}": float(node["committed_backlog"])
            for index, node in enumerate(observation["nodes"])
        })
        return action


def _affected_metadata(network: list[dict], compute: list[dict]) -> dict:
    network_changed = [row for row in network if float(row["time"]) > 0]
    compute_changed = [row for row in compute if float(row["time"]) > 0]
    affected_center = max(
        network_changed, key=lambda row: float(row["network_delay_s"]))["center_id"]
    affected_nodes = sorted({
        str(row["node_id"]) for row in compute_changed
        if float(row["slowdown_factor"]) > 1.0
    })
    network_window = {
        "start": min(float(row["time"]) for row in network_changed),
        "end": max(float(row["time"]) for row in network_changed),
    }
    compute_window = {
        "start": min(float(row["time"]) for row in compute_changed),
        "end": max(float(row["time"]) for row in compute_changed),
    }
    overlap = {
        "start": max(network_window["start"], compute_window["start"]),
        "end": min(network_window["end"], compute_window["end"]),
    }
    return {
        "affected_center": str(affected_center),
        "affected_nodes": affected_nodes,
        "network_window": network_window, "compute_window": compute_window,
        "overlap_window": overlap if overlap["start"] < overlap["end"] else None,
    }


def _combined_behavior(decisions: pd.DataFrame, metadata: dict,
                       config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    center_nodes = {
        str(center["center_id"]): [str(node["node_id"]) for node in center["nodes"]]
        for center in config["topology"]["centers"]
    }
    rows = []
    targets = [
        ("network_center", metadata["affected_center"],
         center_nodes[metadata["affected_center"]], metadata["network_window"])
    ]
    targets.extend(
        ("compute_node", node, [node], metadata["compute_window"])
        for node in metadata["affected_nodes"])
    frame = decisions[decisions.measurement_eligible.astype(bool)].copy()
    for (ratio, seed), seed_frame in frame.groupby(["load_ratio", "sampling_seed"]):
        for target_type, target, nodes, window in targets:
            phases = _phase(seed_frame.simulation_time.astype(float), window)
            for phase in ("before", "during", "after"):
                selected = seed_frame[phases == phase]
                rows.append({
                    "load_ratio": float(ratio), "sampling_seed": int(seed),
                    "target_type": target_type, "target": target, "phase": phase,
                    "mean_action_probability": float(
                        selected[[f"p_{node}" for node in nodes]].sum(axis=1).mean()),
                    "assignment_ratio": float(selected.selected_node.isin(nodes).mean()),
                    "mean_committed_backlog": float(
                        selected[[f"backlog_{node}" for node in nodes]].sum(axis=1).mean()),
                    "decisions": len(selected),
                })
    cases = pd.DataFrame(rows)
    summary = _aggregate(
        cases, ["load_ratio", "target_type", "target", "phase"],
        ["mean_action_probability", "assignment_ratio", "mean_committed_backlog"])
    overlap_rows = []
    overlap = metadata["overlap_window"]
    if overlap:
        for (ratio, seed), seed_frame in frame.groupby(["load_ratio", "sampling_seed"]):
            selected = seed_frame[
                (seed_frame.simulation_time >= overlap["start"])
                & (seed_frame.simulation_time < overlap["end"])]
            for target_type, target, nodes, _ in targets:
                overlap_rows.append({
                    "load_ratio": float(ratio), "sampling_seed": int(seed),
                    "target_type": target_type, "target": target,
                    "phase": "overlap",
                    "mean_action_probability": float(
                        selected[[f"p_{node}" for node in nodes]].sum(axis=1).mean()),
                    "assignment_ratio": float(selected.selected_node.isin(nodes).mean()),
                    "mean_committed_backlog": float(
                        selected[[f"backlog_{node}" for node in nodes]].sum(axis=1).mean()),
                    "decisions": len(selected),
                })
    overlap_frame = pd.DataFrame(overlap_rows)
    return cases, summary, overlap_frame


def run_combined_diagnosis(
    config: dict, output_dir: str | Path = "outputs/nodewise_ppo_combined_diagnosis"
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = config["experiment"]["nodewise_ppo_combined_diagnosis"]
    minimal = config["experiment"]["ppo_minimal"]
    checkpoint = Path("outputs/ppo_nodewise_dynamic/ppo_nodewise_dynamic.pt")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Existing node-wise PPO checkpoint required: {checkpoint}")
    eval_config = clone_config(config)
    eval_config["experiment"]["warmup_s"] = float(minimal["warmup_s"])
    eval_config["experiment"]["measurement_s"] = float(minimal["measurement_s"])
    duration = float(minimal["warmup_s"]) + float(minimal["measurement_s"])
    reference = float(settings["lambda_ref_rr"])
    seeds = list(map(int, settings["policy_sampling_seeds"]))
    windows = {
        "network": list(map(float, settings["disturbance_window"])),
        "compute": list(map(float, settings["disturbance_window"])),
    }
    run_rows, node_frames, decision_frames = [], [], []
    trace_manifest, common_metadata = {}, None
    for ratio in map(float, settings["load_ratios"]):
        rate = reference * ratio
        load_name = f"load_{ratio:.1f}"
        trace_dir = output / "traces" / load_name
        trace_dir.mkdir(parents=True, exist_ok=True)
        workload = generate_workload_trace(
            rate, duration, config["workload"]["task_mix"],
            config["workload"]["slo_s"], int(settings["workload_seed"]))
        network, compute, _ = build_scenario(
            eval_config, "combined", int(settings["disturbance_seed"]), windows)
        metadata = _affected_metadata(network, compute)
        common_metadata = metadata
        write_workload_trace(workload, trace_dir / "workload_trace.csv")
        write_rows(network, trace_dir / "network_trace.csv")
        write_rows(compute, trace_dir / "compute_trace.csv")
        trace_manifest[str(ratio)] = {
            "arrival_rate": rate,
            "workload_sha256": file_sha256(trace_dir / "workload_trace.csv"),
            "network_sha256": file_sha256(trace_dir / "network_trace.csv"),
            "compute_sha256": file_sha256(trace_dir / "compute_trace.csv"),
        }
        deterministic = [
            ("rr", RoundRobinPolicy()),
            ("least_queue", LeastQueuePolicy()),
            ("greedy", GreedyPolicy()),
        ]
        policies = [(name, policy, None) for name, policy in deterministic]
        policies.extend(("uniform_random", UniformRandomPolicy(seed), seed)
                        for seed in seeds)
        for name, policy, seed in policies:
            result = Simulator(
                eval_config, workload, policy, network, compute
            ).run(rate, ratio, reference, "combined")
            top1, top2 = _assignment_ratios(result.nodes)
            run_rows.append({
                **result.summary, "policy": name, "load_ratio": ratio,
                "sampling_seed": seed, "top1_assignment_ratio": top1,
                "top2_assignment_ratio": top2, "policy_entropy": np.nan,
            })
            nodes = result.nodes.copy()
            nodes["assignment_ratio"] = (
                nodes.assigned_tasks / max(1, nodes.assigned_tasks.sum()))
            nodes.insert(0, "sampling_seed", seed)
            nodes.insert(0, "load_ratio", ratio)
            nodes.insert(0, "policy", name)
            node_frames.append(nodes)
        for seed in seeds:
            policy = CombinedRecordingPPOPolicy(eval_config, checkpoint, seed)
            result = Simulator(
                eval_config, workload, policy, network, compute
            ).run(rate, ratio, reference, "combined")
            decisions = pd.DataFrame(policy.decisions)
            measured = decisions[decisions.measurement_eligible.astype(bool)]
            top1, top2 = _assignment_ratios(result.nodes)
            run_rows.append({
                **result.summary, "policy": "ppo_nodewise", "load_ratio": ratio,
                "sampling_seed": seed, "top1_assignment_ratio": top1,
                "top2_assignment_ratio": top2,
                "policy_entropy": float(measured.policy_entropy.mean()),
            })
            nodes = result.nodes.copy()
            nodes["assignment_ratio"] = (
                nodes.assigned_tasks / max(1, nodes.assigned_tasks.sum()))
            nodes.insert(0, "sampling_seed", seed)
            nodes.insert(0, "load_ratio", ratio)
            nodes.insert(0, "policy", "ppo_nodewise")
            node_frames.append(nodes)
            decisions.insert(0, "load_ratio", ratio)
            decision_frames.append(decisions)
            print(f"Combined load={ratio:.1f} PPO seed={seed}: "
                  f"violation={result.summary['violation_rate']:.4f} "
                  f"top2={top2:.4f}", flush=True)
    runs = pd.DataFrame(run_rows)
    nodes = pd.concat(node_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    aggregate = _aggregate(runs, ["load_ratio", "policy"], METRICS)
    node_summary = _aggregate(
        nodes, ["load_ratio", "policy", "node_id"],
        ["assigned_tasks", "assignment_ratio", "utilization",
         "mean_queue_depth", "max_queue_depth"])
    behavior_cases, behavior, overlap = _combined_behavior(
        decisions, common_metadata, eval_config)
    runs.to_csv(output / "run_results.csv", index=False)
    aggregate.to_csv(output / "aggregate_summary.csv", index=False)
    nodes.to_csv(output / "node_results.csv", index=False)
    node_summary.to_csv(output / "node_assignment_summary.csv", index=False)
    decisions.to_csv(output / "ppo_action_probabilities.csv", index=False)
    behavior_cases.to_csv(output / "disturbance_behavior_by_seed.csv", index=False)
    behavior.to_csv(output / "disturbance_behavior_summary.csv", index=False)
    overlap.to_csv(output / "overlap_behavior.csv", index=False)
    return {
        "aggregate": aggregate, "behavior": behavior,
        "metadata": common_metadata, "trace_manifest": trace_manifest,
        "checkpoint": checkpoint,
    }


def _finalize(config: dict, output: Path, result: dict) -> None:
    aggregate = result["aggregate"]
    behavior = result["behavior"].set_index(
        ["load_ratio", "target_type", "target", "phase"])
    metadata = result["metadata"]
    rows, verdicts = [], []
    for ratio in map(float, config["experiment"]
                     ["nodewise_ppo_combined_diagnosis"]["load_ratios"]):
        ppo = aggregate[(aggregate.load_ratio == ratio)
                        & (aggregate.policy == "ppo_nodewise")].iloc[0]
        collapse = bool(
            ppo.top2_assignment_ratio_mean > 0.80
            and ppo.violation_rate_mean >= 0.95)
        center = metadata["affected_center"]
        cp = [float(behavior.loc[
            (ratio, "network_center", center, phase),
            "mean_action_probability_mean"])
              for phase in ("before", "during", "after")]
        node_phase = {}
        for phase in ("before", "during", "after"):
            node_phase[phase] = float(np.mean([
                behavior.loc[(ratio, "compute_node", node, phase),
                             "mean_action_probability_mean"]
                for node in metadata["affected_nodes"]
            ]))
        network_response = cp[1] < cp[0]
        compute_response = node_phase["during"] < node_phase["before"]
        recovery = cp[2] > cp[1] and node_phase["after"] > node_phase["during"]
        normal = not collapse and network_response and compute_response and recovery
        verdicts.append(normal)
        rows.append({
            "load_ratio": ratio, "arrival_rate": 180.0 * ratio,
            "collapse": collapse,
            "network_before": cp[0], "network_during": cp[1],
            "network_after": cp[2],
            "compute_before": node_phase["before"],
            "compute_during": node_phase["during"],
            "compute_after": node_phase["after"],
            "network_response": network_response,
            "compute_response": compute_response,
            "recovery": recovery, "normal": normal,
        })
    checks = pd.DataFrame(rows)
    checks.to_csv(output / "combined_response_checks.csv", index=False)
    all_normal = bool(all(verdicts))
    verdict = (
        "Combined 0.8 and 1.0 are normal - stop without adding mechanisms."
        if all_normal else
        "Combined anomaly detected - stop and report without parameter tuning.")
    selected = aggregate[aggregate.policy.isin(
        ["rr", "least_queue", "greedy", "uniform_random", "ppo_nodewise"])]
    performance_columns = [
        "load_ratio", "policy", "violation_rate_mean", "violation_rate_ci95",
        "slo_goodput_mean", "slo_goodput_ci95", "mean_e2e_mean",
        "p95_e2e_mean", "p99_e2e_mean", "mean_queue_wait_mean",
        "throughput_mean", "mean_utilization_mean", "max_queue_depth_mean",
        "top1_assignment_ratio_mean", "top2_assignment_ratio_mean",
        "policy_entropy_mean",
    ]
    gaps = []
    for ratio in checks.load_ratio:
        ppo = aggregate[(aggregate.load_ratio == ratio)
                        & (aggregate.policy == "ppo_nodewise")].iloc[0]
        for baseline in ("rr", "greedy"):
            base = aggregate[(aggregate.load_ratio == ratio)
                             & (aggregate.policy == baseline)].iloc[0]
            gaps.append({
                "load_ratio": ratio, "baseline": baseline,
                "violation_rate_gap": float(
                    ppo.violation_rate_mean - base.violation_rate_mean),
                "slo_goodput_gap": float(
                    ppo.slo_goodput_mean - base.slo_goodput_mean),
                "p99_e2e_gap": float(ppo.p99_e2e_mean - base.p99_e2e_mean),
            })
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(output / "ppo_vs_rr_greedy.csv", index=False)
    diagnosis = f"""# Node-wise PPO Combined Diagnosis

## Verdict

**{verdict}**

- A. Node-wise PPO remains non-collapsed at both loads: **{bool((~checks.collapse).all())}**.
- B. Reliable dynamic response at 144 tasks/s: **{bool(checks.iloc[0].normal)}**.
- C. Dynamic response remains at 180 tasks/s: **{bool(checks.iloc[1].normal)}**.
- D. No erroneous avoidance or new concentration under simultaneous disturbances:
  **{all_normal}**.
- E. PPO gaps versus Greedy and RR are shown below.

All interval columns are 95% confidence-interval half-widths. Deterministic baselines
have zero sampling CI; Uniform Random and stochastic PPO use ten seeds.

## Performance (mean and 95% CI)

{_markdown_table(selected, performance_columns)}

## Combined response checks

{_markdown_table(checks, ["load_ratio", "arrival_rate", "collapse",
                          "network_before", "network_during", "network_after",
                          "compute_before", "compute_during", "compute_after",
                          "network_response", "compute_response", "recovery", "normal"])}

## PPO gaps versus RR and Greedy

{_markdown_table(gaps, ["load_ratio", "baseline", "violation_rate_gap",
                        "slo_goodput_gap", "p99_e2e_gap"])}

The network and compute disturbance windows exactly overlap from
{metadata['overlap_window']['start']:.1f}s to
{metadata['overlap_window']['end']:.1f}s. Detailed probability, assignment, and
committed-backlog statistics for that overlap are saved in overlap_behavior.csv.

No training, algorithm, model, reward, state, normalization, simulator, topology,
workload, or disturbance parameter was changed. This evaluation stops here.
"""
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    settings = config["experiment"]["nodewise_ppo_combined_diagnosis"]
    manifest = {
        **result["trace_manifest"], "scenario": "combined",
        "load_ratios": list(settings["load_ratios"]),
        "policy_sampling_seeds": list(settings["policy_sampling_seeds"]),
        "same_trace_all_policies_within_load": True,
        "checkpoint": str(result["checkpoint"]),
        "checkpoint_sha256": file_sha256(result["checkpoint"]),
        "ppo_retrained": False, "algorithm_modified": False,
        "disturbance_strength_modified": False,
        "metadata": metadata,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--output-dir", default="outputs/nodewise_ppo_combined_diagnosis")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output_dir)
    result = run_combined_diagnosis(config, output)
    _finalize(config, output, result)
    print(result["aggregate"].to_string(index=False))


if __name__ == "__main__":
    main()
