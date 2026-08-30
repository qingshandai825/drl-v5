from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.ppo_dynamic_diagnosis import (
    METRICS, _aggregate, _assignment_ratios, _disturbance_behavior,
    _markdown_table,
)
from src.experiments.ppo_stochastic_diagnosis import RecordingStochasticPPOPolicy
from src.experiments.scenarios import build_scenario
from src.policies.ppo import NodeWiseActorCritic
from src.rl.ppo_nodewise_trainer import (
    NodeWiseDynamicPPOTrainer, NodeWisePPOTrainer,
)
from src.rl.state_encoder import StateEncoder
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, generate_workload_trace, write_workload_trace


def _model(config: dict) -> NodeWiseActorCritic:
    nodes = sum(len(center["nodes"]) for center in config["topology"]["centers"])
    tasks = len(config["workload"]["task_mix"])
    centers = len(config["topology"]["centers"])
    gpus = len({node["gpu_type"] for center in config["topology"]["centers"]
                for node in center["nodes"]})
    size = tasks + 1 + centers + nodes * (gpus + 4)
    return NodeWiseActorCritic(
        config, size, nodes, list(config["ppo"]["hidden_sizes"]))


class RecordingNodeWisePPOPolicy(RecordingStochasticPPOPolicy):
    name = "ppo_nodewise"

    def __init__(self, config: dict, checkpoint: str | Path, sampling_seed: int):
        model = _model(config)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"] if "model" in payload else payload)
        super(RecordingStochasticPPOPolicy, self).__init__(
            config, model=model, deterministic=False)
        self.sampling_seed = int(sampling_seed)
        self.node_names = [str(node["node_id"]) for center in config["topology"]["centers"]
                           for node in center["nodes"]]
        self.generator = torch.Generator(device="cpu")
        self.decisions: list[dict] = []


def _nodewise_sensitivity(config: dict, checkpoint: Path, workload: list,
                          state_samples: pd.DataFrame,
                          distribution: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    simulator = Simulator(config, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    baseline = simulator.observe(task)
    encoder = StateEncoder(config)
    model = _model(config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()
    target_index, center_index, target_node, target_center = 3, 1, "N4", "C2"
    overall = distribution[distribution.scenario == "all"].set_index("feature")
    backlog = [(p, float(overall.loc["committed_backlog", p]))
               for p in ("p10", "p50", "p90", "p95")]
    delays = state_samples[(state_samples.feature == "network_delay")
                           & (state_samples.entity_id == target_center)].value.astype(float)
    interventions = {
        "committed_backlog": backlog,
        "network_delay": [("normal", float(delays.min())),
                          ("disturbance", float(delays.max()))],
        "slowdown_factor": [("normal", 1.0), ("disturbance", 1.5)],
    }
    rows = []
    for feature, values in interventions.items():
        for level, value in values:
            observation = copy.deepcopy(baseline)
            if feature == "network_delay":
                observation["center_network_delays"][center_index] = value
            else:
                observation["nodes"][target_index][feature] = value
            state = torch.as_tensor(
                encoder.encode(observation), dtype=torch.float32).unsqueeze(0)
            mask = torch.as_tensor(
                observation["action_mask"], dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                probs = model.distribution(state, mask).probs.squeeze(0).numpy()
            rows.append({
                "feature": feature, "intervention": level, "value": value,
                "target_node": target_node,
                "target_probability": float(probs[target_index]),
                **{f"p_N{i + 1}": float(prob) for i, prob in enumerate(probs)},
            })
    frame = pd.DataFrame(rows)
    summaries = []
    for feature, group in frame.groupby("feature", sort=False):
        low, high = group.iloc[0], group.iloc[-1]
        change = float(high.target_probability - low.target_probability)
        summaries.append({
            "feature": feature, "low_value": float(low.value),
            "low_probability": float(low.target_probability),
            "high_value": float(high.value),
            "high_probability": float(high.target_probability),
            "probability_change": change,
            "expected_decrease": bool(change < 0.0),
            "absolute_change": abs(change),
        })
    return frame, pd.DataFrame(summaries)


def run_nodewise_dynamic(
    config: dict, output_dir: str | Path = "outputs/ppo_nodewise_dynamic"
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dynamic = config["experiment"]["ppo_dynamic_diagnosis"]
    minimal = config["experiment"]["ppo_minimal"]
    reference = float(minimal["lambda_ref_rr"])
    ratio = float(minimal["load_ratio"])
    rate = reference * ratio

    static_dir = output / "static_pretraining"
    static_trainer = NodeWisePPOTrainer(config)
    static_trainer.train(rate, static_dir)
    static_checkpoint = static_dir / "ppo_nodewise_static.pt"
    static_trainer.save(static_checkpoint)
    trainer = NodeWiseDynamicPPOTrainer(config)
    trainer.train_mixed(rate, output, static_checkpoint)
    checkpoint = output / "ppo_nodewise_dynamic.pt"
    trainer.save(checkpoint)
    state_distribution = pd.read_csv(output / "training_state_distribution.csv")

    eval_config = clone_config(config)
    eval_config["experiment"]["warmup_s"] = float(minimal["warmup_s"])
    eval_config["experiment"]["measurement_s"] = float(minimal["measurement_s"])
    duration = float(minimal["warmup_s"]) + float(minimal["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"], config["workload"]["slo_s"],
        int(dynamic["test_workload_seed"]))
    trace_dir = output / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    write_workload_trace(workload, trace_dir / "workload_trace.csv")
    windows = {
        "network": list(map(float, dynamic["test_network_window"])),
        "compute": list(map(float, dynamic["test_compute_window"])),
    }
    traces, metadata = {}, {}
    disturbance_seed = int(dynamic["test_disturbance_seed"])
    for scenario in ("static", "network", "compute"):
        network, compute, meta = build_scenario(
            eval_config, scenario, disturbance_seed, windows)
        if scenario == "network":
            positive = [row for row in network if float(row["time"]) > 0]
            meta["affected_center"] = max(
                positive, key=lambda row: float(row["network_delay_s"]))["center_id"]
        if scenario == "compute":
            meta["affected_nodes"] = sorted({
                str(row["node_id"]) for row in compute
                if float(row["time"]) > 0 and float(row["slowdown_factor"]) > 1.0
            })
        traces[scenario] = (network, compute)
        metadata[scenario] = meta
        write_rows(network, trace_dir / f"{scenario}_network_trace.csv")
        write_rows(compute, trace_dir / f"{scenario}_compute_trace.csv")

    run_rows, node_frames, decision_frames = [], [], []
    seeds = list(map(int, dynamic["policy_sampling_seeds"]))
    for scenario in ("static", "network", "compute"):
        network, compute = traces[scenario]
        for seed in seeds:
            policy = RecordingNodeWisePPOPolicy(eval_config, checkpoint, seed)
            result = Simulator(
                eval_config, workload, policy, network, compute
            ).run(rate, ratio, reference, scenario)
            decisions = pd.DataFrame(policy.decisions)
            measured = decisions[decisions.measurement_eligible.astype(bool)]
            top1, top2 = _assignment_ratios(result.nodes)
            run_rows.append({
                **result.summary, "scenario": scenario,
                "policy": "ppo_nodewise", "sampling_seed": seed,
                "top1_assignment_ratio": top1, "top2_assignment_ratio": top2,
                "policy_entropy": float(measured.policy_entropy.mean()),
            })
            nodes = result.nodes.copy()
            nodes["assignment_ratio"] = (
                nodes.assigned_tasks / max(1, nodes.assigned_tasks.sum()))
            nodes.insert(0, "sampling_seed", seed)
            nodes.insert(0, "scenario", scenario)
            nodes.insert(0, "policy", "ppo_nodewise")
            node_frames.append(nodes)
            decisions.insert(0, "scenario", scenario)
            decision_frames.append(decisions)
            print(f"Node-wise PPO eval {scenario} seed={seed}: "
                  f"violation={result.summary['violation_rate']:.4f} "
                  f"top2={top2:.4f}", flush=True)
    runs = pd.DataFrame(run_rows)
    nodes = pd.concat(node_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    eval_metrics = [*METRICS, "policy_entropy"]
    aggregate = _aggregate(runs, ["scenario", "policy"], eval_metrics)
    node_summary = _aggregate(
        nodes, ["scenario", "policy", "node_id"],
        ["assigned_tasks", "assignment_ratio", "utilization",
         "mean_queue_depth", "max_queue_depth"])
    behavior_cases, behavior = _disturbance_behavior(
        decisions, metadata, eval_config)
    sensitivity_cases, sensitivity = _nodewise_sensitivity(
        eval_config, checkpoint, workload, trainer.state_samples,
        state_distribution)
    runs.to_csv(output / "run_results.csv", index=False)
    aggregate.to_csv(output / "aggregate_summary.csv", index=False)
    nodes.to_csv(output / "node_results.csv", index=False)
    node_summary.to_csv(output / "node_assignment_summary.csv", index=False)
    decisions.to_csv(output / "ppo_action_probabilities.csv", index=False)
    behavior_cases.to_csv(output / "disturbance_behavior_by_seed.csv", index=False)
    behavior.to_csv(output / "disturbance_behavior_summary.csv", index=False)
    sensitivity_cases.to_csv(output / "state_sensitivity.csv", index=False)
    sensitivity.to_csv(output / "state_sensitivity_summary.csv", index=False)
    return {
        "aggregate": aggregate, "behavior": behavior,
        "sensitivity": sensitivity, "metadata": metadata,
        "checkpoint": checkpoint, "workload": workload,
    }


def _finalize(config: dict, output: Path, result: dict) -> None:
    flat_dir = Path("outputs/ppo_dynamic_diagnosis")
    flat_aggregate = pd.read_csv(flat_dir / "aggregate_summary.csv")
    flat = flat_aggregate[flat_aggregate.policy == "ppo"].copy()
    node = result["aggregate"].copy()
    comparison_rows = []
    metrics = ["violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
               "mean_queue_wait", "top1_assignment_ratio",
               "top2_assignment_ratio"]
    for scenario in ("static", "network", "compute"):
        f = flat[flat.scenario == scenario].iloc[0]
        n = node[node.scenario == scenario].iloc[0]
        for metric in metrics:
            comparison_rows.append({
                "scenario": scenario, "metric": metric,
                "flat_ppo": float(f[f"{metric}_mean"]),
                "nodewise_ppo": float(n[f"{metric}_mean"]),
                "nodewise_minus_flat": float(
                    n[f"{metric}_mean"] - f[f"{metric}_mean"]),
            })
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(output / "flat_vs_nodewise.csv", index=False)

    flat_sensitivity = pd.read_csv(flat_dir / "state_sensitivity_summary.csv")
    sensitivity_compare = flat_sensitivity[[
        "feature", "probability_change"
    ]].rename(columns={"probability_change": "flat_probability_change"}).merge(
        result["sensitivity"][["feature", "probability_change"]].rename(
            columns={"probability_change": "nodewise_probability_change"}),
        on="feature")
    sensitivity_compare["absolute_response_gain"] = (
        sensitivity_compare.nodewise_probability_change.abs()
        - sensitivity_compare.flat_probability_change.abs())
    sensitivity_compare.to_csv(
        output / "flat_vs_nodewise_sensitivity.csv", index=False)

    behavior = result["behavior"].set_index(["scenario", "target", "phase"])
    network_target = result["metadata"]["network"]["affected_center"]
    prob = "mean_action_probability_mean"
    nb, nd, na = (float(behavior.loc[("network", network_target, phase), prob])
                  for phase in ("before", "during", "after"))
    compute_targets = result["metadata"]["compute"]["affected_nodes"]
    compute_phase = {
        phase: float(np.mean([
            behavior.loc[("compute", target, phase), prob]
            for target in compute_targets
        ])) for phase in ("before", "during", "after")
    }
    sensitivity_index = result["sensitivity"].set_index("feature")
    no_collapse = bool(not (
        (node.top2_assignment_ratio_mean > 0.80)
        & (node.violation_rate_mean >= 0.95)).any())
    backlog_ok = bool(
        sensitivity_index.loc["committed_backlog", "probability_change"] < 0
        and sensitivity_compare.set_index("feature").loc[
            "committed_backlog", "absolute_response_gain"] > 0.01)
    network_ok = bool(
        sensitivity_index.loc["network_delay", "probability_change"] < 0
        and nd < nb)
    slowdown_ok = bool(
        sensitivity_index.loc["slowdown_factor", "probability_change"] < 0
        and compute_phase["during"] < compute_phase["before"])
    recovery_ok = bool(
        na > nd and compute_phase["after"] > compute_phase["during"])
    reliable = no_collapse and backlog_ok and network_ok and slowdown_ok and recovery_ok
    if reliable:
        verdict = "RELIABLE DYNAMIC RESPONSE ESTABLISHED - stop without new mechanisms."
    else:
        verdict = ("Representation improved but RL credit/reward signal remains insufficient; "
                   "next study counterfactual attribution separately.")
    key = comparison[comparison.metric.isin([
        "violation_rate", "p95_e2e", "p99_e2e", "mean_queue_wait",
        "top1_assignment_ratio", "top2_assignment_ratio"])]
    diagnosis = f"""# Node-wise PPO Dynamic Diagnosis

## Verdict

**{verdict}**

- A. Node-wise PPO remains non-collapsed: **{no_collapse}**.
- B. Backlog sensitivity is materially stronger than flat PPO: **{backlog_ok}**.
- C. Affected-center probability decreases during network disturbance: **{network_ok}**.
- D. Affected-node probability decreases during slowdown: **{slowdown_ok}**.
- E. Probabilities recover after disturbances: **{recovery_ok}**.
- F. Dynamic violation and tail-latency changes are reported below.

Only the Actor representation changed. Reward, Critic architecture, PPO update,
continuous-time GAE, rollout/bootstrap, stochastic sampling, hyperparameters, state,
normalization, simulator, traces, and seeds remain unchanged.

## Flat PPO vs node-wise PPO

{_markdown_table(key, ["scenario", "metric", "flat_ppo", "nodewise_ppo",
                       "nodewise_minus_flat"])}

## State sensitivity

{_markdown_table(sensitivity_compare, ["feature", "flat_probability_change",
                                       "nodewise_probability_change",
                                       "absolute_response_gain"])}

## Real disturbance response

- Network center {network_target}: before {nb:.6f}, during {nd:.6f}, after {na:.6f}.
- Compute affected-node mean ({", ".join(compute_targets)}): before
  {compute_phase['before']:.6f}, during {compute_phase['during']:.6f}, after
  {compute_phase['after']:.6f}.

## Node-wise stochastic PPO aggregate

{_markdown_table(node, ["scenario", "violation_rate_mean", "slo_goodput_mean",
                        "p95_e2e_mean", "p99_e2e_mean", "mean_queue_wait_mean",
                        "top1_assignment_ratio_mean", "top2_assignment_ratio_mean",
                        "policy_entropy_mean"])}

This experiment stops here and does not add or tune another mechanism.
"""
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    dynamic = config["experiment"]["ppo_dynamic_diagnosis"]
    manifest = {
        "flat_baseline": str(flat_dir),
        "same_dynamic_training_seed_plan": True,
        "same_evaluation_workload_seed": int(dynamic["test_workload_seed"]),
        "same_disturbance_seed": int(dynamic["test_disturbance_seed"]),
        "same_policy_sampling_seeds": list(dynamic["policy_sampling_seeds"]),
        "workload_sha256": file_sha256(output / "traces" / "workload_trace.csv"),
        "flat_workload_sha256": file_sha256(
            flat_dir / "traces" / "workload_trace.csv"),
        "supervised_weights_loaded": False,
        "actor_representation_only_change": True,
        "critic_changed": False, "ppo_changed": False, "reward_changed": False,
        "gae_changed": False, "simulator_changed": False,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ppo_nodewise_dynamic")
    args = parser.parse_args()
    config = load_config(args.config)
    output = Path(args.output_dir)
    result = run_nodewise_dynamic(config, output)
    _finalize(config, output, result)
    print(result["aggregate"].to_string(index=False))


if __name__ == "__main__":
    main()
