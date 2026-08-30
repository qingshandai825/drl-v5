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
from src.experiments.ppo_stochastic_diagnosis import (
    RecordingStochasticPPOPolicy,
    UniformRandomPolicy,
)
from src.experiments.scenarios import build_scenario
from src.policies.greedy import GreedyPolicy
from src.policies.ppo import PPOPolicy
from src.policies.round_robin import RoundRobinPolicy
from src.rl.ppo_dynamic_trainer import DynamicPPOTrainer
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, generate_workload_trace, write_workload_trace


METRICS = [
    "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
    "mean_e2e", "mean_queue_wait", "throughput", "top1_assignment_ratio",
    "top2_assignment_ratio",
]


def _assignment_ratios(nodes: pd.DataFrame) -> tuple[float, float]:
    values = nodes.assigned_tasks.astype(float).sort_values(ascending=False)
    total = max(1.0, float(values.sum()))
    return float(values.iloc[0] / total), float(values.iloc[:2].sum() / total)


def _ci_half_width(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) <= 1:
        return 0.0
    critical = 2.262 if len(values) == 10 else 1.96
    return float(critical * values.std(ddof=1) / np.sqrt(len(values)))


def _aggregate(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys))
        row["runs"] = len(group)
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            mean = float(values.mean())
            half = _ci_half_width(values)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = half
            row[f"{metric}_ci95_low"] = mean - half
            row[f"{metric}_ci95_high"] = mean + half
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_ppo_random(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sampled = runs[runs.policy.isin(["ppo", "uniform_random"])]
    for scenario, group in sampled.groupby("scenario", sort=False):
        pivot = group.pivot(index="sampling_seed", columns="policy")
        for metric in ["violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
                       "mean_queue_wait"]:
            ppo = pivot[(metric, "ppo")].astype(float)
            random = pivot[(metric, "uniform_random")].astype(float)
            improvement = ppo - random if metric == "slo_goodput" else random - ppo
            half = _ci_half_width(improvement)
            mean = float(improvement.mean())
            rows.append({
                "scenario": scenario,
                "metric": metric,
                "ppo_mean": float(ppo.mean()),
                "random_mean": float(random.mean()),
                "paired_improvement_mean": mean,
                "paired_95ci_low": mean - half,
                "paired_95ci_high": mean + half,
                "ppo_significantly_better": bool(mean - half > 0.0),
            })
    return pd.DataFrame(rows)


def _phase(times: pd.Series, window: dict | None) -> pd.Series:
    if not window:
        return pd.Series("all", index=times.index)
    values = np.full(len(times), "during", dtype=object)
    values[times.to_numpy() < float(window["start"])] = "before"
    values[times.to_numpy() >= float(window["end"])] = "after"
    return pd.Series(values, index=times.index)


def _disturbance_behavior(decisions: pd.DataFrame, scenario_metadata: dict,
                          config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    center_nodes = {
        str(center["center_id"]): [str(node["node_id"]) for node in center["nodes"]]
        for center in config["topology"]["centers"]
    }
    rows = []
    for scenario in ("network", "compute"):
        frame = decisions[(decisions.scenario == scenario)
                          & decisions.measurement_eligible.astype(bool)].copy()
        metadata = scenario_metadata[scenario]
        frame["phase"] = _phase(frame.simulation_time.astype(float),
                                metadata["disturbance_window"])
        if scenario == "network":
            targets = [("center", metadata["affected_center"],
                        center_nodes[metadata["affected_center"]])]
        else:
            targets = [("node", node, [node])
                       for node in metadata["affected_nodes"]]
        for seed, seed_frame in frame.groupby("sampling_seed"):
            for phase_name in ("before", "during", "after"):
                phase_frame = seed_frame[seed_frame.phase == phase_name]
                for target_type, target, nodes in targets:
                    probability = phase_frame[[f"p_{node}" for node in nodes]].sum(axis=1)
                    assigned = phase_frame.selected_node.isin(nodes)
                    rows.append({
                        "scenario": scenario,
                        "sampling_seed": int(seed),
                        "phase": phase_name,
                        "target_type": target_type,
                        "target": target,
                        "mean_action_probability": float(probability.mean()),
                        "assignment_ratio": float(assigned.mean()),
                        "decisions": len(phase_frame),
                    })
    seed_frame = pd.DataFrame(rows)
    summary = _aggregate(
        seed_frame, ["scenario", "target_type", "target", "phase"],
        ["mean_action_probability", "assignment_ratio"])
    return seed_frame, summary


def _state_sensitivity(config: dict, checkpoint: Path, workload: list,
                       state_samples: pd.DataFrame,
                       distribution: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    simulator = Simulator(config, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    baseline = simulator.observe(task)
    policy = PPOPolicy(config, checkpoint=checkpoint, deterministic=True)
    target_node = "N4"
    target_index, center_index, target_center = 3, 1, "C2"
    overall = distribution[distribution.scenario == "all"].set_index("feature")
    backlog_values = [(p, float(overall.loc["committed_backlog", p]))
                      for p in ("p10", "p50", "p90", "p95")]
    delays = state_samples[(state_samples.feature == "network_delay")
                           & (state_samples.entity_id == target_center)].value.astype(float)
    interventions = {
        "committed_backlog": backlog_values,
        "network_delay": [("normal", float(delays.min())),
                          ("disturbance", float(delays.max()))],
        "slowdown_factor": [("normal", 1.0), ("disturbance", 1.5)],
    }
    rows = []
    for feature, values in interventions.items():
        for label, value in values:
            observation = copy.deepcopy(baseline)
            if feature == "network_delay":
                observation["center_network_delays"][center_index] = value
            else:
                observation["nodes"][target_index][feature] = value
            state = policy.encoder.encode(observation)
            action_mask = observation["action_mask"]
            with torch.no_grad():
                distribution = policy.model.distribution(
                    torch.as_tensor(state, dtype=torch.float32).unsqueeze(0),
                    torch.as_tensor(action_mask, dtype=torch.bool).unsqueeze(0))
                probabilities = distribution.probs.squeeze(0).cpu().numpy()
            row = {
                "feature": feature, "intervention": label, "value": value,
                "target_node": target_node,
                "target_probability": float(probabilities[target_index]),
                "top_node": str(simulator.nodes[int(np.argmax(probabilities))].node_id),
                "entropy": float(-(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum()),
            }
            row.update({f"p_{node}": float(probabilities[i])
                        for i, node in enumerate(str(n.node_id) for n in simulator.nodes)})
            rows.append(row)
    frame = pd.DataFrame(rows)
    threshold = float(config["experiment"]["ppo_dynamic_diagnosis"].get(
        "sensitivity_probability_threshold", 0.01))
    summary_rows = []
    for feature, group in frame.groupby("feature", sort=False):
        low, high = group.iloc[0], group.iloc[-1]
        change = float(high.target_probability - low.target_probability)
        summary_rows.append({
            "feature": feature, "low_intervention": low.intervention,
            "low_value": float(low.value), "low_probability": float(low.target_probability),
            "high_intervention": high.intervention, "high_value": float(high.value),
            "high_probability": float(high.target_probability),
            "probability_change": change, "expected_decrease": bool(change < 0.0),
            "practically_significant": bool(abs(change) >= threshold),
        })
    return frame, pd.DataFrame(summary_rows)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[columns].copy()
    for column in shown.select_dtypes(include="number").columns:
        shown[column] = shown[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.6f}")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |"
            for row in shown.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def _diagnosis(aggregate: pd.DataFrame, paired: pd.DataFrame,
               behavior: pd.DataFrame, sensitivity: pd.DataFrame,
               state_distribution: pd.DataFrame) -> str:
    ppo = aggregate[aggregate.policy == "ppo"]
    no_collapse = not bool(((ppo.top2_assignment_ratio_mean > 0.80)
                            & (ppo.violation_rate_mean >= 0.95)).any())
    better_random = bool(paired[paired.metric == "violation_rate"]
                         .ppo_significantly_better.all())
    senses = sensitivity.set_index("feature")
    backlog_response = bool(senses.loc["committed_backlog", "expected_decrease"]
                            and senses.loc["committed_backlog", "practically_significant"])
    means = behavior.set_index(["scenario", "target", "phase"])
    network_target = next(index[1] for index in means.index if index[0] == "network")
    prob = "mean_action_probability_mean"
    nb, nd, na = (float(means.loc[("network", network_target, phase), prob])
                  for phase in ("before", "during", "after"))
    cb, cd, ca = (float(means.loc[("compute", "N4", phase), prob])
                  for phase in ("before", "during", "after"))
    network_response = bool(nd < nb and senses.loc["network_delay", "expected_decrease"])
    compute_response = bool(cd < cb and senses.loc["slowdown_factor", "expected_decrease"])
    recovery = bool(na > nd and ca > cd)
    dynamic_ok = backlog_response and network_response and compute_response
    status = ("DYNAMIC RESPONSE ESTABLISHED" if dynamic_ok else
              "INSUFFICIENT DYNAMIC RESPONSE - stopped without new mechanisms")
    key = aggregate[aggregate.policy.isin(["rr", "greedy", "uniform_random", "ppo"])]
    columns = ["scenario", "policy", "violation_rate_mean", "violation_rate_ci95",
               "slo_goodput_mean", "slo_goodput_ci95",
               "top1_assignment_ratio_mean", "top2_assignment_ratio_mean"]
    state_rows = state_distribution[state_distribution.scenario == "all"]
    return f"""# PPO Dynamic Training Diagnosis

## Verdict

**{status}**

- A. PPO remains non-collapsed: **{no_collapse}**.
- B. PPO significantly outperforms Uniform Random (paired violation-rate 95% CI): **{better_random}**.
- C. Backlog increase decreases target probability meaningfully: **{backlog_response}**.
- D. Network disturbance decreases affected-center probability: **{network_response}**.
- E. Compute slowdown decreases affected-node probability: **{compute_response}**.
- F. Probabilities recover after both disturbances: **{recovery}**.

Stochastic PPO is the primary PPO metric. Deterministic argmax is diagnostic only.

## Primary evaluation

{_markdown_table(key, columns)}

## Training-state distribution

{_markdown_table(state_rows, ["feature", "samples", "p10", "p50", "p90", "p95", "p99"])}

## In-distribution sensitivity

{_markdown_table(sensitivity, ["feature", "low_value", "low_probability", "high_value",
                               "high_probability", "probability_change", "expected_decrease",
                               "practically_significant"])}

## Disturbance behavior

{_markdown_table(behavior, ["scenario", "target", "phase", "mean_action_probability_mean",
                            "mean_action_probability_ci95", "assignment_ratio_mean",
                            "assignment_ratio_ci95"])}

Network affected center `{network_target}`: before {nb:.6f}, during {nd:.6f}, after
{na:.6f}. Compute affected node `N4`: before {cb:.6f}, during {cd:.6f}, after {ca:.6f}.

No PPO algorithm, reward, state, simulator, or architecture mechanism was changed. If the
verdict reports insufficient response, this experiment intentionally stops here.
"""


def run_dynamic_diagnosis(
    config: dict, output_dir: str | Path = "outputs/ppo_dynamic_diagnosis"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    initial_checkpoint = Path("outputs/ppo_minimal/ppo.pt")
    if not initial_checkpoint.exists():
        raise FileNotFoundError(f"Required existing checkpoint not found: {initial_checkpoint}")
    settings = config["experiment"]["ppo_dynamic_diagnosis"]
    minimal = config["experiment"]["ppo_minimal"]
    seeds = list(map(int, settings["policy_sampling_seeds"]))
    if len(seeds) < 10 or len(set(seeds)) != len(seeds):
        raise ValueError("At least ten unique policy sampling seeds are required")
    reference = float(minimal["lambda_ref_rr"])
    ratio = float(minimal["load_ratio"])
    rate = reference * ratio

    trainer = DynamicPPOTrainer(config)
    trainer.train_mixed(rate, output, initial_checkpoint)
    checkpoint = output / "ppo_dynamic.pt"
    trainer.save(checkpoint)
    state_distribution = pd.read_csv(output / "training_state_distribution.csv")

    evaluation_config = clone_config(config)
    evaluation_config["experiment"]["warmup_s"] = float(minimal["warmup_s"])
    evaluation_config["experiment"]["measurement_s"] = float(minimal["measurement_s"])
    duration = float(minimal["warmup_s"]) + float(minimal["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"], config["workload"]["slo_s"],
        int(settings["test_workload_seed"]))
    trace_dir = output / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    write_workload_trace(workload, trace_dir / "workload_trace.csv")

    windows = {
        "network": list(map(float, settings["test_network_window"])),
        "compute": list(map(float, settings["test_compute_window"])),
    }
    traces, metadata = {}, {}
    disturbance_seed = int(settings["test_disturbance_seed"])
    for scenario in ("static", "network", "compute"):
        network, compute, meta = build_scenario(
            evaluation_config, scenario, disturbance_seed, windows)
        if scenario == "network":
            positive = [r for r in network if float(r["time"]) > 0]
            meta["affected_center"] = max(positive, key=lambda r: float(r["network_delay_s"]))["center_id"]
        if scenario == "compute":
            meta["affected_nodes"] = sorted({
                str(r["node_id"]) for r in compute
                if float(r["time"]) > 0 and float(r["slowdown_factor"]) > 1.0
            })
        traces[scenario] = (network, compute)
        metadata[scenario] = meta
        write_rows(network, trace_dir / f"{scenario}_network_trace.csv")
        write_rows(compute, trace_dir / f"{scenario}_compute_trace.csv")

    run_rows, node_frames, decision_frames, deterministic_rows = [], [], [], []

    def record_result(result, policy_name: str, scenario: str,
                      sampling_seed: int | None, decisions: pd.DataFrame | None = None):
        top1, top2 = _assignment_ratios(result.nodes)
        row = {**result.summary, "scenario": scenario, "policy": policy_name,
               "sampling_seed": sampling_seed, "top1_assignment_ratio": top1,
               "top2_assignment_ratio": top2}
        run_rows.append(row)
        nodes = result.nodes.copy()
        nodes["assignment_ratio"] = nodes.assigned_tasks / max(1, nodes.assigned_tasks.sum())
        nodes.insert(0, "sampling_seed", sampling_seed)
        nodes.insert(0, "scenario", scenario)
        nodes.insert(0, "policy", policy_name)
        node_frames.append(nodes)
        if decisions is not None:
            decisions = decisions.copy()
            decisions.insert(0, "scenario", scenario)
            decision_frames.append(decisions)
        return row

    for scenario in ("static", "network", "compute"):
        network, compute = traces[scenario]
        for policy in (RoundRobinPolicy(), GreedyPolicy()):
            result = Simulator(evaluation_config, workload, policy, network, compute).run(
                rate, ratio, reference, scenario)
            label = "rr" if policy.name == "round_robin" else policy.name
            record_result(result, label, scenario, None)
        for seed in seeds:
            random_policy = UniformRandomPolicy(seed)
            random_result = Simulator(
                evaluation_config, workload, random_policy, network, compute
            ).run(rate, ratio, reference, scenario)
            record_result(random_result, "uniform_random", scenario, seed)

            ppo_policy = RecordingStochasticPPOPolicy(
                evaluation_config, checkpoint, seed)
            ppo_result = Simulator(
                evaluation_config, workload, ppo_policy, network, compute
            ).run(rate, ratio, reference, scenario)
            decisions = pd.DataFrame(ppo_policy.decisions)
            row = record_result(ppo_result, "ppo", scenario, seed, decisions)
            print(f"Dynamic eval {scenario} seed={seed}: "
                  f"violation={row['violation_rate']:.4f} "
                  f"top2={row['top2_assignment_ratio']:.4f}", flush=True)

        deterministic_policy = PPOPolicy(
            evaluation_config, checkpoint=checkpoint, deterministic=True)
        deterministic_result = Simulator(
            evaluation_config, workload, deterministic_policy, network, compute
        ).run(rate, ratio, reference, scenario)
        top1, top2 = _assignment_ratios(deterministic_result.nodes)
        deterministic_rows.append({
            **deterministic_result.summary, "scenario": scenario,
            "top1_assignment_ratio": top1, "top2_assignment_ratio": top2,
        })

    runs = pd.DataFrame(run_rows)
    nodes = pd.concat(node_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    aggregate = _aggregate(runs, ["scenario", "policy"], METRICS)
    paired = _paired_ppo_random(runs)
    node_metrics = ["assigned_tasks", "assignment_ratio", "utilization",
                    "mean_queue_depth", "max_queue_depth"]
    node_summary = _aggregate(
        nodes, ["scenario", "policy", "node_id"], node_metrics)
    behavior_by_seed, behavior_summary = _disturbance_behavior(
        decisions, metadata, evaluation_config)
    sensitivity, sensitivity_summary = _state_sensitivity(
        evaluation_config, checkpoint, workload, trainer.state_samples,
        state_distribution)
    deterministic = pd.DataFrame(deterministic_rows)

    runs.to_csv(output / "run_results.csv", index=False)
    aggregate.to_csv(output / "aggregate_summary.csv", index=False)
    paired.to_csv(output / "paired_ppo_vs_random.csv", index=False)
    nodes.to_csv(output / "node_results.csv", index=False)
    node_summary.to_csv(output / "node_assignment_summary.csv", index=False)
    decisions.to_csv(output / "ppo_action_probabilities.csv", index=False)
    behavior_by_seed.to_csv(output / "disturbance_behavior_by_seed.csv", index=False)
    behavior_summary.to_csv(output / "disturbance_behavior_summary.csv", index=False)
    sensitivity.to_csv(output / "state_sensitivity.csv", index=False)
    sensitivity_summary.to_csv(output / "state_sensitivity_summary.csv", index=False)
    deterministic.to_csv(output / "deterministic_diagnostic.csv", index=False)
    (output / "evaluation_manifest.json").write_text(json.dumps({
        "scenarios": ["static", "network", "compute"],
        "actual_arrival_rate": rate,
        "load_ratio": ratio,
        "lambda_ref_rr": reference,
        "workload_seed": int(settings["test_workload_seed"]),
        "disturbance_seed": disturbance_seed,
        "policy_sampling_seeds": seeds,
        "same_trace_per_scenario_for_all_policies": True,
        "stochastic_ppo_is_primary": True,
        "deterministic_argmax_is_diagnostic_only": True,
        "initial_checkpoint": str(initial_checkpoint),
        "trained_checkpoint": str(checkpoint),
        "workload_sha256": file_sha256(trace_dir / "workload_trace.csv"),
        "checkpoint_sha256": file_sha256(checkpoint),
        "ppo_algorithm_changed": False,
        "reward_changed": False,
        "state_changed": False,
        "simulator_changed": False,
        "new_mechanisms_added": False,
        "scenario_metadata": metadata,
    }, indent=2), encoding="utf-8")
    (output / "diagnosis.md").write_text(
        _diagnosis(aggregate, paired, behavior_summary, sensitivity_summary,
                   state_distribution), encoding="utf-8")
    return runs, aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ppo_dynamic_diagnosis")
    args = parser.parse_args()
    _, aggregate = run_dynamic_diagnosis(load_config(args.config), args.output_dir)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
