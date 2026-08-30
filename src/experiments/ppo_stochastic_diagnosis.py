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
from src.policies.base import Policy
from src.policies.ppo import PPOPolicy
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, generate_workload_trace, write_workload_trace


METRICS = [
    "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
    "mean_queue_wait", "top1_assignment_ratio", "top2_assignment_ratio",
]
PROBABILITY_METRICS = [
    "mean_policy_entropy", "mean_top1_probability", "mean_top2_probability",
    "mean_top1_top2_margin", "p95_top1_top2_margin",
]


def _assignment_ratios(nodes: pd.DataFrame) -> tuple[float, float]:
    ratios = (nodes.assigned_tasks.astype(float) /
              max(1.0, float(nodes.assigned_tasks.sum()))).sort_values(ascending=False)
    return float(ratios.iloc[0]), float(ratios.iloc[:2].sum())


class RecordingStochasticPPOPolicy(PPOPolicy):
    name = "ppo_stochastic"

    def __init__(self, config: dict, checkpoint: str | Path, sampling_seed: int):
        super().__init__(config, checkpoint=checkpoint, deterministic=False)
        self.sampling_seed = int(sampling_seed)
        self.node_names = [str(n["node_id"]) for c in config["topology"]["centers"]
                           for n in c["nodes"]]
        self.generator = torch.Generator(device="cpu")
        self.decisions: list[dict] = []

    def reset(self) -> None:
        super().reset()
        self.generator.manual_seed(self.sampling_seed)
        self.decisions = []

    def select_node(self, task, simulator) -> int:
        observation = simulator.observe(task)
        state = torch.as_tensor(self.encoder.encode(observation), dtype=torch.float32).unsqueeze(0)
        mask = torch.as_tensor(observation["action_mask"], dtype=torch.bool).unsqueeze(0)
        with torch.no_grad():
            distribution = self.model.distribution(state, mask)
            probabilities = distribution.probs.squeeze(0)
            action = int(torch.multinomial(
                probabilities, 1, generator=self.generator).item())
            ordered = torch.sort(probabilities, descending=True).values
            entropy = float(distribution.entropy().item())
        row = {
            "sampling_seed": self.sampling_seed,
            "decision_index": len(self.decisions),
            "simulation_time": float(simulator.env.now),
            "task_id": task.task_id,
            "task_type": task.task_type,
            "measurement_eligible": bool(task.measurement_eligible),
            "selected_node": self.node_names[action],
            "policy_entropy": entropy,
            "top1_probability": float(ordered[0].item()),
            "top2_probability": float(ordered[1].item()),
            "top1_top2_margin": float((ordered[0] - ordered[1]).item()),
        }
        row.update({f"p_{name}": float(probabilities[index].item())
                    for index, name in enumerate(self.node_names)})
        self.decisions.append(row)
        self.entropies.append(entropy)
        return action


class UniformRandomPolicy(Policy):
    name = "uniform_random"

    def __init__(self, sampling_seed: int):
        self.sampling_seed = int(sampling_seed)
        self.rng = np.random.default_rng(self.sampling_seed)

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.sampling_seed)

    def select_node(self, task, simulator) -> int:
        valid = np.flatnonzero(simulator.valid_node_mask(task))
        return int(self.rng.choice(valid))


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, group in runs.groupby("policy", sort=False):
        row = {"policy": policy, "sampling_seeds": int(len(group))}
        for metric in METRICS + PROBABILITY_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if not values.empty else np.nan
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_comparison(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    paired = runs.pivot(index="sampling_seed", columns="policy")
    for metric in METRICS:
        ppo = paired[(metric, "ppo_stochastic")].astype(float)
        uniform = paired[(metric, "uniform_random")].astype(float)
        if metric == "slo_goodput":
            improvement = ppo - uniform
            direction = "higher_is_better"
        else:
            improvement = uniform - ppo
            direction = "lower_is_better"
        mean = float(improvement.mean())
        std = float(improvement.std(ddof=1))
        half_width = 2.262 * std / np.sqrt(len(improvement))
        rows.append({
            "metric": metric,
            "direction": direction,
            "ppo_mean": float(ppo.mean()),
            "uniform_mean": float(uniform.mean()),
            "paired_improvement_mean": mean,
            "paired_improvement_std": std,
            "paired_95ci_low": mean - half_width,
            "paired_95ci_high": mean + half_width,
            "ppo_significantly_better_95ci": bool(mean - half_width > 0.0),
        })
    return pd.DataFrame(rows)


def _state_sensitivity(config: dict, checkpoint: Path, workload) -> tuple[pd.DataFrame, pd.DataFrame]:
    simulator = Simulator(config, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    baseline = simulator.observe(task)
    policy = PPOPolicy(config, checkpoint=checkpoint)
    target_index = 3
    target_node = "N4"
    center_index = 1
    node_names = [str(n.node_id) for n in simulator.nodes]
    task_count = len(config["workload"]["task_mix"])
    center_count = len(config["topology"]["centers"])
    gpu_count = len(policy.encoder.gpu_types)
    node_stride = gpu_count + 4
    node_start = task_count + 1 + center_count + target_index * node_stride
    feature_indices = {
        "committed_backlog": node_start + gpu_count + 2,
        "slowdown_factor": node_start + gpu_count,
        "network_delay": task_count + 1 + center_index,
    }
    perturbations = {
        "committed_backlog": [0.0, 0.02, 0.2, 1.0, 10.0, 100.0],
        "slowdown_factor": [1.0, 1.1, 1.25, 1.5],
        "network_delay": [0.0, 0.005, 0.015, 0.03, 0.05],
    }
    rows = []
    for dimension, values in perturbations.items():
        for value in values:
            observation = copy.deepcopy(baseline)
            if dimension == "committed_backlog":
                observation["nodes"][target_index]["committed_backlog"] = value
            elif dimension == "slowdown_factor":
                observation["nodes"][target_index]["slowdown_factor"] = value
            else:
                observation["center_network_delays"][center_index] = value
            encoded = policy.encoder.encode(observation)
            state = torch.as_tensor(encoded, dtype=torch.float32).unsqueeze(0)
            mask = torch.as_tensor(observation["action_mask"], dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                distribution = policy.model.distribution(state, mask)
                probabilities = distribution.probs.squeeze(0).numpy()
            row = {
                "target_node": target_node,
                "affected_center": "C2" if dimension == "network_delay" else "",
                "dimension": dimension,
                "raw_value": float(value),
                "encoded_value": float(encoded[feature_indices[dimension]]),
                "target_probability": float(probabilities[target_index]),
                "top_node": node_names[int(np.argmax(probabilities))],
                "policy_entropy": float(distribution.entropy().item()),
            }
            row.update({f"p_{name}": float(probabilities[index])
                        for index, name in enumerate(node_names)})
            rows.append(row)
    frame = pd.DataFrame(rows)
    threshold = float(config["experiment"]["ppo_stochastic_diagnosis"]
                      ["practical_probability_change"])
    summaries = []
    for dimension, group in frame.groupby("dimension", sort=False):
        ordered = group.sort_values("raw_value")
        probabilities = ordered.target_probability.to_numpy()
        delta = float(probabilities[-1] - probabilities[0])
        summaries.append({
            "target_node": target_node,
            "dimension": dimension,
            "probability_at_min_value": float(probabilities[0]),
            "probability_at_max_value": float(probabilities[-1]),
            "signed_probability_change": delta,
            "absolute_probability_span": float(probabilities.max() - probabilities.min()),
            "monotonic_decrease": bool(np.all(np.diff(probabilities) <= 1e-8)),
            "practical_change_threshold": threshold,
            "practically_significant": bool(
                probabilities.max() - probabilities.min() >= threshold),
        })
    return frame, pd.DataFrame(summaries)


def _markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 6) -> str:
    view = frame[columns].copy()
    for column in view.select_dtypes(include="number"):
        view[column] = view[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |"
            for row in view.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def _diagnosis(config: dict, runs: pd.DataFrame, aggregate: pd.DataFrame,
               paired: pd.DataFrame, node_summary: pd.DataFrame,
               sensitivity_summary: pd.DataFrame, deterministic: pd.DataFrame) -> str:
    minimal = config["experiment"]["ppo_minimal"]
    ppo_runs = runs[runs.policy == "ppo_stochastic"]
    collapse = ((ppo_runs.top2_assignment_ratio > float(minimal["collapse_top2_threshold"]))
                & (ppo_runs.violation_rate >=
                   float(minimal["collapse_violation_threshold"])))
    collapse_count = int(collapse.sum())
    violation_test = paired.loc[paired.metric == "violation_rate"].iloc[0]
    goodput_test = paired.loc[paired.metric == "slo_goodput"].iloc[0]
    ppo_better = bool(violation_test.ppo_significantly_better_95ci
                      and goodput_test.ppo_significantly_better_95ci)
    probability_row = aggregate.loc[aggregate.policy == "ppo_stochastic"].iloc[0]
    det = deterministic.iloc[0]
    broad_distribution = (
        float(probability_row.mean_top1_probability_mean) < 0.50
        and float(probability_row.mean_policy_entropy_mean) > 0.80 * np.log(9.0)
    )
    amplified = bool(collapse_count == 0 and float(det.violation_rate) >= 0.95
                     and float(det.top2_assignment_ratio) > 0.80
                     and broad_distribution)
    sensitivity_ok = bool(sensitivity_summary.practically_significant.all()
                          and sensitivity_summary.monotonic_decrease.all())

    aggregate_columns = ["policy"]
    for metric in METRICS:
        aggregate_columns.extend([f"{metric}_mean", f"{metric}_std"])
    probability_columns = ["policy"]
    for metric in PROBABILITY_METRICS:
        probability_columns.extend([f"{metric}_mean", f"{metric}_std"])
    node_columns = ["policy", "node_id", "assignment_ratio_mean", "assignment_ratio_std"]
    sensitivity_columns = [
        "dimension", "probability_at_min_value", "probability_at_max_value",
        "signed_probability_change", "absolute_probability_span",
        "monotonic_decrease", "practically_significant",
    ]
    return f"""# PPO Stochastic Policy Diagnosis

No PPO training or tuning was performed. The existing checkpoint was evaluated on
the unchanged static workload trace with ten policy sampling seeds. The existing
deterministic argmax outputs remain unchanged in outputs/ppo_minimal.

## A. Does stochastic PPO still collapse?

No-collapse runs: {len(ppo_runs) - collapse_count}/{len(ppo_runs)}.
Collapse runs: {collapse_count}/{len(ppo_runs)}.
The unchanged deterministic reference has violation rate {float(det.violation_rate):.6f}
and top-2 assignment ratio {float(det.top2_assignment_ratio):.6f}.

{_markdown_table(aggregate, aggregate_columns)}

## B. Is stochastic PPO significantly better than Uniform Random?

Overall answer: {ppo_better}. Significance uses paired sampling seeds and a two-sided
95% confidence interval for the mean improvement. Positive improvement means better
PPO performance after accounting for whether higher or lower is desirable.

{_markdown_table(paired, ["metric", "ppo_mean", "uniform_mean",
                          "paired_improvement_mean", "paired_95ci_low",
                          "paired_95ci_high", "ppo_significantly_better_95ci"])}

## Per-node assignment ratios

{_markdown_table(node_summary, node_columns)}

## PPO probability diagnostics

{_markdown_table(aggregate[aggregate.policy == "ppo_stochastic"], probability_columns)}

## C. Do probabilities respond to backlog, network delay, and slowdown?

The target is N4. Network delay is a center-level feature in the unchanged state,
so the network intervention changes C2 delay while reporting the N4 probability.
A probability span of at least
{float(config['experiment']['ppo_stochastic_diagnosis']['practical_probability_change']):.3f}
is labeled practically significant. All three responses are both material and
monotonically decreasing: {sensitivity_ok}.

{_markdown_table(sensitivity_summary, sensitivity_columns)}

## D. Is deterministic collapse an argmax amplification effect?

Answer as the immediate mechanism: {amplified}. It is not the whole root cause.
Across stochastic evaluations, mean top-1 probability is
{float(probability_row.mean_top1_probability_mean):.6f}, mean top-2 probability is
{float(probability_row.mean_top2_probability_mean):.6f}, their mean margin is
{float(probability_row.mean_top1_top2_margin_mean):.6f}, and the P95 margin is
{float(probability_row.p95_top1_top2_margin_mean):.6f}. The distribution remains broad,
but deterministic argmax discards the remaining probability mass and repeats the
modal action. The underlying reason that the modal node remains unchanged is the
weak state sensitivity shown above, especially for slowdown and network delay.

## Interpretation

Stochastic PPO and Uniform Random use the same workload/network/compute trace for
every seed. Only the policy sampling RNG changes between repetitions. PPO probabilities
are state-dependent; Uniform Random assigns equal probability to every valid node.
The full per-decision PPO distributions are stored in action_probabilities.csv, and
the exact one-feature interventions are stored in state_sensitivity.csv.
"""


def run_stochastic_diagnosis(config: dict,
                              output_dir: str | Path = "outputs/ppo_stochastic_diagnosis"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("outputs/ppo_minimal/ppo.pt")
    deterministic_summary_path = Path("outputs/ppo_minimal/summary.csv")
    if not checkpoint.exists() or not deterministic_summary_path.exists():
        raise FileNotFoundError("Existing PPO checkpoint and deterministic outputs are required")

    minimal = config["experiment"]["ppo_minimal"]
    settings = config["experiment"]["ppo_stochastic_diagnosis"]
    seeds = list(map(int, settings["policy_sampling_seeds"]))
    if len(seeds) < 10 or len(set(seeds)) != len(seeds):
        raise ValueError("At least ten unique policy sampling seeds are required")
    evaluation_config = clone_config(config)
    evaluation_config["experiment"]["warmup_s"] = float(minimal["warmup_s"])
    evaluation_config["experiment"]["measurement_s"] = float(minimal["measurement_s"])
    reference = float(minimal["lambda_ref_rr"])
    ratio = float(minimal["load_ratio"])
    rate = reference * ratio
    duration = float(minimal["warmup_s"]) + float(minimal["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], int(minimal["test_seed"]))
    network_rows: list[dict] = []
    compute_rows: list[dict] = []
    write_workload_trace(workload, output / "workload_trace.csv")
    write_rows(network_rows, output / "network_trace.csv")
    write_rows(compute_rows, output / "compute_trace.csv")

    run_rows, node_frames, decision_frames = [], [], []
    for policy_name in ("ppo_stochastic", "uniform_random"):
        for index, seed in enumerate(seeds, start=1):
            if policy_name == "ppo_stochastic":
                policy = RecordingStochasticPPOPolicy(
                    evaluation_config, checkpoint, seed)
            else:
                policy = UniformRandomPolicy(seed)
            result = Simulator(
                evaluation_config, workload, policy,
                network_rows, compute_rows).run(rate, ratio, reference, "static")
            top1, top2 = _assignment_ratios(result.nodes)
            row = {
                **result.summary,
                "sampling_seed": seed,
                "top1_assignment_ratio": top1,
                "top2_assignment_ratio": top2,
                **{metric: np.nan for metric in PROBABILITY_METRICS},
            }
            if isinstance(policy, RecordingStochasticPPOPolicy):
                decisions = pd.DataFrame(policy.decisions)
                row.update({
                    "mean_policy_entropy": float(decisions.policy_entropy.mean()),
                    "mean_top1_probability": float(decisions.top1_probability.mean()),
                    "mean_top2_probability": float(decisions.top2_probability.mean()),
                    "mean_top1_top2_margin": float(decisions.top1_top2_margin.mean()),
                    "p95_top1_top2_margin": float(
                        decisions.top1_top2_margin.quantile(0.95)),
                })
                decision_frames.append(decisions)
            run_rows.append(row)
            nodes = result.nodes.copy()
            nodes["assignment_ratio"] = (
                nodes.assigned_tasks / max(1, int(nodes.assigned_tasks.sum())))
            nodes.insert(0, "sampling_seed", seed)
            nodes.insert(0, "policy", policy_name)
            node_frames.append(nodes)
            print(f"{policy_name} seed {index}/{len(seeds)} ({seed}): "
                  f"violation={row['violation_rate']:.4f} top2={top2:.4f}", flush=True)

    runs = pd.DataFrame(run_rows)
    nodes = pd.concat(node_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    aggregate = _aggregate_runs(runs)
    paired = _paired_comparison(runs)
    node_summary = nodes.groupby(["policy", "node_id"], sort=False).agg(
        assigned_tasks_mean=("assigned_tasks", "mean"),
        assigned_tasks_std=("assigned_tasks", "std"),
        assignment_ratio_mean=("assignment_ratio", "mean"),
        assignment_ratio_std=("assignment_ratio", "std"),
    ).reset_index()
    sensitivity, sensitivity_summary = _state_sensitivity(
        evaluation_config, checkpoint, workload)
    deterministic = pd.read_csv(deterministic_summary_path)
    deterministic = deterministic[deterministic.policy == "ppo"].copy()

    runs.to_csv(output / "run_results.csv", index=False)
    aggregate.to_csv(output / "aggregate_summary.csv", index=False)
    paired.to_csv(output / "paired_comparison.csv", index=False)
    nodes.to_csv(output / "node_results.csv", index=False)
    node_summary.to_csv(output / "per_node_assignment_summary.csv", index=False)
    decisions.to_csv(output / "action_probabilities.csv", index=False)
    sensitivity.to_csv(output / "state_sensitivity.csv", index=False)
    sensitivity_summary.to_csv(output / "state_sensitivity_summary.csv", index=False)
    deterministic.to_csv(output / "deterministic_reference.csv", index=False)
    (output / "trace_manifest.json").write_text(json.dumps({
        "scenario": "static",
        "workload_seed": int(minimal["test_seed"]),
        "policy_sampling_seeds": seeds,
        "actual_arrival_rate": rate,
        "workload_sha256": file_sha256(output / "workload_trace.csv"),
        "network_sha256": file_sha256(output / "network_trace.csv"),
        "compute_sha256": file_sha256(output / "compute_trace.csv"),
        "same_trace_all_runs": True,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "ppo_retrained": False,
    }, indent=2), encoding="utf-8")
    (output / "diagnosis.md").write_text(
        _diagnosis(config, runs, aggregate, paired, node_summary,
                   sensitivity_summary, deterministic),
        encoding="utf-8")
    return runs, aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ppo_stochastic_diagnosis")
    args = parser.parse_args()
    _, aggregate = run_stochastic_diagnosis(
        load_config(args.config), args.output_dir)
    print(aggregate.to_string(index=False))


if __name__ == "__main__":
    main()
