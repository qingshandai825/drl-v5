from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.ppo_dynamic_diagnosis import _aggregate, _assignment_ratios, _markdown_table
from src.experiments.ppo_nodewise_dynamic import RecordingNodeWisePPOPolicy
from src.experiments.ppo_stochastic_diagnosis import UniformRandomPolicy
from src.experiments.scenarios import build_scenario
from src.policies.greedy import GreedyPolicy
from src.policies.least_queue import LeastQueuePolicy
from src.policies.round_robin import RoundRobinPolicy
from src.rl.ppo_nodewise_trainer import NodeWiseDynamicPPOTrainer
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, generate_workload_trace, write_workload_trace


POLICIES = ("rr", "least_queue", "greedy", "uniform_random", "ppo_nodewise")
CORE_METRICS = [
    "violation_rate", "slo_goodput", "mean_e2e", "p95_e2e", "p99_e2e",
    "mean_queue_wait", "throughput", "mean_utilization", "max_queue_depth",
    "mean_queue_depth", "top1_assignment_ratio", "top2_assignment_ratio",
    "policy_entropy",
]


class FormalTrainer(NodeWiseDynamicPPOTrainer):
    def train_formal(self, output: Path) -> list[Path]:
        settings = self.config["experiment"]["formal_nodewise_ppo"]
        reference = float(settings["lambda_ref_rr"])
        combos = [(str(s), float(r)) for s in settings["train_scenarios"]
                  for r in settings["train_load_ratios"]]
        repeats = int(settings["train_repeats_per_combination"])
        windows = {
            "network": list(map(float, settings["train_network_window"])),
            "compute": list(map(float, settings["train_compute_window"])),
        }
        self._initialize()
        rows, plan, candidates = [], [], []
        rollout_index = 0
        for cycle in range(1, repeats + 1):
            order = self.rng.permutation(len(combos))
            for position in order:
                rollout_index += 1
                scenario, ratio = combos[int(position)]
                workload_seed = int(settings["train_workload_seed_start"]) + rollout_index - 1
                disturbance_seed = int(settings["train_disturbance_seed_start"]) + rollout_index - 1
                rollout, _ = self._collect_dynamic_rollout(
                    reference * ratio, workload_seed, scenario, disturbance_seed,
                    windows, rollout_index)
                update = self._update(rollout)
                self.total_steps += len(rollout.rewards)
                rows.append({
                    "cycle": cycle, "rollout": rollout_index,
                    "scenario": scenario, "load_ratio": ratio,
                    "arrival_rate": reference * ratio,
                    "workload_seed": workload_seed,
                    "disturbance_seed": disturbance_seed,
                    "total_steps": self.total_steps,
                    "rollout_steps": len(rollout.rewards),
                    "mean_reward": float(rollout.rewards.mean()),
                    "holding_cost_per_step": rollout.holding_cost / len(rollout.rewards),
                    "deadline_miss_rate": rollout.deadline_misses / len(rollout.rewards),
                    **update, "mean_delta_t": float(rollout.delta_ts.mean()),
                    "mean_gamma_k": float(np.exp(
                        -float(self.params["rho"]) * rollout.delta_ts).mean()),
                    "bootstrap_value": rollout.next_value,
                    "terminated": False, "truncated": True,
                })
                plan.append({
                    "cycle": cycle, "rollout": rollout_index,
                    "scenario": scenario, "load_ratio": ratio,
                    "workload_seed": workload_seed,
                    "disturbance_seed": disturbance_seed,
                })
                print(f"Formal train {rollout_index}/{len(combos)*repeats}: "
                      f"{scenario} load={ratio:.2f} reward={rows[-1]['mean_reward']:.4f}",
                      flush=True)
            candidate = output / "candidates" / f"cycle_{cycle}.pt"
            self.save(candidate)
            candidates.append(candidate)
        self.training_log = pd.DataFrame(rows)
        self.training_log.to_csv(output / "training_log.csv", index=False)
        (output / "train_seed_manifest.json").write_text(json.dumps({
            "random_mixed_not_block_training": True,
            "combinations": len(combos), "repeats_per_combination": repeats,
            "scenario_load_counts": {
                f"{scenario}:{ratio:.2f}": repeats for scenario, ratio in combos},
            "rollouts": plan,
        }, indent=2), encoding="utf-8")
        return candidates


def _validate_candidates(config: dict, candidates: list[Path], output: Path) -> Path:
    settings = config["experiment"]["formal_nodewise_ppo"]
    reference = float(settings["lambda_ref_rr"])
    combos = [(str(s), float(r)) for s in settings["train_scenarios"]
              for r in settings["train_load_ratios"]]
    repeats = int(settings["validation_repeats_per_combination"])
    windows = {
        "network": list(map(float, settings["train_network_window"])),
        "compute": list(map(float, settings["train_compute_window"])),
    }
    plan = []
    index = 0
    for repeat in range(repeats):
        for scenario, ratio in combos:
            index += 1
            plan.append({
                "repeat": repeat + 1, "scenario": scenario, "load_ratio": ratio,
                "workload_seed": int(settings["validation_workload_seed_start"]) + index - 1,
                "disturbance_seed": int(settings["validation_disturbance_seed_start"]) + index - 1,
            })
    rows = []
    for candidate_index, candidate in enumerate(candidates, start=1):
        trainer = NodeWiseDynamicPPOTrainer(config, seed=int(config["seed"]))
        trainer._initialize()
        payload = torch.load(candidate, map_location="cpu", weights_only=True)
        trainer.model.load_state_dict(payload["model"])
        torch.manual_seed(424242)
        for rollout_index, item in enumerate(plan, start=1):
            rollout, _ = trainer._collect_dynamic_rollout(
                reference * item["load_ratio"], item["workload_seed"],
                item["scenario"], item["disturbance_seed"], windows, rollout_index)
            rows.append({
                "candidate_cycle": candidate_index, **item,
                "mean_reward": float(rollout.rewards.mean()),
                "holding_cost_per_step": rollout.holding_cost / len(rollout.rewards),
                "deadline_miss_rate": rollout.deadline_misses / len(rollout.rewards),
            })
        print(f"Validated candidate cycle {candidate_index}/{len(candidates)}", flush=True)
    validation = pd.DataFrame(rows)
    validation.to_csv(output / "validation_log.csv", index=False)
    scores = validation.groupby("candidate_cycle").agg(
        mean_reward=("mean_reward", "mean"),
        deadline_miss_rate=("deadline_miss_rate", "mean")).reset_index()
    best_cycle = int(scores.sort_values(
        ["mean_reward", "deadline_miss_rate"], ascending=[False, True]).iloc[0].candidate_cycle)
    best = candidates[best_cycle - 1]
    torch.save(torch.load(best, map_location="cpu", weights_only=True),
               output / "final_policy.pt")
    (output / "validation_seed_manifest.json").write_text(json.dumps({
        "selection_rule": "highest mean validation reward; tie-break lower deadline miss rate",
        "validation_repeats_per_combination": repeats,
        "test_seeds_accessed": False, "plan": plan,
        "candidate_scores": scores.to_dict("records"),
        "selected_cycle": best_cycle,
    }, indent=2), encoding="utf-8")
    return output / "final_policy.pt"


def _policy(name: str, config: dict, checkpoint: Path, sampling_seed: int):
    if name == "rr":
        return RoundRobinPolicy()
    if name == "least_queue":
        return LeastQueuePolicy()
    if name == "greedy":
        return GreedyPolicy()
    if name == "uniform_random":
        return UniformRandomPolicy(sampling_seed)
    return RecordingNodeWisePPOPolicy(config, checkpoint, sampling_seed)


def _formal_sweep(config: dict, checkpoint: Path, output: Path):
    settings = config["experiment"]["formal_nodewise_ppo"]
    reference = float(settings["lambda_ref_rr"])
    eval_config = clone_config(config)
    duration = (float(eval_config["experiment"]["warmup_s"])
                + float(eval_config["experiment"]["measurement_s"]))
    env_seeds = list(map(int, settings["test_environment_seeds"]))
    policy_seeds = list(map(int, settings["test_policy_sampling_seeds"]))
    windows = {
        "network": list(map(float, settings["test_network_window"])),
        "compute": list(map(float, settings["test_compute_window"])),
    }
    workloads, dynamics, trace_rows = {}, {}, []
    trace_dir = output / "formal_traces"
    for ratio in map(float, settings["test_load_ratios"]):
        rate = reference * ratio
        for env_seed in env_seeds:
            workload = generate_workload_trace(
                rate, duration, config["workload"]["task_mix"],
                config["workload"]["slo_s"], env_seed)
            workloads[(ratio, env_seed)] = workload
            path = trace_dir / f"load_{ratio:.2f}" / f"env_{env_seed}" / "workload.csv"
            write_workload_trace(workload, path)
            trace_rows.append({"load_ratio": ratio, "environment_seed": env_seed,
                               "kind": "workload", "sha256": file_sha256(path)})
            for scenario in settings["train_scenarios"]:
                disturbance_seed = env_seed + 200000
                network, compute, _ = build_scenario(
                    eval_config, str(scenario), disturbance_seed, windows)
                dynamics[(scenario, env_seed)] = (network, compute)
                for kind, data in (("network", network), ("compute", compute)):
                    dpath = trace_dir / f"scenario_{scenario}" / f"env_{env_seed}" / f"{kind}.csv"
                    if not dpath.exists():
                        write_rows(data, dpath)
                    trace_rows.append({
                        "load_ratio": ratio, "scenario": scenario,
                        "environment_seed": env_seed, "kind": kind,
                        "sha256": file_sha256(dpath),
                    })
    rows, node_frames = [], []
    for scenario in map(str, settings["train_scenarios"]):
        for ratio in map(float, settings["test_load_ratios"]):
            rate = reference * ratio
            for seed_index, env_seed in enumerate(env_seeds):
                workload = workloads[(ratio, env_seed)]
                network, compute = dynamics[(scenario, env_seed)]
                sampling_seed = policy_seeds[seed_index]
                for name in POLICIES:
                    policy = _policy(name, eval_config, checkpoint, sampling_seed)
                    result = Simulator(
                        eval_config, workload, policy, network, compute
                    ).run(rate, ratio, reference, scenario)
                    top1, top2 = _assignment_ratios(result.nodes)
                    entropy = (policy.mean_policy_entropy
                               if name == "ppo_nodewise" else np.nan)
                    rows.append({
                        **result.summary, "policy": name, "scenario": scenario,
                        "load_ratio": ratio, "environment_seed": env_seed,
                        "policy_sampling_seed": (
                            sampling_seed if name in ("uniform_random", "ppo_nodewise")
                            else np.nan),
                        "top1_assignment_ratio": top1,
                        "top2_assignment_ratio": top2,
                        "policy_entropy": entropy,
                    })
                    nodes = result.nodes.copy()
                    nodes["assignment_ratio"] = (
                        nodes.assigned_tasks / max(1, nodes.assigned_tasks.sum()))
                    nodes.insert(0, "environment_seed", env_seed)
                    nodes.insert(0, "load_ratio", ratio)
                    nodes.insert(0, "scenario", scenario)
                    nodes.insert(0, "policy", name)
                    node_frames.append(nodes)
            print(f"Formal sweep {scenario} load={ratio:.2f} complete", flush=True)
    runs = pd.DataFrame(rows)
    nodes = pd.concat(node_frames, ignore_index=True)
    aggregate = _aggregate(
        runs, ["scenario", "load_ratio", "policy"], CORE_METRICS)
    node_summary = _aggregate(
        nodes, ["scenario", "load_ratio", "policy", "node_id"],
        ["assigned_tasks", "assignment_ratio", "utilization",
         "mean_queue_depth", "max_queue_depth"])
    paired_rows = []
    paired_metrics = ["violation_rate", "slo_goodput", "p95_e2e",
                      "p99_e2e", "mean_queue_wait"]
    for (scenario, ratio), group in runs.groupby(["scenario", "load_ratio"]):
        pivot = group.pivot(index="environment_seed", columns="policy")
        for baseline in ("rr", "least_queue", "greedy"):
            for metric in paired_metrics:
                difference = (pivot[(metric, "ppo_nodewise")]
                              - pivot[(metric, baseline)])
                half = 2.262 * difference.std(ddof=1) / np.sqrt(len(difference))
                paired_rows.append({
                    "scenario": scenario, "load_ratio": ratio,
                    "baseline": baseline, "metric": metric,
                    "mean_difference_ppo_minus_baseline": float(difference.mean()),
                    "ci95": float(half),
                    "ci95_low": float(difference.mean() - half),
                    "ci95_high": float(difference.mean() + half),
                })
    paired = pd.DataFrame(paired_rows)
    runs.to_csv(output / "sweep_runs.csv", index=False)
    aggregate.to_csv(output / "sweep_summary.csv", index=False)
    nodes.to_csv(output / "sweep_node_results.csv", index=False)
    node_summary.to_csv(output / "sweep_node_summary.csv", index=False)
    paired.to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame(trace_rows).to_csv(output / "test_trace_manifest.csv", index=False)
    return runs, aggregate, nodes, paired


def _monitor_process(simulator: Simulator, interval: float, rows: list[dict]):
    while float(simulator.env.now) < simulator.measurement_end:
        yield simulator.env.timeout(min(
            interval, simulator.measurement_end - float(simulator.env.now)))
        now = float(simulator.env.now)
        if now >= simulator.warmup_s:
            rows.append({
                "simulation_time": now,
                "measurement_time": now - simulator.warmup_s,
                "unfinished_tasks": int(simulator.active_tasks),
                "committed_backlog": float(sum(
                    simulator.committed_backlog(i)
                    for i in range(len(simulator.nodes)))),
            })


def _run_monitored(config: dict, workload: list, policy, network: list,
                   compute: list, rate: float, reference: float,
                   interval: float):
    simulator = Simulator(config, workload, policy, network, compute)
    monitoring = []
    simulator.env.process(_monitor_process(simulator, interval, monitoring))
    result = simulator.run(rate, rate / reference, reference, "combined")
    frame = pd.DataFrame(monitoring)
    latter = frame[frame.measurement_time >= float(config["experiment"]["measurement_s"]) / 2]
    queue_slope = float(np.polyfit(
        latter.measurement_time, latter.unfinished_tasks, 1)[0])
    backlog_slope = float(np.polyfit(
        latter.measurement_time, latter.committed_backlog, 1)[0])
    return result, frame, queue_slope, backlog_slope


def _msl_scan(config: dict, checkpoint: Path, output: Path):
    settings = config["experiment"]["formal_nodewise_ppo"]
    reference = float(settings["lambda_ref_rr"])
    rates = np.arange(
        float(settings["msl_start_rate"]),
        float(settings["msl_max_rate"]) + 0.1,
        float(settings["msl_step_rate"]))
    env_seeds = list(map(int, settings["msl_environment_seeds"]))
    policy_seeds = list(map(int, settings["msl_policy_sampling_seeds"]))
    interval = float(settings["msl_monitor_interval_s"])
    eval_config = clone_config(config)
    duration = (float(eval_config["experiment"]["warmup_s"])
                + float(eval_config["experiment"]["measurement_s"]))
    windows = {
        "network": list(map(float, settings["test_network_window"])),
        "compute": list(map(float, settings["test_compute_window"])),
    }
    rows, monitor_frames = [], []
    for rate in rates:
        for seed_index, env_seed in enumerate(env_seeds):
            workload = generate_workload_trace(
                float(rate), duration, config["workload"]["task_mix"],
                config["workload"]["slo_s"], env_seed)
            network, compute, _ = build_scenario(
                eval_config, "combined", env_seed + 300000, windows)
            sampling_seed = policy_seeds[seed_index]
            for name in POLICIES:
                policy = _policy(name, eval_config, checkpoint, sampling_seed)
                result, monitoring, queue_slope, backlog_slope = _run_monitored(
                    eval_config, workload, policy, network, compute,
                    float(rate), reference, interval)
                rows.append({
                    **result.summary, "policy": name,
                    "arrival_rate": float(rate), "load_ratio": float(rate) / reference,
                    "environment_seed": env_seed,
                    "queue_growth_slope": queue_slope,
                    "normalized_queue_growth_rate": queue_slope / float(rate),
                    "committed_backlog_growth_slope": backlog_slope,
                })
                monitoring.insert(0, "environment_seed", env_seed)
                monitoring.insert(0, "arrival_rate", float(rate))
                monitoring.insert(0, "policy", name)
                monitor_frames.append(monitoring)
        print(f"MSL combined rate={rate:.0f} complete", flush=True)
    runs = pd.DataFrame(rows)
    curve = _aggregate(
        runs, ["arrival_rate", "load_ratio", "policy"],
        ["violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
         "queue_growth_slope", "normalized_queue_growth_rate",
         "committed_backlog_growth_slope", "mean_utilization"])
    violation_limit = float(settings["msl_violation_threshold"])
    growth_limit = float(settings["msl_normalized_queue_growth_threshold"])
    curve["sustainable"] = (
        (curve.violation_rate_mean <= violation_limit)
        & (curve.normalized_queue_growth_rate_ci95_high <= growth_limit))
    summaries = []
    for policy, group in curve.groupby("policy", sort=False):
        group = group.sort_values("arrival_rate")
        sustainable = group[group.sustainable]
        if sustainable.empty:
            summaries.append({
                "policy": policy, "MSL_tasks_per_second": np.nan,
                "MSL_load_ratio": np.nan, "violation_at_MSL": np.nan,
                "queue_growth_at_MSL": np.nan,
                "next_failed_rate": float(group.arrival_rate.min()),
                "failure_reason": "no sustainable scanned rate",
            })
            continue
        last = sustainable.iloc[-1]
        failed = group[group.arrival_rate > last.arrival_rate]
        next_failed = failed.iloc[0] if len(failed) else None
        reasons = []
        if next_failed is not None:
            if next_failed.violation_rate_mean > violation_limit:
                reasons.append("violation_rate")
            if next_failed.normalized_queue_growth_rate_ci95_high > growth_limit:
                reasons.append("queue_growth")
        summaries.append({
            "policy": policy,
            "MSL_tasks_per_second": float(last.arrival_rate),
            "MSL_load_ratio": float(last.load_ratio),
            "violation_at_MSL": float(last.violation_rate_mean),
            "queue_growth_at_MSL": float(last.normalized_queue_growth_rate_mean),
            "next_failed_rate": (
                float(next_failed.arrival_rate) if next_failed is not None else np.nan),
            "failure_reason": "+".join(reasons) if reasons else "not failed in scan",
        })
    summary = pd.DataFrame(summaries)
    runs.to_csv(output / "msl_runs.csv", index=False)
    curve.to_csv(output / "msl_load_curves.csv", index=False)
    summary.to_csv(output / "policy_msl_summary.csv", index=False)
    pd.concat(monitor_frames, ignore_index=True).to_csv(
        output / "msl_queue_backlog_timeseries.csv", index=False)
    return runs, curve, summary


def _formal_report(aggregate: pd.DataFrame, paired: pd.DataFrame,
                   curve: pd.DataFrame, msl: pd.DataFrame) -> str:
    ppo = aggregate[aggregate.policy == "ppo_nodewise"]
    stable = bool(not (
        (ppo.top2_assignment_ratio_mean > 0.80)
        & (ppo.violation_rate_mean >= 0.95)).any())
    rr_violation = paired[(paired.baseline == "rr")
                          & (paired.metric == "violation_rate")].copy()
    advantage_expands = bool(
        rr_violation.groupby("scenario").apply(
            lambda group: group.sort_values("load_ratio")
            .mean_difference_ppo_minus_baseline.iloc[-1]
            < group.sort_values("load_ratio")
            .mean_difference_ppo_minus_baseline.iloc[0]).all())
    heuristic_gaps = paired[
        paired.baseline.isin(["least_queue", "greedy"])
        & paired.metric.isin(["violation_rate", "p99_e2e"])
    ]
    weaker = heuristic_gaps[
        heuristic_gaps.mean_difference_ppo_minus_baseline > 0]
    ppo_msl = float(msl.loc[
        msl.policy == "ppo_nodewise", "MSL_tasks_per_second"].iloc[0])
    best_simple = float(msl[
        msl.policy.isin(["rr", "least_queue", "greedy"])
    ].MSL_tasks_per_second.max())
    capacity_improved = ppo_msl > best_simple
    key = aggregate[aggregate.policy.isin(POLICIES)]
    key_columns = [
        "scenario", "load_ratio", "policy",
        "violation_rate_mean", "violation_rate_ci95",
        "slo_goodput_mean", "slo_goodput_ci95",
        "p95_e2e_mean", "p99_e2e_mean", "mean_queue_wait_mean",
        "mean_utilization_mean", "max_queue_depth_mean",
        "top1_assignment_ratio_mean", "top2_assignment_ratio_mean",
        "policy_entropy_mean",
    ]
    return f"""# Formal Node-wise PPO Report

## Frozen design and statistical protocol

The final checkpoint was selected only by independent validation reward. Test seeds
were unavailable during training and model selection. Every scenario/load cell uses
ten paired environment seeds; all policies share workload, network, and compute traces.
PPO is stochastic with a fixed sampling seed per environment seed. Measurement-to-Drain
semantics are unchanged. No result-driven tuning was performed.

## Required conclusions

1. Node-wise PPO remains stable across all four scenarios: **{stable}**.
2. PPO's violation-rate advantage over RR expands from the lowest to highest tested
   load in every scenario: **{advantage_expands}**.
3. Least Queue / Greedy gaps are retained honestly in paired_comparisons.csv.
4. Network, compute, and combined effects are visible by comparing each policy against
   its static row at the same load in sweep_summary.csv.
5. Policy-specific load knees are defined by the preregistered MSL rule below.
6. Combined policy MSL values are reported in policy_msl_summary.csv.
7. PPO exceeds the best simple-policy MSL: **{capacity_improved}**
   (PPO {ppo_msl:.1f} tasks/s; best simple policy {best_simple:.1f} tasks/s).
8. PPO is weaker than Least Queue or Greedy in **{len(weaker)}** tested
   scenario/load/metric paired cells (violation or P99); these rows are not removed.
9. These are frozen-test results; no algorithm change follows this report.

## Scenario x load performance (mean and 95% CI half-width)

{_markdown_table(key, key_columns)}

## Paired PPO differences versus RR / Least Queue / Greedy

PPO-minus-baseline is used. Negative is better for violation/tail/wait; positive is
better for SLO goodput.

{_markdown_table(paired, ["scenario", "load_ratio", "baseline", "metric",
                          "mean_difference_ppo_minus_baseline", "ci95",
                          "ci95_low", "ci95_high"])}

## Combined Maximum Sustainable Load

MSL is policy-specific sustainable capacity, not physical cluster saturation.
Sustainable means mean violation <= 5% and the 95% CI upper bound of normalized
late-measurement queue growth <= the preregistered threshold.

{_markdown_table(msl, ["policy", "MSL_tasks_per_second", "MSL_load_ratio",
                       "violation_at_MSL", "queue_growth_at_MSL",
                       "next_failed_rate", "failure_reason"])}

## Combined load curves

{_markdown_table(curve, ["arrival_rate", "policy", "violation_rate_mean",
                         "slo_goodput_mean", "p95_e2e_mean", "p99_e2e_mean",
                         "normalized_queue_growth_rate_mean",
                         "normalized_queue_growth_rate_ci95_high",
                         "mean_utilization_mean", "sustainable"])}

The experiment stops here. It does not enter Batch, attention, counterfactual reward,
or any other enhancement study.
"""


def run_formal(config: dict,
               output_dir: str | Path = "outputs/formal_nodewise_ppo") -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trainer = FormalTrainer(config)
    candidates = trainer.train_formal(output)
    checkpoint = _validate_candidates(config, candidates, output)
    sweep_runs, aggregate, nodes, paired = _formal_sweep(
        config, checkpoint, output)
    msl_runs, curve, msl = _msl_scan(config, checkpoint, output)
    (output / "formal_report.md").write_text(
        _formal_report(aggregate, paired, curve, msl), encoding="utf-8")
    settings = config["experiment"]["formal_nodewise_ppo"]
    (output / "formal_manifest.json").write_text(json.dumps({
        "final_checkpoint": str(checkpoint),
        "final_checkpoint_sha256": file_sha256(checkpoint),
        "algorithm_frozen": True, "test_driven_tuning": False,
        "test_environment_seeds": list(settings["test_environment_seeds"]),
        "msl_environment_seeds": list(settings["msl_environment_seeds"]),
        "measurement_to_drain_unchanged": True,
        "ddqn_retrained": False,
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/formal_nodewise_ppo")
    args = parser.parse_args()
    run_formal(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
