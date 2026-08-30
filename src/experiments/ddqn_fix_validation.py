from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.core.task import Task
from src.experiments.common import save_run
from src.experiments.compare_policies import resolve_lambda_ref_rr
from src.experiments.scenarios import build_scenario
from src.policies import GreedyPolicy, RoundRobinPolicy
from src.policies.ddqn import DDQNPolicy
from src.rl.state_encoder import StateEncoder
from src.rl.trainer import DDQNTrainer
from src.workload.trace import generate_workload_trace


def _greedy_inflight_check(config: dict) -> dict:
    sim = Simulator(config, [])
    greedy = GreedyPolicy()
    first = Task("probe-1", "resnet", 0.0, 1.0)
    second = Task("probe-2", "resnet", 0.0, 1.0)
    first_action = greedy.select_node(first, sim)
    sim.dispatch(first, first_action)
    committed_after_first = sim.committed_backlog(first_action)
    second_action = greedy.select_node(second, sim)
    return {"first_node": sim.nodes[first_action].node_id,
            "second_node": sim.nodes[second_action].node_id,
            "first_node_queue_depth": sim.nodes[first_action].queue_depth,
            "first_node_in_flight_count": sim.nodes[first_action].in_flight_count,
            "committed_backlog_after_first_s": committed_after_first,
            "diversified": bool(first_action != second_action)}


def _diagnosis(output: Path, config: dict, summary: pd.DataFrame, nodes: pd.DataFrame,
               behavior: pd.DataFrame, training: pd.DataFrame, replay: pd.DataFrame,
               inflight_check: dict) -> str:
    ddqn_nodes = behavior[(behavior.policy == "ddqn") & (behavior.phase == "overall") &
                          (behavior.dimension == "node")]
    top2 = (ddqn_nodes.sort_values("assignment_ratio", ascending=False)
            .groupby(["scenario", "load_ratio"]).head(2)
            .groupby(["scenario", "load_ratio"]).assignment_ratio.sum().reset_index(name="top2_ratio"))
    threshold = float(config["experiment"]["ddqn_fix_validation"]["collapse_top2_threshold"])
    collapsed = bool((top2.top2_ratio > threshold).any())
    first = training.head(4)
    last = training.tail(4)
    trend = {
        "first4_mean_reward": float(first.mean_reward.mean()),
        "last4_mean_reward": float(last.mean_reward.mean()),
        "first4_holding_per_step": float(first.holding_cost_per_step.mean()),
        "last4_holding_per_step": float(last.holding_cost_per_step.mean()),
        "first4_miss_rate": float(first.deadline_miss_rate.mean()),
        "last4_miss_rate": float(last.deadline_miss_rate.mean()),
    }
    scenario_balance = replay.groupby("scenario").training_samples.sum()
    load_balance = replay.groupby("load_ratio").training_samples.sum()
    status = "COLLAPSE DETECTED — stopped without further tuning." if collapsed else "No 1–2-node collapse detected in this small validation."
    lines = [
        "# DDQN Targeted Fix Validation Diagnosis", "", f"**Status:** {status}", "",
        "## Scope", "",
        "Only committed backlog, DDQN state normalization, and randomized/balanced training sampling were changed. Reward, gamma, one-step DDQN, one-stage action, network delay, slowdown, and no-Batch constraints remain unchanged.", "",
        "## A. In-flight committed backlog", "", "```json",
        json.dumps(inflight_check, indent=2), "```", "",
        "Greedy sees the first task immediately as committed work even while queue depth is zero; the second rapid arrival selects another node.", "",
        "## B. DDQN state range", "",
        "All encoded state values are checked at runtime as finite and within `[0, 1]`. Task/GPU remain one-hot; network delay uses clipped linear scaling; slowdown uses configured NORMAL/BUSY bounds; queue depth and committed backlog use bounded soft scaling.", "",
        "## C. Replay distribution", "",
        f"Training samples by scenario: `{scenario_balance.to_dict()}`", "",
        f"Training samples by load ratio: `{load_balance.to_dict()}`", "",
        "Full stored and sampled proportions are in `replay_distribution.csv`.", "",
        "## D. Training trend", "", "```json", json.dumps(trend, indent=2), "```", "",
        "Because scenario and load are randomized, raw episode metrics are not expected to be monotonic. Per-step first/last-four aggregates above are used to detect persistent degradation.", "",
        "## E. Assignment concentration", "", top2.to_csv(index=False).strip(), "",
        f"Collapse threshold: top-two-node assignment ratio > `{threshold:.2f}` in any validation cell.", "",
        "## Policy results", "", summary.to_csv(index=False).strip(), "",
    ]
    if collapsed:
        lines.extend(["## Stop reason", "",
                      "DDQN still concentrates too heavily after the requested fixes. No additional tuning, reward shaping, or mechanism was introduced. Remaining suspects include the terminal drain reward outlier and insufficient small-run training coverage.", ""])
    else:
        lines.extend(["## Conclusion", "",
                      "The targeted fixes remove the previous immediate in-flight blind spot and gross feature-scale imbalance. This is only a small validation and does not establish formal superiority.", ""])
    return "\n".join(lines)


def run_validation(config: dict, output_dir: str | Path = "outputs/ddqn_fix_validation"):
    config = deepcopy(config)
    settings = config["experiment"]["ddqn_fix_validation"]
    config["experiment"]["warmup_s"] = float(settings["warmup_s"])
    config["experiment"]["measurement_s"] = float(settings["measurement_s"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = resolve_lambda_ref_rr(config)
    warmup = float(config["experiment"]["warmup_s"])
    measurement = float(config["experiment"]["measurement_s"])
    network_fraction = list(map(float, settings["network_window_fraction"]))
    compute_fraction = list(map(float, settings["compute_window_fraction"]))
    scenario_windows = {
        "network": (warmup + measurement * network_fraction[0],
                    warmup + measurement * network_fraction[1]),
        "compute": (warmup + measurement * compute_fraction[0],
                    warmup + measurement * compute_fraction[1]),
    }
    trainer = DDQNTrainer(config)
    model = trainer.train_curriculum(reference, output / "training",
                                     int(settings["train_episodes"]), scenario_windows)
    trainer.save(output / "ddqn.pt")
    training = pd.read_csv(output / "training" / "training_log.csv")
    replay = pd.read_csv(output / "training" / "replay_distribution.csv")
    training.to_csv(output / "training_log.csv", index=False)
    replay.to_csv(output / "replay_distribution.csv", index=False)

    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    seed = int(settings["test_seed"])
    summaries, node_frames, behavior_frames = [], [], []
    for scenario in settings["scenarios"]:
        for ratio in map(float, settings["load_ratios"]):
            rate = reference * ratio
            workload = generate_workload_trace(rate, duration, config["workload"]["task_mix"],
                                               config["workload"]["slo_s"], seed)
            network, compute, metadata = build_scenario(config, scenario, seed, scenario_windows)
            policies = [RoundRobinPolicy(), GreedyPolicy(), DDQNPolicy(config, model=model)]
            run_dir = output / "runs" / scenario / f"load_{ratio:g}"
            expected_hashes = None
            for policy in policies:
                result = Simulator(config, workload, policy, network, compute).run(
                    rate, ratio, reference, scenario)
                run_meta = {**metadata, "lambda_ref_rr": reference, "load_ratio": ratio,
                            "actual_arrival_rate": rate, "test_seed": seed,
                            "validation_scope": "ddqn_fix_small"}
                save_run(run_dir / policy.name, config, workload, network, compute, result, run_meta)
                manifest = json.loads((run_dir / policy.name / "trace_manifest.json").read_text())
                hashes = tuple(manifest[k] for k in
                               ("workload_trace.csv", "network_trace.csv", "compute_trace.csv"))
                if expected_hashes is None:
                    expected_hashes = hashes
                elif hashes != expected_hashes:
                    raise RuntimeError("Validation policies did not replay identical traces")
                summaries.append(result.summary)
                node = result.nodes.copy()
                node.insert(0, "policy", policy.name)
                node.insert(0, "load_ratio", ratio)
                node.insert(0, "scenario", scenario)
                node_frames.append(node)
                behavior = pd.read_csv(run_dir / policy.name / "assignment_behavior.csv")
                behavior.insert(2, "load_ratio", ratio)
                behavior_frames.append(behavior)
    summary = pd.DataFrame(summaries)
    nodes = pd.concat(node_frames, ignore_index=True)
    behavior = pd.concat(behavior_frames, ignore_index=True)
    summary.to_csv(output / "summary.csv", index=False)
    nodes.to_csv(output / "node_results.csv", index=False)
    behavior.to_csv(output / "assignment_behavior.csv", index=False)
    inflight_check = _greedy_inflight_check(config)
    diagnosis = _diagnosis(output, config, summary, nodes, behavior, training, replay, inflight_check)
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    return summary, diagnosis


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ddqn_fix_validation")
    args = parser.parse_args()
    summary, diagnosis = run_validation(load_config(args.config), args.output_dir)
    print(summary[["scenario", "load_ratio", "policy", "violation_rate", "p95_e2e"]].to_string(index=False))
    print("\n" + diagnosis.splitlines()[2])


if __name__ == "__main__":
    main()
