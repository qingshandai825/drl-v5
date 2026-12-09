"""Compare selected PPO with standard baselines on the same Combined holdout."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_ppo_checkpoint_selection import (
    DURATION, LAMBDA_REF_RR, METRICS, OUTPUT, PHASES, RATE, TEST_SEEDS, WINDOWS,
    _resolved_config, _trace_hash, paired_interval,
)
from src.experiments.global_ppo_final_combined_load_benchmark import (
    BASELINE_POLICIES, THRESHOLD, _baseline_policy, _ppo_policy,
)
from src.experiments.scenarios import build_scenario
from src.policies.queue_lyapunov_safety_filter import QueueLyapunovSafetyFilter, SafetyFilterConfig
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import file_sha256, generate_workload_trace


class GatedBatchAwareGreedy:
    """Use BatchAwareGreedy for proposal and fallback, with the same PPO gate."""

    name = "batch_aware_greedy_gate"

    def __init__(self):
        self.inner = _baseline_policy("batch_aware_greedy")
        self.filter = QueueLyapunovSafetyFilter(
            SafetyFilterConfig(mode="enforce", max_normalized_backlog=THRESHOLD))
        self.decision_log = []

    def reset(self):
        self.inner.reset()
        self.decision_log.clear()

    def select_node(self, task, simulator):
        proposed = self.inner.select_node(task, simulator)
        decision = self.filter.evaluate(
            task, simulator, proposed, (), self.inner, len(self.decision_log))
        self.decision_log.append({
            "time": decision.time, "intervened": decision.intervened,
            "action_changed": decision.executed_action != proposed,
        })
        return decision.executed_action


HEURISTICS = (*BASELINE_POLICIES, GatedBatchAwareGreedy.name)
GATED_PPO = {"static_train": "static_ppo_gate", "combined_train": "combined_ppo_gate"}


def run_seed(job):
    config_path, ppo, seed, selected = job
    torch.set_num_threads(1)
    cfg = _resolved_config(load_config(config_path))
    cfg["ppo"] = ppo
    spec = cfg["workload"]
    arrivals = generate_workload_trace(RATE, DURATION, spec["task_mix"], spec["slo_s"], seed)
    network, compute, _ = build_scenario(cfg, "combined", seed + 200000, WINDOWS)
    digest = _trace_hash(arrivals, network, compute)
    policies = [(name, 0, _baseline_policy(name)) for name in BASELINE_POLICIES]
    policies.append((GatedBatchAwareGreedy.name, 0, GatedBatchAwareGreedy()))
    for candidate in selected:
        policy = _ppo_policy(cfg, Path(candidate["path"]), "enforce", seed)
        policies.append((GATED_PPO[candidate["train"]], candidate["replica"], policy))
    rows = []
    for name, replica, policy in policies:
        result = SafeReorderGlobalSimulator(cfg, arrivals, policy, network, compute).run(
            RATE, None, LAMBDA_REF_RR, "combined")
        for phase, (start, end) in PHASES.items():
            tasks = result.tasks[result.tasks.arrival_time.between(start, end, inclusive="left")]
            decisions = [row for row in getattr(policy, "decision_log", ())
                         if start <= row["time"] < end]
            rows.append({
                "policy": name, "replica": replica, "seed": seed, "phase": phase,
                "trace_hash": digest, "arrivals": len(tasks),
                "slo_goodput": tasks.slo_met.sum() / (end - start),
                "violation_rate": 1 - tasks.slo_met.mean(),
                "p99_e2e": tasks.e2e_latency.quantile(.99),
                "max_queue_depth": result.summary["max_queue_depth"] if phase == "all" else np.nan,
                "intervention_rate": np.mean([row["intervened"] for row in decisions])
                if decisions else np.nan,
                "action_change_rate": np.mean([
                    row["action_changed"] if "action_changed" in row
                    else row["executed_action"] != row["ppo_action"]
                    for row in decisions
                ]) if decisions else np.nan,
            })
    return rows


def summarize(rows, output):
    rows.to_csv(output / "baseline_comparison_runs.csv", index=False)
    metrics = [*METRICS, "intervention_rate", "action_change_rate"]
    rows.groupby(["phase", "policy"])[metrics].mean().to_csv(output / "baseline_comparison_summary.csv")
    rows.groupby(["phase", "policy", "replica"])[metrics].mean().to_csv(
        output / "baseline_comparison_replica_summary.csv")
    whole = rows[rows.phase == "all"].assign(
        tail=lambda frame: frame.p99_e2e >= 1, queue=lambda frame: frame.max_queue_depth >= 50)
    whole.groupby("policy").agg(runs=("seed", "size"), p99_ge_1s=("tail", "sum"),
                                  max_queue_ge_50=("queue", "sum")).to_csv(
        output / "baseline_comparison_tail_summary.csv")
    paired = []
    for phase, frame in rows.groupby("phase"):
        for policy in ("combined_ppo", *GATED_PPO.values(), GatedBatchAwareGreedy.name):
            left_keys = ["seed"] if policy in HEURISTICS else ["replica", "seed"]
            left = frame[frame.policy == policy].set_index(left_keys)
            references = ("batch_aware_greedy",) if policy in HEURISTICS else (
                *HEURISTICS, "static_ppo", "combined_ppo", *GATED_PPO.values())
            for reference in references:
                if reference == policy:
                    continue
                right_rows = frame[frame.policy == reference]
                columns = ["seed"] if reference in HEURISTICS else ["replica", "seed"]
                right = right_rows.set_index(columns)
                for metric in METRICS:
                    difference = left[metric] - right[metric]
                    cells = (difference.to_numpy()[None, :] if policy in HEURISTICS
                             else difference.unstack("seed").to_numpy())
                    replicas = 1 if policy in HEURISTICS else 3
                    assert cells.shape == (replicas, len(TEST_SEEDS)) and np.isfinite(cells).all()
                    paired.append({"phase": phase, "policy": policy, "reference": reference,
                                   "metric": metric, **paired_interval(cells)})
        ppo_names = ("combined_ppo", "static_ppo", *GATED_PPO.values())
        ppo = frame[frame.policy.isin(ppo_names)]
        heuristics = frame[frame.policy.isin(("batch_aware_greedy", GatedBatchAwareGreedy.name))]
        for metric in METRICS:
            ppo_cells = ppo.pivot(index=["replica", "seed"], columns="policy", values=metric)
            heuristic_cells = heuristics.pivot(index="seed", columns="policy", values=metric)
            ppo_effect = ppo_cells.combined_ppo_gate - ppo_cells.combined_ppo
            heuristic_effect = heuristic_cells[GatedBatchAwareGreedy.name] - heuristic_cells.batch_aware_greedy
            cells = (ppo_effect - heuristic_effect).unstack("seed").to_numpy()
            assert cells.shape == (3, len(TEST_SEEDS)) and np.isfinite(cells).all()
            paired.append({"phase": phase, "policy": "gate_effect_on_ppo",
                           "reference": "gate_effect_on_batch_aware_greedy",
                           "metric": metric, **paired_interval(cells)})
            static_effect = ppo_cells.static_ppo_gate - ppo_cells.static_ppo
            cells = (ppo_effect - static_effect).unstack("seed").to_numpy()
            assert cells.shape == (3, len(TEST_SEEDS)) and np.isfinite(cells).all()
            paired.append({"phase": phase, "policy": "gate_effect_on_ppo",
                           "reference": "gate_effect_on_static_ppo",
                           "metric": metric, **paired_interval(cells)})
    pd.DataFrame(paired).to_csv(output / "baseline_comparison_paired_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    protocol = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    assert tuple(protocol["test_seeds"]) == TEST_SEEDS and protocol["rate"] == RATE
    original = pd.read_csv(args.output / "test_runs.csv").query("policy == 'selected'").copy()
    original["policy"] = original.train.map({"static_train": "static_ppo", "combined_train": "combined_ppo"})
    selected = pd.read_csv(args.output / "selected_summary.csv")
    assert set(selected.train) == set(GATED_PPO)
    assert all(sorted(group.replica) == [1, 2, 3] for _, group in selected.groupby("train"))
    for checkpoint in selected.itertuples():
        assert file_sha256(checkpoint.path) == checkpoint.sha256
    jobs = [(args.config, protocol["ppo"], seed, selected.to_dict("records")) for seed in TEST_SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        new_rows = []
        for index, result in enumerate(pool.map(run_seed, jobs), start=1):
            new_rows.extend(result)
            print(f"Holdout baselines and gate: {index}/{len(jobs)}", flush=True)
    new = pd.DataFrame(new_rows)
    columns = new.columns.drop(["intervention_rate", "action_change_rate"])
    rows = pd.concat([original[columns], new], ignore_index=True)
    assert len(rows) == 170 * len(PHASES) and set(rows.seed) == set(TEST_SEEDS)
    assert rows.groupby("seed").trace_hash.nunique().eq(1).all()
    assert rows.groupby(["seed", "phase"]).arrivals.nunique().eq(1).all()
    summarize(rows, args.output)


if __name__ == "__main__":
    main()
