from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


RATE = 260.0
HORIZONS = (24, 48, 72)
REPLICAS = (1, 2, 3)
INITIALIZATION_SEEDS = {1: 20260831, 2: 20260832, 3: 20260833}
TRAIN_SEED_START = 78001
VALIDATION_SEEDS = (79001, 79002, 79003)
VALIDATION_CADENCE = 6
REFERENCE_CHECKPOINT = Path(
    "outputs/global_ppo_actor_sanity/ppo_lower_entropy_plus_lr_best.pt")


def _config(base: dict, reference_checkpoint: Path):
    payload = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
    cfg = clone_config(base)
    cfg["ppo"].update(copy.deepcopy(payload["ppo"]))
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    return cfg, payload["ppo"]


def _eval_config(config: dict):
    cfg = clone_config(config)
    cfg["experiment"]["warmup_s"] = 2.0
    cfg["experiment"]["measurement_s"] = 8.0
    return cfg, 10.0, {"network": [3.0, 7.0], "compute": [3.0, 7.0]}


def validate(config: dict, model) -> dict:
    cfg, duration, windows = _eval_config(config)
    rows, all_probabilities, all_actions = [], [], []
    alpha = float(cfg["reward"]["alpha"])
    beta = float(cfg["reward"]["beta"])
    for seed in VALIDATION_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(
            cfg, "combined", seed + 200000, windows)
        policy = GlobalBatchAwarePPOPolicy(
            cfg, model=model, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration)
        result = SafeReorderGlobalSimulator(
            cfg, workload, policy, network, compute).run(RATE, None, 180.0, "combined")
        records = [record for record in policy.records if record["measurement_eligible"]]
        all_probabilities.extend(record["probabilities"] for record in records)
        all_actions.extend(record["chosen_node_index"] for record in records)
        rows.append({
            "seed": seed,
            "episodic_return": -alpha * result.holding_cost - beta * result.deadline_misses,
            "slo_goodput": result.summary["slo_goodput"],
            "violation_rate": result.summary["violation_rate"],
            "p99_e2e": result.summary["p99_e2e"],
            "mean_queue_wait": result.summary["mean_queue_wait"],
            "mean_queue_depth": result.summary["mean_queue_depth"],
        })
    frame = pd.DataFrame(rows)
    probabilities = np.asarray(all_probabilities)
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    ordered = np.sort(probabilities, axis=1)
    assignments = np.bincount(all_actions, minlength=9) / len(all_actions)
    return {
        "validation_episodic_return": float(frame.episodic_return.mean()),
        "validation_slo_goodput": float(frame.slo_goodput.mean()),
        "validation_violation_rate": float(frame.violation_rate.mean()),
        "validation_p99_e2e": float(frame.p99_e2e.mean()),
        "validation_mean_queue_wait": float(frame.mean_queue_wait.mean()),
        "validation_mean_queue_depth": float(frame.mean_queue_depth.mean()),
        "policy_entropy": float(entropy.mean()),
        "normalized_entropy": float(entropy.mean() / np.log(9)),
        "mean_max_action_probability": float(probabilities.max(axis=1).mean()),
        "mean_top1_top2_probability_gap": float(
            (ordered[:, -1] - ordered[:, -2]).mean()),
        "maximum_node_assignment_fraction": float(assignments.max()),
        "minimum_node_assignment_fraction": float(assignments.min()),
        "kl_policy_uniform": float((np.log(9) - entropy).mean()),
    }


def train_replica(config: dict, replica: int, output: Path):
    trainer = GlobalBatchAwarePPOTrainer(config, seed=INITIALIZATION_SEEDS[replica])
    training_rows, validation_rows = [], []
    fixed_paths, best_paths = {}, {}
    best_return, best_state, best_rollout = -np.inf, None, None
    for rollout_index in range(1, 73):
        workload_seed = TRAIN_SEED_START + rollout_index - 1
        rollout = trainer.collect(
            "combined", RATE, workload_seed, workload_seed + 100000)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        training_rows.append({
            "replica": replica, "initialization_seed": INITIALIZATION_SEEDS[replica],
            "scenario": "combined", "arrival_rate": RATE,
            "rollout": rollout_index, "workload_seed": workload_seed,
            "disturbance_seed": workload_seed + 100000,
            "total_steps": trainer.total_steps, "rollout_steps": len(rollout.actions),
            "training_episodic_return": float(rollout.rewards.sum()),
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()), **update,
        })
        if rollout_index % VALIDATION_CADENCE == 0:
            metrics = validate(config, trainer.model)
            validation_rows.append({
                "replica": replica, "checkpoint_rollout": rollout_index,
                "fixed_horizon": rollout_index in HORIZONS, **metrics,
            })
            if metrics["validation_episodic_return"] > best_return:
                best_return = metrics["validation_episodic_return"]
                best_state = copy.deepcopy(trainer.model.state_dict())
                best_rollout = rollout_index
        if rollout_index in HORIZONS:
            fixed = output / f"combined_replica_{replica}_horizon_{rollout_index}.pt"
            torch.save({
                "model": copy.deepcopy(trainer.model.state_dict()),
                "replica": replica, "horizon": rollout_index,
                "checkpoint_type": "fixed_horizon", "scenario": "combined",
                "initialization_seed": INITIALIZATION_SEEDS[replica],
                "ppo": copy.deepcopy(config["ppo"]),
            }, fixed)
            fixed_paths[rollout_index] = fixed
            best = output / f"combined_replica_{replica}_horizon_{rollout_index}_best_so_far.pt"
            torch.save({
                "model": copy.deepcopy(best_state), "replica": replica,
                "horizon": rollout_index, "checkpoint_type": "best_validation_so_far",
                "selected_rollout": best_rollout, "validation_return": best_return,
                "scenario": "combined", "initialization_seed": INITIALIZATION_SEEDS[replica],
                "ppo": copy.deepcopy(config["ppo"]),
            }, best)
            best_paths[rollout_index] = best
        print(f"Combined replica {replica}: rollout {rollout_index}/72", flush=True)
    return (pd.DataFrame(training_rows), pd.DataFrame(validation_rows),
            fixed_paths, best_paths)


def _mean_ci(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), (0.0 if len(values) == 1 else
        float(1.96 * values.std(ddof=1) / np.sqrt(len(values))))


def aggregate_fixed(frame: pd.DataFrame):
    fixed = frame[frame.fixed_horizon.astype(bool)].copy()
    fixed["horizon"] = fixed.checkpoint_rollout.astype(int)
    metrics = ("validation_episodic_return", "validation_slo_goodput",
               "validation_violation_rate", "validation_p99_e2e",
               "validation_mean_queue_wait", "validation_mean_queue_depth",
               "policy_entropy", "normalized_entropy", "mean_max_action_probability",
               "mean_top1_top2_probability_gap", "maximum_node_assignment_fraction",
               "minimum_node_assignment_fraction", "kl_policy_uniform")
    rows = []
    for horizon, group in fixed.groupby("horizon", sort=True):
        row = {"horizon": horizon, "replicas": group.replica.nunique()}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return fixed, pd.DataFrame(rows)


def run(base: dict, output_dir: str, reference_checkpoint: Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, ppo_source = _config(base, reference_checkpoint)
    pd.DataFrame([{
        "scenario": "combined", "arrival_rate": RATE, "training_rollouts": 72,
        "replicas": 3, "horizons": "24|48|72",
        "train_seed_start": TRAIN_SEED_START,
        "validation_seeds": "|".join(map(str, VALIDATION_SEEDS)),
        "reference_checkpoint": str(reference_checkpoint),
        "ppo_config_json": json.dumps(ppo_source, sort_keys=True),
    }]).to_csv(output / "training_config.csv", index=False)
    training_frames, validation_frames, manifest = [], [], []
    for replica in REPLICAS:
        training, validation, fixed, best = train_replica(config, replica, output)
        training_frames.append(training)
        validation_frames.append(validation)
        for horizon in HORIZONS:
            payload = torch.load(best[horizon], map_location="cpu", weights_only=True)
            manifest.append({
                "replica": replica, "horizon": horizon,
                "initialization_seed": INITIALIZATION_SEEDS[replica],
                "fixed_checkpoint": str(fixed[horizon]),
                "best_so_far_checkpoint": str(best[horizon]),
                "best_so_far_selected_rollout": payload["selected_rollout"],
                "best_so_far_validation_return": payload["validation_return"],
            })
    training = pd.concat(training_frames, ignore_index=True)
    validation = pd.concat(validation_frames, ignore_index=True)
    training.to_csv(output / "training_curve.csv", index=False)
    validation.to_csv(output / "validation_curve_all_checkpoints.csv", index=False)
    fixed, summary = aggregate_fixed(validation)
    fixed.to_csv(output / "replica_horizon_validation.csv", index=False)
    summary.to_csv(output / "horizon_validation_summary.csv", index=False)
    fixed[["replica", "horizon", "policy_entropy", "normalized_entropy",
        "mean_max_action_probability", "mean_top1_top2_probability_gap",
        "maximum_node_assignment_fraction", "minimum_node_assignment_fraction",
        "kl_policy_uniform"]].to_csv(output / "specialization_summary.csv", index=False)
    update_rows = []
    for replica in REPLICAS:
        replica_training = training[training.replica.eq(replica)]
        for horizon in HORIZONS:
            window = replica_training[replica_training.rollout.between(horizon - 5, horizon)]
            update_rows.append({
                "replica": replica, "horizon": horizon,
                "approx_kl": float(window.approx_kl.mean()),
                "clip_fraction": float(window.clip_fraction.mean()),
                "policy_loss": float(window.policy_loss.mean()),
                "value_loss": float(window.value_loss.mean()),
                "explained_variance": float(window.explained_variance.mean()),
                "gradient_norm": float(window.gradient_norm.mean()),
            })
    pd.DataFrame(update_rows).to_csv(output / "update_magnitude.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "checkpoint_manifest.csv", index=False)
    return {"replicas": 3, "rollouts_per_replica": 72}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_dynamic_network_diagnosis")
    parser.add_argument("--reference-checkpoint", default=str(REFERENCE_CHECKPOINT))
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, Path(args.reference_checkpoint)))


if __name__ == "__main__":
    main()
