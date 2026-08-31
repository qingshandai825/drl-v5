from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_ppo_dynamic_network_train import (
    HORIZONS, INITIALIZATION_SEEDS, RATE, REFERENCE_CHECKPOINT,
    TRAIN_SEED_START, VALIDATION_CADENCE, VALIDATION_SEEDS, _config,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import FIDX, GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


SCENARIOS = ("network", "compute", "combined")
REPLICAS = (1, 2, 3)
OUTPUT = Path("outputs/global_ppo_multifactor_interference_diagnosis")
SEMANTICS_SEED = 77991


def _hash_model(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _changes(values: np.ndarray) -> int:
    if len(values) < 2:
        return 0
    return int(np.count_nonzero(np.abs(np.diff(values, axis=0)) > 1e-9))


def scenario_semantics_audit(config: dict, output: Path) -> tuple[pd.DataFrame, bool]:
    rows = []
    for scenario in SCENARIOS:
        trainer = GlobalBatchAwarePPOTrainer(config, seed=INITIALIZATION_SEEDS[1])
        rollout = trainer.collect(scenario, RATE, SEMANTICS_SEED, SEMANTICS_SEED + 100000)
        features = rollout.node_features
        network_changes = _changes(features[:, :, FIDX["network_delay"]])
        compute_changes = _changes(features[:, :, FIDX["slowdown"]])
        queue_changes = _changes(features[:, :, FIDX["committed_backlog"]])
        batch_changes = _changes(features[:, :, FIDX["batch_completion_fraction"]])
        expected_network = scenario in ("network", "combined")
        expected_compute = scenario in ("compute", "combined")
        correct = bool(
            ((network_changes > 0) == expected_network)
            and ((compute_changes > 0) == expected_compute)
            and queue_changes > 0 and batch_changes > 0)
        rows.append({
            "scenario": scenario, "arrival_rate": RATE,
            "workload_seed": SEMANTICS_SEED,
            "disturbance_seed": SEMANTICS_SEED + 100000,
            "rollout_steps": len(rollout.actions),
            "network_state_changes": network_changes,
            "compute_state_changes": compute_changes,
            "queue_state_changes": queue_changes,
            "batch_state_changes": batch_changes,
            "expected_network_dynamic": expected_network,
            "expected_compute_dynamic": expected_compute,
            "queue_naturally_dynamic": queue_changes > 0,
            "batch_naturally_dynamic": batch_changes > 0,
            "scenario_row_correct": correct,
        })
    frame = pd.DataFrame(rows)
    overall = bool(frame.scenario_row_correct.all())
    frame["SCENARIO_SEMANTICS_CORRECT"] = overall
    frame.to_csv(output / "scenario_semantics_audit.csv", index=False)
    return frame, overall


def _eval_config(config: dict):
    cfg = clone_config(config)
    cfg["experiment"]["warmup_s"] = 2.0
    cfg["experiment"]["measurement_s"] = 8.0
    return cfg, 10.0, {"network": [3.0, 7.0], "compute": [3.0, 7.0]}


def validate_scenario(config: dict, model, scenario: str) -> dict:
    cfg, duration, windows = _eval_config(config)
    rows, probabilities, actions = [], [], []
    alpha = float(cfg["reward"]["alpha"])
    beta = float(cfg["reward"]["beta"])
    for seed in VALIDATION_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, scenario, seed + 200000, windows)
        policy = GlobalBatchAwarePPOPolicy(
            cfg, model=model, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration)
        result = SafeReorderGlobalSimulator(
            cfg, workload, policy, network, compute).run(RATE, None, 180.0, scenario)
        records = [record for record in policy.records if record["measurement_eligible"]]
        probabilities.extend(record["probabilities"] for record in records)
        actions.extend(record["chosen_node_index"] for record in records)
        rows.append({
            "episodic_return": -alpha * result.holding_cost - beta * result.deadline_misses,
            **{name: result.summary[name] for name in (
                "slo_goodput", "violation_rate", "p95_e2e", "p99_e2e", "mean_e2e",
                "mean_queue_wait", "mean_queue_depth", "max_queue_depth", "throughput",
                "mean_utilization")},
        })
    frame = pd.DataFrame(rows)
    probability_array = np.asarray(probabilities, float)
    entropy = -np.sum(probability_array * np.log(probability_array + 1e-12), axis=1)
    ordered = np.sort(probability_array, axis=1)
    assignment = np.bincount(actions, minlength=9) / len(actions)
    result = {f"validation_{column}": float(frame[column].mean()) for column in frame.columns}
    result.update({
        "policy_entropy": float(entropy.mean()),
        "normalized_entropy": float(entropy.mean() / np.log(9)),
        "mean_max_action_probability": float(probability_array.max(axis=1).mean()),
        "mean_top1_top2_probability_gap": float((ordered[:, -1] - ordered[:, -2]).mean()),
        "maximum_node_assignment_fraction": float(assignment.max()),
        "minimum_node_assignment_fraction": float(assignment.min()),
        "kl_policy_uniform": float((np.log(9) - entropy).mean()),
    })
    return result


def train_one(config: dict, scenario: str, replica: int, output: Path):
    trainer = GlobalBatchAwarePPOTrainer(config, seed=INITIALIZATION_SEEDS[replica])
    initial_hash = _hash_model(trainer.model)
    training_rows, validation_rows, manifest_rows = [], [], []
    for rollout_index in range(1, 73):
        workload_seed = TRAIN_SEED_START + rollout_index - 1
        disturbance_seed = workload_seed + 100000
        rollout = trainer.collect(scenario, RATE, workload_seed, disturbance_seed)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        training_rows.append({
            "scenario": scenario, "replica": replica,
            "model_seed": INITIALIZATION_SEEDS[replica],
            "initial_state_hash": initial_hash,
            "rollout": rollout_index, "arrival_rate": RATE,
            "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
            "total_steps": trainer.total_steps, "rollout_steps": len(rollout.actions),
            "episodic_return": float(rollout.rewards.sum()),
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()),
            "bootstrap_value": rollout.next_value,
            "terminated": False, "truncated": True, **update,
        })
        if rollout_index % VALIDATION_CADENCE == 0:
            validation_rows.append({
                "scenario": scenario, "replica": replica,
                "model_seed": INITIALIZATION_SEEDS[replica],
                "checkpoint_rollout": rollout_index,
                "fixed_horizon": rollout_index in HORIZONS,
                **validate_scenario(config, trainer.model, scenario),
            })
        if rollout_index in HORIZONS:
            path = output / f"{scenario}_replica_{replica}_horizon_{rollout_index}.pt"
            torch.save({
                "model": copy.deepcopy(trainer.model.state_dict()),
                "scenario": scenario, "replica": replica, "horizon": rollout_index,
                "checkpoint_type": "fixed_horizon",
                "model_seed": INITIALIZATION_SEEDS[replica],
                "initial_state_hash": initial_hash,
                "workload_seed": workload_seed,
                "disturbance_seed": disturbance_seed,
                "arrival_rate": RATE, "ppo": copy.deepcopy(config["ppo"]),
            }, path)
            manifest_rows.append({
                "scenario": scenario, "replica": replica,
                "horizon": rollout_index,
                "model_seed": INITIALIZATION_SEEDS[replica],
                "initial_state_hash": initial_hash,
                "workload_seed": workload_seed,
                "disturbance_seed": disturbance_seed,
                "train_seed_start": TRAIN_SEED_START,
                "train_seed_end": workload_seed,
                "checkpoint": str(path),
            })
        print(f"{scenario} replica={replica} rollout={rollout_index}/72", flush=True)
    return (pd.DataFrame(training_rows), pd.DataFrame(validation_rows),
            pd.DataFrame(manifest_rows))


def _write_accumulated(output: Path, training, validation, manifest):
    pd.concat(training, ignore_index=True).to_csv(output / "training_curve.csv", index=False)
    pd.concat(validation, ignore_index=True).to_csv(output / "validation_curve.csv", index=False)
    pd.concat(manifest, ignore_index=True).to_csv(output / "replica_manifest.csv", index=False)


def run(config_path: str, output_dir: str, semantics_only: bool = False):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config, ppo_source = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    pd.DataFrame([{
        "scenarios": "|".join(SCENARIOS), "arrival_rate": RATE,
        "replicas": len(REPLICAS), "training_rollouts_per_replica": 72,
        "horizons": "|".join(map(str, HORIZONS)),
        "train_seed_start": TRAIN_SEED_START,
        "train_seed_end": TRAIN_SEED_START + 71,
        "validation_seeds": "|".join(map(str, VALIDATION_SEEDS)),
        "reference_checkpoint": str(REFERENCE_CHECKPOINT),
        "training_plan": "scenario-isolated; no cross-scenario mixing",
        "only_variable": "dynamic disturbance composition",
        "ppo_config_json": json.dumps(ppo_source, sort_keys=True),
    }]).to_csv(output / "experiment_config.csv", index=False)
    semantics, correct = scenario_semantics_audit(config, output)
    if not correct:
        raise RuntimeError("SCENARIO_SEMANTICS_CORRECT=False; training stopped")
    if semantics_only:
        return {"SCENARIO_SEMANTICS_CORRECT": True, "training_started": False}
    training, validation, manifest = [], [], []
    for scenario in SCENARIOS:
        for replica in REPLICAS:
            local_training, local_validation, local_manifest = train_one(
                config, scenario, replica, output)
            training.append(local_training); validation.append(local_validation)
            manifest.append(local_manifest)
            _write_accumulated(output, training, validation, manifest)
    return {"SCENARIO_SEMANTICS_CORRECT": True,
            "training_rows": sum(len(frame) for frame in training),
            "validation_rows": sum(len(frame) for frame in validation),
            "checkpoints": sum(len(frame) for frame in manifest)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--semantics-only", action="store_true")
    args = parser.parse_args()
    print(run(args.config, args.output_dir, args.semantics_only))


if __name__ == "__main__":
    main()
