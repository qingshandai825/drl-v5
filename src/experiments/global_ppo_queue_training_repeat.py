"""Repeat the historical Combined replica and save each late update separately."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments import global_ppo_multifactor_interference_train as historical
from src.experiments.global_ppo_queue_checkpoint_replay import OUTPUT, checkpoint
from src.workload.trace import file_sha256


def run(config_path, output, threads):
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=True)
    config, _ = historical._config(load_config(config_path), historical.REFERENCE_CHECKPOINT)
    old_train = pd.read_csv(historical.OUTPUT / "training_curve.csv").query(
        "scenario == 'combined' and replica == 3").set_index("rollout")
    old_validation = pd.read_csv(historical.OUTPUT / "validation_curve.csv").query(
        "scenario == 'combined' and replica == 3").set_index("checkpoint_rollout")
    trainer = historical.GlobalBatchAwarePPOTrainer(config, seed=historical.INITIALIZATION_SEEDS[3])
    initial_hash = historical._hash_model(trainer.model)
    if not old_train.initial_state_hash.eq(initial_hash).all():
        raise AssertionError("Initialization differs from historical training")
    training, validation, files = [], [], []
    for index in range(1, 73):
        seed = historical.TRAIN_SEED_START + index - 1
        rollout = trainer.collect("combined", historical.RATE, seed, seed + 100000)
        metrics = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        expected = old_train.loc[index]
        if (seed, len(rollout.actions), trainer.total_steps) != (
                expected.workload_seed, expected.rollout_steps, expected.total_steps):
            raise AssertionError(f"Training input differs at rollout {index}")
        reward = float(rollout.rewards.sum())
        training.append({"rollout": index, "cpu_threads": threads, "workload_seed": seed,
                         "episodic_return": reward, "historical_return": expected.episodic_return,
                         "bootstrap_value": rollout.next_value, "historical_bootstrap": expected.bootstrap_value,
                         "historical_gradient_norm": expected.gradient_norm, **metrics})
        if index in (24, 48) or index >= 60:
            path = output / f"replica3_rollout_{index}.pt"
            model = trainer.model.state_dict()
            torch.save({"model": model, "ppo": trainer.params, "scenario": "combined", "replica": 3,
                        "horizon": index, "initial_state_hash": initial_hash, "cpu_threads": threads}, path)
            previous = checkpoint(3, index)
            max_diff = np.nan
            if index in historical.HORIZONS:
                weights = torch.load(previous, map_location="cpu", weights_only=True)["model"]
                max_diff = max(float((weights[name] - value).abs().max()) for name, value in model.items())
            files.append({"rollout": index, "checkpoint": path.as_posix(), "sha256": file_sha256(path),
                          "historical_max_abs_weight_diff": max_diff})
        if index % historical.VALIDATION_CADENCE == 0 or index >= 60:
            measured = historical.validate_scenario(config, trainer.model, "combined")
            old = old_validation.loc[index] if index in old_validation.index else {}
            metrics_to_compare = ["validation_slo_goodput", "validation_p99_e2e", "validation_max_queue_depth",
                                  "maximum_node_assignment_fraction", "policy_entropy"]
            validation.append({"rollout": index, **measured,
                               **{f"historical_{m}": old.get(m, np.nan) for m in metrics_to_compare}})
            pd.DataFrame(training).to_csv(output / "training_summary.csv", index=False)
            pd.DataFrame(validation).to_csv(output / "validation_summary.csv", index=False)
            pd.DataFrame(files).to_csv(output / "checkpoint_summary.csv", index=False)
            print(f"rollout {index}: goodput={measured['validation_slo_goodput']:.2f}, "
                  f"p99={measured['validation_p99_e2e']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "training_repeat_14_threads")
    parser.add_argument("--threads", type=int, default=14)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.threads)


if __name__ == "__main__":
    main()
