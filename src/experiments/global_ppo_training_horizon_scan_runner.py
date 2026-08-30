from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import pandas as pd
import torch

from src.config import load_config
from src.experiments import global_ppo_training_horizon_scan as scan


def run(base_config: dict, output_dir: str, reference_checkpoint: Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, reference = scan._experiment_config(base_config, reference_checkpoint)
    config_source = copy.deepcopy(reference["ppo"])
    pd.DataFrame([{
        "scenario": "static", "arrival_rate": scan.RATE,
        "replicas": len(scan.REPLICAS),
        "horizons": "|".join(map(str, scan.HORIZONS)),
        "validation_cadence": scan.VALIDATION_CADENCE,
        "train_seed_start": scan.TRAIN_SEED_START,
        "validation_seeds": "|".join(map(str, scan.VALIDATION_SEEDS)),
        "development_test_seeds": "|".join(map(str, scan.DEVELOPMENT_TEST_SEEDS)),
        "reference_checkpoint": str(reference_checkpoint),
        "ppo_config_json": json.dumps(config_source, sort_keys=True),
    }]).to_csv(output / "horizon_config.csv", index=False)
    pd.DataFrame([{
        "replica": replica,
        "initialization_seed": scan.INITIALIZATION_SEEDS[replica],
        "train_seed_start": scan.TRAIN_SEED_START,
        "train_seed_end": scan.TRAIN_SEED_START + 71,
        "single_replica_diagnostic": False,
    } for replica in scan.REPLICAS]).to_csv(output / "replica_manifest.csv", index=False)

    training_frames, validation_frames = [], []
    fixed_paths, best_paths = {}, {}
    for replica in scan.REPLICAS:
        training, validation, fixed, best = scan.train_replica(config, replica, output)
        training_frames.append(training)
        validation_frames.append(validation)
        fixed_paths.update({(replica, horizon): path for horizon, path in fixed.items()})
        best_paths.update({(replica, horizon): path for horizon, path in best.items()})
    training = pd.concat(training_frames, ignore_index=True)
    validation_curve = pd.concat(validation_frames, ignore_index=True)
    training.to_csv(output / "training_curve.csv", index=False)
    validation_curve.to_csv(output / "validation_curve_all_checkpoints.csv", index=False)
    fixed_validation = validation_curve[validation_curve.fixed_horizon.astype(bool)].copy()
    fixed_validation["horizon"] = fixed_validation.checkpoint_rollout.astype(int)
    # Compatibility aliases preserve the frozen specialization semantics while the
    # main scan keeps the user-requested output naming convention.
    aliases = {
        "max_action_probability_mean": "mean_max_action_probability",
        "top1_minus_top2_probability_gap": "mean_top1_top2_probability_gap",
        "max_node_assignment_fraction": "maximum_node_assignment_fraction",
        "min_node_assignment_fraction": "minimum_node_assignment_fraction",
    }
    for alias, source in aliases.items():
        fixed_validation[alias] = fixed_validation[source]
    validation_summary = scan._aggregate_validation(fixed_validation)
    validation_summary.to_csv(output / "horizon_validation_summary.csv", index=False)
    fixed_validation.to_csv(output / "replica_horizon_validation.csv", index=False)
    fixed_validation[["replica", "horizon", "policy_entropy", "normalized_entropy",
        "mean_max_action_probability", "mean_top1_top2_probability_gap",
        "maximum_node_assignment_fraction", "minimum_node_assignment_fraction"]].to_csv(
            output / "entropy_specialization.csv", index=False)

    update_rows = []
    for replica in scan.REPLICAS:
        replica_training = training[training.replica.eq(replica)]
        for horizon in scan.HORIZONS:
            window = replica_training[replica_training.rollout.between(
                horizon - scan.VALIDATION_CADENCE + 1, horizon)]
            update_rows.append({
                "replica": replica, "horizon": horizon,
                "approx_kl_mean": float(window.approx_kl.mean()),
                "clip_fraction_mean": float(window.clip_fraction.mean()),
                "policy_loss_mean": float(window.policy_loss.mean()),
                "value_loss_mean": float(window.value_loss.mean()),
                "explained_variance_mean": float(window.explained_variance.mean()),
                "gradient_norm_mean": float(window.gradient_norm.mean()),
            })
    update_summary = pd.DataFrame(update_rows)
    update_summary.to_csv(output / "update_magnitude.csv", index=False)

    models = scan._load_models(config, fixed_paths)
    synthetic = scan.synthetic_sensitivity(config, models)
    synthetic.to_csv(output / "synthetic_sensitivity.csv", index=False)
    real_states = scan.collect_real_states(config)
    real_sensitivity = scan.in_distribution_sensitivity(models, real_states)
    real_sensitivity.to_csv(output / "in_distribution_sensitivity.csv", index=False)

    performance_runs, development, assignments = scan.evaluate_development(config, fixed_paths)
    performance_runs.to_csv(output / "development_runs.csv", index=False)
    development.to_csv(output / "horizon_development_summary.csv", index=False)
    assignments.to_csv(output / "node_assignment_summary.csv", index=False)
    gaps = scan._gap_closure(development)
    gaps.to_csv(output / "gap_closure.csv", index=False)
    pd.DataFrame([{
        "replica": replica, "horizon": horizon,
        "fixed_checkpoint": str(fixed_paths[(replica, horizon)]),
        "best_so_far_checkpoint": str(best_paths[(replica, horizon)]),
        "best_so_far_selected_rollout": torch.load(
            best_paths[(replica, horizon)], map_location="cpu",
            weights_only=True)["selected_rollout"],
    } for replica in scan.REPLICAS for horizon in scan.HORIZONS]).to_csv(
        output / "checkpoint_manifest.csv", index=False)
    return scan.verdict_and_report(
        output, config_source, validation_summary, development, gaps,
        synthetic, real_sensitivity, update_summary, fixed_validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_training_horizon_scan")
    parser.add_argument("--reference-checkpoint", default=str(scan.REFERENCE_CHECKPOINT))
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, Path(args.reference_checkpoint)))


if __name__ == "__main__":
    main()
