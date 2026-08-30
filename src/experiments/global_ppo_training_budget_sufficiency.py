from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    RecordingRoutingPolicy, TrackedBatchAwareGreedy, _mean_ci,
)
from src.experiments.global_ppo_actor_sanity import UniformRandomPolicy
from src.experiments.global_ppo_actor_sanity_postprocess import controlled_sensitivity
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


RATE = 260.0
BUDGETS = (24, 48, 72)
VALIDATION_CADENCE = 6
TRAIN_SEED_START = 78001
VALIDATION_SEEDS = (79001, 79002, 79003)
DEVELOPMENT_TEST_SEEDS = (80001, 80002, 80003, 80004, 80005)
INITIALIZATION_SEED = 20260831
REFERENCE_CHECKPOINT = Path(
    "outputs/global_ppo_actor_sanity/ppo_lower_entropy_plus_lr_best.pt")


def _experiment_config(base: dict, reference_checkpoint: Path) -> tuple[dict, dict]:
    payload = torch.load(reference_checkpoint, map_location="cpu", weights_only=True)
    if "ppo" not in payload:
        raise ValueError("Reference checkpoint does not contain the actual PPO config")
    cfg = clone_config(base)
    cfg["ppo"].update(copy.deepcopy(payload["ppo"]))
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    return cfg, payload


def _evaluation_config(config: dict) -> tuple[dict, float]:
    cfg = clone_config(config)
    cfg["experiment"]["warmup_s"] = 2.0
    cfg["experiment"]["measurement_s"] = 8.0
    return cfg, 10.0


def _validation(config: dict, model: GlobalBatchAwareActorCritic) -> pd.DataFrame:
    cfg, duration = _evaluation_config(config)
    rows = []
    alpha = float(cfg["reward"]["alpha"])
    beta = float(cfg["reward"]["beta"])
    for seed in VALIDATION_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"],
            cfg["workload"]["slo_s"], seed)
        policy = GlobalBatchAwarePPOPolicy(
            cfg, model=model, deterministic=False,
            sampling_seed=seed + 100000, horizon_s=duration)
        result = SafeReorderGlobalSimulator(cfg, workload, policy).run(
            RATE, None, 180.0, "static")
        rows.append({
            "environment_seed": seed,
            "episodic_return": -alpha * result.holding_cost - beta * result.deadline_misses,
            "slo_goodput": result.summary["slo_goodput"],
            "violation_rate": result.summary["violation_rate"],
            "p95_e2e": result.summary["p95_e2e"],
            "p99_e2e": result.summary["p99_e2e"],
            "mean_queue_wait": result.summary["mean_queue_wait"],
        })
    return pd.DataFrame(rows)


def _specialization(config: dict, model: GlobalBatchAwareActorCritic) -> dict:
    cfg, duration = _evaluation_config(config)
    seed = 79501
    workload = generate_workload_trace(
        RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    policy = GlobalBatchAwarePPOPolicy(
        cfg, model=model, deterministic=False, sampling_seed=89501, horizon_s=duration)
    SafeReorderGlobalSimulator(cfg, workload, policy).run(RATE, None, 180.0, "static")
    records = [record for record in policy.records if record["measurement_eligible"]]
    probabilities = np.asarray([record["probabilities"] for record in records])
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-12), axis=1)
    ordered = np.sort(probabilities, axis=1)
    assignments = np.bincount(
        [record["chosen_node_index"] for record in records], minlength=9) / len(records)
    return {
        "policy_entropy": float(entropy.mean()),
        "normalized_entropy": float(entropy.mean() / np.log(9)),
        "mean_max_action_probability": float(probabilities.max(axis=1).mean()),
        "mean_top1_top2_probability_gap": float(
            (ordered[:, -1] - ordered[:, -2]).mean()),
        "maximum_node_assignment_fraction": float(assignments.max()),
        "minimum_node_assignment_fraction": float(assignments.min()),
        "kl_policy_uniform": float((np.log(9) - entropy).mean()),
    }


def _validation_summary(frame: pd.DataFrame) -> dict:
    return {
        "validation_episodic_return": float(frame.episodic_return.mean()),
        "validation_slo_goodput": float(frame.slo_goodput.mean()),
        "validation_violation_rate": float(frame.violation_rate.mean()),
        "validation_p95_e2e": float(frame.p95_e2e.mean()),
        "validation_p99_e2e": float(frame.p99_e2e.mean()),
        "validation_mean_queue_wait": float(frame.mean_queue_wait.mean()),
    }


def train_budget(config: dict, budget: int, output: Path):
    trainer = GlobalBatchAwarePPOTrainer(config, seed=INITIALIZATION_SEED)
    training_rows, validation_rows, states = [], [], {}
    recent_returns = []
    for rollout_index in range(1, budget + 1):
        workload_seed = TRAIN_SEED_START + rollout_index - 1
        rollout = trainer.collect("static", RATE, workload_seed, workload_seed + 100000)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        train_return = float(rollout.rewards.sum())
        recent_returns.append(train_return)
        training_rows.append({
            "decision_budget": budget, "rollout": rollout_index,
            "workload_seed": workload_seed, "total_steps": trainer.total_steps,
            "rollout_steps": len(rollout.actions),
            "training_episodic_return": train_return,
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()), **update,
        })
        if rollout_index % VALIDATION_CADENCE == 0:
            raw_validation = _validation(config, trainer.model)
            summary = _validation_summary(raw_validation)
            specialization = _specialization(config, trainer.model)
            validation_rows.append({
                "decision_budget": budget, "checkpoint_rollout": rollout_index,
                "training_return_last_window_mean": float(
                    np.mean(recent_returns[-VALIDATION_CADENCE:])),
                **summary, **specialization,
            })
            states[rollout_index] = copy.deepcopy(trainer.model.state_dict())
        print(f"Budget {budget}: rollout {rollout_index}/{budget}", flush=True)
    validation = pd.DataFrame(validation_rows)
    selected_index = int(validation.validation_episodic_return.idxmax())
    selected_rollout = int(validation.loc[selected_index, "checkpoint_rollout"])
    selected_state = states[selected_rollout]
    checkpoint = output / f"ppo_budget_{budget}_best.pt"
    torch.save({
        "model": selected_state, "decision_budget": budget,
        "selected_rollout": selected_rollout,
        "validation_return": float(validation.loc[selected_index, "validation_episodic_return"]),
        "ppo": copy.deepcopy(config["ppo"]), "initialization_seed": INITIALIZATION_SEED,
    }, checkpoint)
    validation["selected"] = validation.checkpoint_rollout.eq(selected_rollout)
    return pd.DataFrame(training_rows), validation, checkpoint


def _policy_from_checkpoint(config: dict, checkpoint: Path, seed: int, duration: float):
    return GlobalBatchAwarePPOPolicy(
        config, checkpoint=checkpoint, deterministic=False,
        sampling_seed=seed + 300000, horizon_s=duration)


def evaluate(config: dict, checkpoints: dict[int, Path]):
    cfg, duration = _evaluation_config(config)
    names = ("uniform_random", "original_greedy", "batch_aware_greedy",
             "ppo_24", "ppo_48", "ppo_72")
    raw_rows, routing_rows = [], []
    for seed in DEVELOPMENT_TEST_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        for name in names:
            if name == "uniform_random":
                inner = UniformRandomPolicy(seed + 200000)
            elif name == "original_greedy":
                inner = GreedyPolicy()
            elif name == "batch_aware_greedy":
                inner = TrackedBatchAwareGreedy()
            else:
                budget = int(name.split("_")[1])
                inner = _policy_from_checkpoint(cfg, checkpoints[budget], seed, duration)
            recorder = RecordingRoutingPolicy(cfg, name, inner, duration)
            result = SafeReorderGlobalSimulator(cfg, workload, recorder).run(
                RATE, None, 180.0, "static")
            records = [record for record in recorder.records if record["measurement_eligible"]]
            queue_lengths = [node["waiting_queue_length"]
                             for record in records for node in record["raw_nodes"]]
            raw_rows.append({
                "policy": name, "environment_seed": seed, **result.summary,
                "p95_queue_length": float(np.percentile(queue_lengths, 95)),
            })
            counts = np.bincount(
                [record["chosen_node_index"] for record in records], minlength=9)
            fractions = counts / counts.sum()
            for node_index, fraction in enumerate(fractions):
                routing_rows.append({
                    "policy": name, "environment_seed": seed,
                    "node_id": f"N{node_index + 1}",
                    "assignment_fraction": float(fraction),
                })
        print(f"Development-test seed {seed} complete", flush=True)
    raw = pd.DataFrame(raw_rows)
    metrics = ("slo_goodput", "violation_rate", "p99_e2e", "mean_queue_wait",
               "mean_queue_depth", "max_queue_depth")
    summaries = []
    for policy, group in raw.groupby("policy", sort=False):
        row = {"policy": policy, "seeds": group.environment_seed.nunique()}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        summaries.append(row)
    routing = (pd.DataFrame(routing_rows)
        .groupby(["policy", "node_id"], as_index=False)
        .agg(assignment_fraction_mean=("assignment_fraction", "mean"),
             assignment_fraction_std=("assignment_fraction", "std")))
    return raw, pd.DataFrame(summaries), routing


def gap_closure(performance: pd.DataFrame) -> pd.DataFrame:
    indexed = performance.set_index("policy")
    random_goodput = indexed.loc["uniform_random", "slo_goodput_mean"]
    greedy_goodput = indexed.loc["batch_aware_greedy", "slo_goodput_mean"]
    random_violation = indexed.loc["uniform_random", "violation_rate_mean"]
    greedy_violation = indexed.loc["batch_aware_greedy", "violation_rate_mean"]
    rows = []
    for budget in BUDGETS:
        policy = f"ppo_{budget}"
        rows.append({
            "decision_budget": budget,
            "goodput_gap_closure": (
                (indexed.loc[policy, "slo_goodput_mean"] - random_goodput)
                / (greedy_goodput - random_goodput)),
            "violation_gap_closure": (
                (random_violation - indexed.loc[policy, "violation_rate_mean"])
                / (random_violation - greedy_violation)),
        })
    return pd.DataFrame(rows)


def plateau_analysis(validation: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    curve = validation[validation.decision_budget.eq(72)].sort_values("checkpoint_rollout")
    last_quarter = curve[curve.checkpoint_rollout.ge(54)].copy()
    x = last_quarter.checkpoint_rollout.to_numpy(float)
    definitions = {
        "validation_return": ("validation_episodic_return", "higher", None),
        "slo_goodput": ("validation_slo_goodput", "higher", None),
        "violation_rate": ("validation_violation_rate", "lower", None),
        "p99_e2e": ("validation_p99_e2e", "lower", None),
    }
    rows = []
    for metric, (column, direction, _) in definitions.items():
        values = last_quarter[column].to_numpy(float)
        slope = float(np.polyfit(x, values, 1)[0])
        raw_change = float(values[-1] - values[0])
        improvement = raw_change if direction == "higher" else -raw_change
        rows.append({
            "metric": metric, "column": column, "direction": direction,
            "start_rollout": int(x[0]), "end_rollout": int(x[-1]),
            "start_value": float(values[0]), "end_value": float(values[-1]),
            "raw_change": raw_change, "improvement": improvement,
            "linear_slope_per_rollout": slope,
        })
    frame = pd.DataFrame(rows)
    by_metric = frame.set_index("metric")
    return_change = float(by_metric.loc["validation_return", "improvement"])
    return_start = abs(float(by_metric.loc["validation_return", "start_value"]))
    validation_plateau = return_change <= max(.05 * return_start, 5.0)
    performance_plateau = bool(
        by_metric.loc["slo_goodput", "improvement"] <= .01 * RATE
        and by_metric.loc["violation_rate", "improvement"] <= .01
        and by_metric.loc["p99_e2e", "improvement"] <= .01)
    flags = {
        "VALIDATION_RETURN_PLATEAU": bool(validation_plateau),
        "PERFORMANCE_PLATEAU": performance_plateau,
    }
    return frame, flags


def _markdown(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in row) + " |")
    return "\n".join(lines)


def diagnosis(output: Path, config_source: dict, validation: pd.DataFrame,
              performance: pd.DataFrame, gaps: pd.DataFrame,
              plateau: pd.DataFrame, plateau_flags: dict,
              sensitivity: pd.DataFrame) -> dict:
    selected = validation[validation.selected.astype(bool)].sort_values("decision_budget")
    sens = sensitivity.set_index(["decision_budget", "test"])
    network_stable = all(bool(sens.loc[(budget, "A_network"), "direction_correct"])
                         for budget in BUDGETS)
    batch_stable = all(bool(sens.loc[(budget, "D_batch"), "direction_correct"])
                       for budget in BUDGETS)
    later_improves = bool(
        selected.iloc[-1].validation_episodic_return
        > selected.iloc[0].validation_episodic_return
        and gaps.iloc[-1].goodput_gap_closure > gaps.iloc[0].goodput_gap_closure)
    ceiling = bool(plateau_flags["VALIDATION_RETURN_PLATEAU"]
                   and plateau_flags["PERFORMANCE_PLATEAU"])
    flags = {
        **plateau_flags,
        "NETWORK_SENSITIVITY_STABILIZED": network_stable,
        "BATCH_SENSITIVITY_STABILIZED": batch_stable,
        "MORE_TRAINING_PROVIDES_MATERIAL_GAIN": later_improves,
        "GLOBAL_PPO_OPTIMIZATION_CEILING_REACHED": ceiling,
        "TRAINING_BUDGET_SUFFICIENT": bool(ceiling and network_stable and batch_stable),
        "NEXT_RECOMMENDED_DIRECTION": (
            "STOP_BUDGET_SCALING_AND_DIAGNOSE_OPTIMIZATION_CEILING" if ceiling
            else "MORE_TRAINING_REMAINS_JUSTIFIED"),
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    selected_view = selected[["decision_budget", "checkpoint_rollout",
        "validation_episodic_return", "validation_slo_goodput",
        "validation_violation_rate", "validation_p99_e2e", "normalized_entropy",
        "mean_max_action_probability", "mean_top1_top2_probability_gap",
        "maximum_node_assignment_fraction"]]
    performance_view = performance[["policy", "slo_goodput_mean", "slo_goodput_ci95",
        "violation_rate_mean", "violation_rate_ci95", "p99_e2e_mean",
        "mean_queue_wait_mean", "mean_queue_depth_mean", "max_queue_depth_mean"]]
    sensitivity_view = sensitivity[["decision_budget", "test", "probability_change",
                                    "direction_correct"]]
    report = "# Global PPO Training Budget / Update Sufficiency\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

## Frozen setup

Only Static-260 was used. The PPO dictionary was loaded from the previous saved
`lower_entropy_plus_lr` checkpoint rather than reconstructed from this prompt:

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

Budgets 24/48/72 were independently initialized with seed {INITIALIZATION_SEED}, used the same
training-seed prefix beginning at {TRAIN_SEED_START}, the same validation seeds
{list(VALIDATION_SEEDS)}, and development-test seeds {list(DEVELOPMENT_TEST_SEEDS)}.
Each best checkpoint was selected only by mean validation episodic return among checkpoints
available within that budget.

## Budget comparison

{_markdown(selected_view)}

{_markdown(gaps)}

## Static-260 development-test

{_markdown(performance_view)}

## Last-quarter trend (72-rollout run, checkpoints 54-72)

{_markdown(plateau)}

Plateau booleans use simple, declared practical thresholds: validation-return improvement no
larger than max(5% of the rollout-54 magnitude, 5); performance plateau requires all of goodput
gain <= 2.6 tasks/s, violation reduction <= 1 percentage point, and P99 reduction <= 0.01 s.

## Controlled sensitivity of best checkpoint by budget

{_markdown(sensitivity_view)}

The controlled probes use identical candidate-node rows before changing one semantic variable and
require an absolute target-probability change > 0.01 in the expected direction. This prevents a
floating-point sign on an already-zero probability from being counted as a meaningful response.

## Stop

This experiment changed only training budget. It did not run combined/280/300/320, formal frozen
tests, Local PPO, MSL, or any architecture/reward/state/simulator/hyperparameter modification.
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def run(base_config: dict, output_dir: str, reference_checkpoint: Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, reference = _experiment_config(base_config, reference_checkpoint)
    config_source = copy.deepcopy(reference["ppo"])
    pd.DataFrame([{
        "scenario": "static", "arrival_rate": RATE,
        "initialization_seed": INITIALIZATION_SEED,
        "train_seed_start": TRAIN_SEED_START,
        "validation_seeds": "|".join(map(str, VALIDATION_SEEDS)),
        "development_test_seeds": "|".join(map(str, DEVELOPMENT_TEST_SEEDS)),
        "reference_checkpoint": str(reference_checkpoint),
        "ppo_config_json": json.dumps(config_source, sort_keys=True),
    }]).to_csv(output / "experiment_config.csv", index=False)
    all_training, all_validation, checkpoints = [], [], {}
    for budget in BUDGETS:
        training, validation, checkpoint = train_budget(config, budget, output)
        all_training.append(training)
        all_validation.append(validation)
        checkpoints[budget] = checkpoint
    training = pd.concat(all_training, ignore_index=True)
    validation = pd.concat(all_validation, ignore_index=True)
    training.to_csv(output / "training_curve.csv", index=False)
    validation.to_csv(output / "validation_learning_curve.csv", index=False)
    validation[validation.selected.astype(bool)].to_csv(
        output / "checkpoint_selection.csv", index=False)
    validation[["decision_budget", "checkpoint_rollout", "policy_entropy",
        "normalized_entropy", "mean_max_action_probability",
        "mean_top1_top2_probability_gap", "maximum_node_assignment_fraction",
        "minimum_node_assignment_fraction", "selected"]].to_csv(
            output / "actor_specialization.csv", index=False)
    training[["decision_budget", "rollout", "approx_kl", "clip_fraction",
        "policy_loss", "value_loss", "explained_variance", "gradient_norm",
        "entropy"]].to_csv(output / "ppo_diagnostics.csv", index=False)

    models = {}
    for budget, checkpoint in checkpoints.items():
        encoder = GlobalBatchAwareEncoder(config)
        model = GlobalBatchAwareActorCritic(
            encoder.node_feature_size, encoder.critic_feature_size,
            list(config["ppo"]["hidden_sizes"]))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        model.eval()
        models[f"budget_{budget}"] = model
    sensitivity = controlled_sensitivity(config, models)
    sensitivity["decision_budget"] = sensitivity.source.str.split("_").str[-1].astype(int)
    sensitivity.to_csv(output / "sensitivity_by_budget.csv", index=False)

    raw_performance, performance, routing = evaluate(config, checkpoints)
    raw_performance.to_csv(output / "performance_runs.csv", index=False)
    performance.to_csv(output / "performance_by_budget.csv", index=False)
    routing.to_csv(output / "routing_distribution.csv", index=False)
    gaps = gap_closure(performance)
    gaps.to_csv(output / "gap_closure.csv", index=False)
    plateau, plateau_flags = plateau_analysis(validation)
    plateau.to_csv(output / "plateau_analysis.csv", index=False)
    return diagnosis(output, config_source, validation, performance, gaps,
                     plateau, plateau_flags, sensitivity)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
                        default="outputs/global_ppo_training_budget_sufficiency")
    parser.add_argument("--reference-checkpoint", default=str(REFERENCE_CHECKPOINT))
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, Path(args.reference_checkpoint)))


if __name__ == "__main__":
    main()
