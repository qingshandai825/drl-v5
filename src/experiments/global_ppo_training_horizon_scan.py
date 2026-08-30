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
    RecordingRoutingPolicy, TrackedBatchAwareGreedy,
)
from src.experiments.global_ppo_actor_sanity import UniformRandomPolicy
from src.experiments.global_ppo_actor_sanity_postprocess import controlled_sensitivity
from src.experiments.global_ppo_training_budget_sufficiency import (
    _evaluation_config, _experiment_config, _specialization, _validation,
)
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
    GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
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
DEVELOPMENT_TEST_SEEDS = (80001, 80002, 80003, 80004, 80005)
VALIDATION_CADENCE = 6
REFERENCE_CHECKPOINT = Path(
    "outputs/global_ppo_actor_sanity/ppo_lower_entropy_plus_lr_best.pt")


def _mean_ci(values) -> tuple[float, float]:
    array = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(array):
        return np.nan, np.nan
    mean = float(array.mean())
    ci = 0.0 if len(array) == 1 else float(1.96 * array.std(ddof=1) / np.sqrt(len(array)))
    return mean, ci


def _validation_metrics(frame: pd.DataFrame) -> dict:
    return {
        "validation_episodic_return": float(frame.episodic_return.mean()),
        "validation_slo_goodput": float(frame.slo_goodput.mean()),
        "validation_violation_rate": float(frame.violation_rate.mean()),
        "validation_p99_e2e": float(frame.p99_e2e.mean()),
        "validation_mean_queue_wait": float(frame.mean_queue_wait.mean()),
    }


def train_replica(config: dict, replica: int, output: Path):
    trainer = GlobalBatchAwarePPOTrainer(config, seed=INITIALIZATION_SEEDS[replica])
    training_rows, validation_rows = [], []
    fixed_checkpoints, best_checkpoints = {}, {}
    best_return, best_state, best_rollout = -np.inf, None, None
    for rollout_index in range(1, max(HORIZONS) + 1):
        workload_seed = TRAIN_SEED_START + rollout_index - 1
        rollout = trainer.collect("static", RATE, workload_seed, workload_seed + 100000)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        training_rows.append({
            "replica": replica, "initialization_seed": INITIALIZATION_SEEDS[replica],
            "rollout": rollout_index, "workload_seed": workload_seed,
            "total_steps": trainer.total_steps, "rollout_steps": len(rollout.actions),
            "training_episodic_return": float(rollout.rewards.sum()),
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()), **update,
        })
        if rollout_index % VALIDATION_CADENCE == 0:
            validation = _validation(config, trainer.model)
            row = {
                "replica": replica, "checkpoint_rollout": rollout_index,
                "fixed_horizon": rollout_index in HORIZONS,
                **_validation_metrics(validation),
                **_specialization(config, trainer.model),
            }
            validation_rows.append(row)
            validation_return = row["validation_episodic_return"]
            if validation_return > best_return:
                best_return = validation_return
                best_state = copy.deepcopy(trainer.model.state_dict())
                best_rollout = rollout_index
        if rollout_index in HORIZONS:
            fixed_path = output / f"replica_{replica}_horizon_{rollout_index}.pt"
            torch.save({
                "model": copy.deepcopy(trainer.model.state_dict()),
                "replica": replica, "horizon": rollout_index,
                "checkpoint_type": "fixed_horizon",
                "initialization_seed": INITIALIZATION_SEEDS[replica],
                "ppo": copy.deepcopy(config["ppo"]),
            }, fixed_path)
            fixed_checkpoints[rollout_index] = fixed_path
            best_path = output / f"replica_{replica}_horizon_{rollout_index}_best_so_far.pt"
            torch.save({
                "model": copy.deepcopy(best_state), "replica": replica,
                "horizon": rollout_index, "checkpoint_type": "best_validation_so_far",
                "selected_rollout": best_rollout, "validation_return": best_return,
                "initialization_seed": INITIALIZATION_SEEDS[replica],
                "ppo": copy.deepcopy(config["ppo"]),
            }, best_path)
            best_checkpoints[rollout_index] = best_path
        print(f"Replica {replica}: rollout {rollout_index}/72", flush=True)
    return (pd.DataFrame(training_rows), pd.DataFrame(validation_rows),
            fixed_checkpoints, best_checkpoints)


def _load_models(config: dict, checkpoints: dict[tuple[int, int], Path]):
    models = {}
    encoder = GlobalBatchAwareEncoder(config)
    for (replica, horizon), path in checkpoints.items():
        model = GlobalBatchAwareActorCritic(
            encoder.node_feature_size, encoder.critic_feature_size,
            list(config["ppo"]["hidden_sizes"]))
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        model.eval()
        models[f"r{replica}_h{horizon}"] = model
    return models


def synthetic_sensitivity(config: dict, models: dict[str, GlobalBatchAwareActorCritic]):
    frame = controlled_sensitivity(config, models)
    extracted = frame.source.str.extract(r"r(?P<replica>\d+)_h(?P<horizon>\d+)")
    frame["replica"] = extracted.replica.astype(int)
    frame["horizon"] = extracted.horizon.astype(int)
    return frame


def collect_real_states(config: dict, per_seed_limit: int = 300):
    cfg, duration = _evaluation_config(config)
    encoder = GlobalBatchAwareEncoder(cfg)
    states = []
    for seed in DEVELOPMENT_TEST_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        simulator = SafeReorderGlobalSimulator(cfg, workload)
        greedy = TrackedBatchAwareGreedy()
        simulator.start()
        seed_states = []
        for ordinal in range(len(workload)):
            task = simulator.env.run(until=simulator.arrival_store.get())
            encoded = encoder.encode(simulator, task, duration)
            action = greedy.select_node(task, simulator)
            if task.measurement_eligible:
                seed_states.append({
                    "seed": seed, "ordinal": ordinal, "target": action,
                    "task_type": task.task_type,
                    "features": encoded.node_features.copy(),
                    "mask": encoded.action_mask.copy(),
                })
            simulator.dispatch(task, action)
        if len(seed_states) > per_seed_limit:
            indices = np.linspace(0, len(seed_states) - 1, per_seed_limit).astype(int)
            seed_states = [seed_states[index] for index in indices]
        states.extend(seed_states)
        print(f"Collected {len(seed_states)} in-distribution states for seed {seed}", flush=True)
    return states


def _target_probabilities(model, features, masks, targets, batch_size=512):
    values = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = start + batch_size
            distribution = model.distribution(
                torch.as_tensor(features[start:end]), torch.as_tensor(masks[start:end]))
            probabilities = distribution.probs.numpy()
            local_targets = targets[start:end]
            values.append(probabilities[np.arange(len(local_targets)), local_targets])
    return np.concatenate(values)


def in_distribution_sensitivity(models: dict[str, GlobalBatchAwareActorCritic], states):
    features = np.asarray([state["features"] for state in states], np.float32)
    masks = np.asarray([state["mask"] for state in states], bool)
    targets = np.asarray([state["target"] for state in states], int)
    seeds = np.asarray([state["seed"] for state in states], int)
    task_types = np.asarray([state["task_type"] for state in states])
    rows = []
    for source, model in models.items():
        match = pd.Series([source]).str.extract(r"r(?P<replica>\d+)_h(?P<horizon>\d+)").iloc[0]
        base_probability = _target_probabilities(model, features, masks, targets)
        for test in ("network", "queue", "batch"):
            changed = features.copy()
            eligible = np.ones(len(changed), dtype=bool)
            for index, target in enumerate(targets):
                if test == "network":
                    old = changed[index, target, FIDX["network_delay"]]
                    eligible[index] = old < .95
                    value = min(1.0, float(old) + .20)
                    changed[index, target, FIDX["network_delay"]] = value
                    changed[index, target, FIDX["estimated_network_time"]] = min(
                        1.0, changed[index, target, FIDX["estimated_network_time"]] + .20)
                elif test == "queue":
                    old = changed[index, target, FIDX["committed_backlog"]]
                    eligible[index] = old < .95
                    for name in ("waiting_queue", "committed_backlog", "estimated_queue_time"):
                        changed[index, target, FIDX[name]] = min(
                            1.0, changed[index, target, FIDX[name]] + .20)
                else:
                    old = changed[index, target, FIDX["batch_completion_fraction"]]
                    eligible[index] = old < 1.0
                    type_name = "waiting_resnet" if task_types[index] == "resnet" else "waiting_bert"
                    changed[index, target, FIDX[type_name]] = max(
                        changed[index, target, FIDX[type_name]], 3.0 / 7.0)
                    changed[index, target, FIDX["same_type_waiting"]] = max(
                        changed[index, target, FIDX["same_type_waiting"]], 3.0 / 7.0)
                    changed[index, target, FIDX["post_dispatch_same_type"]] = max(
                        changed[index, target, FIDX["post_dispatch_same_type"]], .5)
                    changed[index, target, FIDX["batch_completion_fraction"]] = 1.0
            modified_probability = _target_probabilities(model, changed, masks, targets)
            delta = modified_probability - base_probability
            for seed in DEVELOPMENT_TEST_SEEDS:
                selected = eligible & (seeds == seed)
                rows.append({
                    "row_type": "per_seed", "replica": int(match.replica),
                    "horizon": int(match.horizon), "test": test,
                    "environment_seed": seed, "samples": int(selected.sum()),
                    "mean_delta_probability": float(delta[selected].mean()),
                    "ci95_low": np.nan, "ci95_high": np.nan,
                    "direction_correct": np.nan,
                })
    per_seed = pd.DataFrame(rows)
    aggregate_rows = []
    expected = {"network": "decrease", "queue": "decrease", "batch": "increase"}
    for keys, group in per_seed.groupby(["replica", "horizon", "test"], sort=False):
        mean, ci = _mean_ci(group.mean_delta_probability)
        direction = expected[keys[2]]
        correct = mean + ci < 0 if direction == "decrease" else mean - ci > 0
        aggregate_rows.append({
            "row_type": "aggregate", "replica": keys[0], "horizon": keys[1],
            "test": keys[2], "environment_seed": "ALL", "samples": int(group.samples.sum()),
            "mean_delta_probability": mean, "ci95_low": mean - ci,
            "ci95_high": mean + ci, "direction_correct": bool(correct),
        })
    return pd.concat([per_seed, pd.DataFrame(aggregate_rows)], ignore_index=True)


def evaluate_development(config: dict, checkpoints: dict[tuple[int, int], Path]):
    cfg, duration = _evaluation_config(config)
    raw_rows, assignment_rows = [], []
    for seed in DEVELOPMENT_TEST_SEEDS:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        policies = [
            ("uniform_random", None, None, UniformRandomPolicy(seed + 200000)),
            ("original_greedy", None, None, GreedyPolicy()),
            ("batch_aware_greedy", None, None, TrackedBatchAwareGreedy()),
        ]
        for (replica, horizon), checkpoint in checkpoints.items():
            policies.append(("ppo", replica, horizon, GlobalBatchAwarePPOPolicy(
                cfg, checkpoint=checkpoint, deterministic=False,
                sampling_seed=seed + 300000, horizon_s=duration)))
        for policy_name, replica, horizon, inner in policies:
            label = policy_name if policy_name != "ppo" else f"ppo_r{replica}_h{horizon}"
            recorder = RecordingRoutingPolicy(cfg, label, inner, duration)
            result = SafeReorderGlobalSimulator(cfg, workload, recorder).run(
                RATE, None, 180.0, "static")
            raw_rows.append({
                "policy": policy_name, "replica": replica, "horizon": horizon,
                "environment_seed": seed, **result.summary,
            })
            records = [record for record in recorder.records if record["measurement_eligible"]]
            counts = np.bincount(
                [record["chosen_node_index"] for record in records], minlength=9)
            fractions = counts / counts.sum()
            for node_index, fraction in enumerate(fractions):
                assignment_rows.append({
                    "policy": policy_name, "replica": replica, "horizon": horizon,
                    "environment_seed": seed, "node_id": f"N{node_index + 1}",
                    "assignment_fraction": float(fraction),
                })
        print(f"Development evaluation seed {seed} complete", flush=True)
    raw = pd.DataFrame(raw_rows)
    metrics = ("slo_goodput", "violation_rate", "p99_e2e", "mean_queue_wait",
               "mean_queue_depth", "max_queue_depth")
    summaries = []
    for keys, group in raw.groupby(["policy", "horizon"], dropna=False, sort=False):
        row = {"policy": keys[0], "horizon": keys[1], "runs": len(group),
               "replicas": group.replica.nunique() if keys[0] == "ppo" else 0}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        summaries.append(row)
    assignments = pd.DataFrame(assignment_rows)
    assignment_summary = (assignments.groupby(
        ["policy", "horizon", "node_id"], dropna=False, as_index=False)
        .agg(assignment_fraction_mean=("assignment_fraction", "mean"),
             assignment_fraction_ci95=("assignment_fraction", lambda x: _mean_ci(x)[1])))
    return raw, pd.DataFrame(summaries), assignment_summary


def _aggregate_validation(fixed: pd.DataFrame):
    metrics = ("validation_episodic_return", "validation_slo_goodput",
               "validation_violation_rate", "validation_p99_e2e",
               "validation_mean_queue_wait", "normalized_entropy",
               "max_action_probability_mean", "top1_minus_top2_probability_gap",
               "max_node_assignment_fraction", "min_node_assignment_fraction")
    rows = []
    for horizon, group in fixed.groupby("horizon", sort=True):
        row = {"horizon": horizon, "replicas": group.replica.nunique()}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _gap_closure(development: pd.DataFrame):
    indexed = development.set_index(["policy", "horizon"])
    random_row = development[development.policy.eq("uniform_random")].iloc[0]
    greedy_row = development[development.policy.eq("batch_aware_greedy")].iloc[0]
    rows = []
    for horizon in HORIZONS:
        ppo = indexed.loc[("ppo", float(horizon))]
        rows.append({
            "horizon": horizon,
            "goodput_gap_closure": (
                (ppo.slo_goodput_mean - random_row.slo_goodput_mean)
                / (greedy_row.slo_goodput_mean - random_row.slo_goodput_mean)),
            "violation_gap_closure": (
                (random_row.violation_rate_mean - ppo.violation_rate_mean)
                / (random_row.violation_rate_mean - greedy_row.violation_rate_mean)),
            "p99_gap_closure": (
                (random_row.p99_e2e_mean - ppo.p99_e2e_mean)
                / (random_row.p99_e2e_mean - greedy_row.p99_e2e_mean)),
        })
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in row) + " |")
    return "\n".join(lines)


def verdict_and_report(output: Path, config_source: dict, validation_summary: pd.DataFrame,
                       development: pd.DataFrame, gaps: pd.DataFrame,
                       synthetic: pd.DataFrame, in_distribution: pd.DataFrame,
                       update_summary: pd.DataFrame, fixed_validation: pd.DataFrame):
    v = validation_summary.set_index("horizon")
    dev = development[development.policy.eq("ppo")].set_index("horizon")
    synthetic_means = (synthetic[synthetic.test.isin(
        ["A_network", "B_queue", "D_batch"])]
        .groupby(["horizon", "test"]).probability_change.mean().unstack())
    real = in_distribution[in_distribution.row_type.eq("aggregate")]
    real_means = real.groupby(["horizon", "test"]).mean_delta_probability.mean().unstack()
    validation_improves = bool(
        v.loc[48, "validation_episodic_return_mean"] > v.loc[24, "validation_episodic_return_mean"]
        and v.loc[72, "validation_episodic_return_mean"] > v.loc[48, "validation_episodic_return_mean"])
    performance_improves = bool(
        dev.loc[48, "slo_goodput_mean"] > dev.loc[24, "slo_goodput_mean"]
        and dev.loc[72, "slo_goodput_mean"] > dev.loc[48, "slo_goodput_mean"]
        and dev.loc[72, "violation_rate_mean"] < dev.loc[24, "violation_rate_mean"]
        and dev.loc[72, "p99_e2e_mean"] < dev.loc[24, "p99_e2e_mean"])
    network_improves = bool(
        synthetic_means.loc[72, "A_network"] < synthetic_means.loc[24, "A_network"] - .01
        and real_means.loc[72, "network"] < real_means.loc[24, "network"])
    batch_improves = bool(
        synthetic_means.loc[72, "D_batch"] > synthetic_means.loc[24, "D_batch"] + .01
        and real_means.loc[72, "batch"] > real_means.loc[24, "batch"])
    assignment_max = float(fixed_validation.max_node_assignment_fraction.max())
    no_collapse = assignment_max < .80
    last_updates = update_summary[update_summary.horizon.eq(72)]
    stable_updates = bool(last_updates.approx_kl_mean.mean() < .05
                          and last_updates.clip_fraction_mean.mean() < .30)
    destabilizes = bool(
        (dev.loc[72, "slo_goodput_mean"] < dev.loc[48, "slo_goodput_mean"] - 2.6
         or dev.loc[72, "violation_rate_mean"] > dev.loc[48, "violation_rate_mean"] + .01)
        and (not no_collapse or not stable_updates))
    plateau = bool(
        abs(dev.loc[72, "slo_goodput_mean"] - dev.loc[48, "slo_goodput_mean"]) <= 2.6
        and abs(dev.loc[72, "violation_rate_mean"] - dev.loc[48, "violation_rate_mean"]) <= .01
        and abs(dev.loc[72, "p99_e2e_mean"] - dev.loc[48, "p99_e2e_mean"]) <= .01
        and not network_improves and not batch_improves)
    insufficient = bool(validation_improves and performance_improves
                        and (network_improves or batch_improves) and stable_updates
                        and not destabilizes)
    queue_72 = bool(synthetic_means.loc[72, "B_queue"] < -.01
                    and real_means.loc[72, "queue"] < 0)
    network_72 = bool(synthetic_means.loc[72, "A_network"] < -.01
                      and real_means.loc[72, "network"] < 0)
    batch_72 = bool(synthetic_means.loc[72, "D_batch"] > .01
                    and real_means.loc[72, "batch"] > 0)
    multidimensional = bool(queue_72 and network_72 and batch_72)
    static_pass = bool(multidimensional and no_collapse
                       and dev.loc[72, "slo_goodput_mean"]
                       > development[development.policy.eq("uniform_random")].slo_goodput_mean.iloc[0] + 10)
    if static_pass:
        direction = "RESTORE_FULL_GLOBAL_PPO_DEVELOPMENT"
    elif insufficient:
        direction = "USE_LONGER_TRAINING_HORIZON"
    else:
        direction = "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS"
    flags = {
        "TRAINING_HORIZON_INSUFFICIENT": insufficient,
        "OPTIMIZATION_PLATEAU_REACHED": plateau,
        "LONGER_TRAINING_DESTABILIZES_POLICY": destabilizes,
        "NETWORK_SENSITIVITY_IMPROVES_WITH_TRAINING": network_improves,
        "BATCH_SENSITIVITY_IMPROVES_WITH_TRAINING": batch_improves,
        "GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE": multidimensional,
        "GLOBAL_PPO_STATIC260_AFTER_LONGER_TRAINING": "PASS" if static_pass else "FAIL",
        "NEXT_RECOMMENDED_DIRECTION": direction,
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    report = "# Global PPO Training Horizon / Update Sufficiency Scan\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

`SINGLE_REPLICA_DIAGNOSTIC=False`; three independent policy initialization/training RNG replicas
were run. All used the same Static-260 workload-seed prefix, validation suite, and development-test
suite. The PPO config was loaded from the saved `lower_entropy_plus_lr` checkpoint:

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

## A-D. 24 -> 48 -> 72 validation and specialization

{_markdown(validation_summary)}

Validation return monotonic improvement: **{validation_improves}**. Development goodput/violation/P99
joint improvement: **{performance_improves}**. Entropy alone is not treated as success.

## E. Node collapse

Maximum observed fixed-horizon node assignment fraction across replicas/horizons was
**{assignment_max:.2%}**; node collapse (>80%) occurred: **{not no_collapse}**.

## F-I. Synthetic and in-distribution sensitivity

Synthetic mean by horizon:

{_markdown(synthetic_means.reset_index())}

In-distribution mean by horizon:

{_markdown(real_means.reset_index())}

Queue is correct at horizon 72: **{queue_72}**. Network is meaningful in both probes: **{network_72}**.
Batch is meaningful in both probes: **{batch_72}**. Synthetic and real probes are interpreted jointly;
a performance gain alone is not evidence of multidimensional state use.

## J-L. Plateau versus insufficient horizon

{_markdown(development)}

{_markdown(gaps)}

The simple plateau screen compares 48 vs 72 and uses practical differences of 2.6 tasks/s goodput,
1 percentage point violation, and 0.01 s P99, while also requiring no Network/Batch sensitivity gain.
Update stability requires mean KL < 0.05 and clip fraction < 0.30. These thresholds were declared
before reading results and are not a hyperparameter search.

The remaining limitation is classified by the verdict above. If Queue remains strong while Network
and Batch remain near zero, the learned policy is explicitly classified as queue-dominant rather than
multidimensional.

## Stop

Only training horizon changed. Fixed rollout checkpoints, not best-validation-so-far checkpoints,
are the primary trend. Best-so-far files are saved only as auxiliary diagnostics. No combined,
280/300/320, formal frozen-test, MSL, Local PPO, architecture, state, reward, simulator, entropy,
or learning-rate change was performed. No next stage was executed.
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def run(base_config: dict, output_dir: str, reference_checkpoint: Path):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, reference = _experiment_config(base_config, reference_checkpoint)
    config_source = copy.deepcopy(reference["ppo"])
    pd.DataFrame([{
        "scenario": "static", "arrival_rate": RATE, "replicas": len(REPLICAS),
        "horizons": "|".join(map(str, HORIZONS)),
        "validation_cadence": VALIDATION_CADENCE,
        "train_seed_start": TRAIN_SEED_START,
        "validation_seeds": "|".join(map(str, VALIDATION_SEEDS)),
        "development_test_seeds": "|".join(map(str, DEVELOPMENT_TEST_SEEDS)),
        "reference_checkpoint": str(reference_checkpoint),
        "ppo_config_json": json.dumps(config_source, sort_keys=True),
    }]).to_csv(output / "horizon_config.csv", index=False)
    pd.DataFrame([{
        "replica": replica, "initialization_seed": INITIALIZATION_SEEDS[replica],
        "train_seed_start": TRAIN_SEED_START, "train_seed_end": TRAIN_SEED_START + 71,
        "single_replica_diagnostic": False,
    } for replica in REPLICAS]).to_csv(output / "replica_manifest.csv", index=False)

    training_frames, validation_frames = [], []
    fixed_paths, best_paths = {}, {}
    for replica in REPLICAS:
        training, validation, fixed, best = train_replica(config, replica, output)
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
    validation_summary = _aggregate_validation(fixed_validation)
    validation_summary.to_csv(output / "horizon_validation_summary.csv", index=False)
    fixed_validation.to_csv(output / "replica_horizon_validation.csv", index=False)
    fixed_validation[["replica", "horizon", "policy_entropy", "normalized_entropy",
        "max_action_probability_mean", "top1_minus_top2_probability_gap",
        "max_node_assignment_fraction", "min_node_assignment_fraction"]].to_csv(
            output / "entropy_specialization.csv", index=False)
    update_rows = []
    for replica in REPLICAS:
        replica_training = training[training.replica.eq(replica)]
        for horizon in HORIZONS:
            window = replica_training[
                replica_training.rollout.between(horizon - VALIDATION_CADENCE + 1, horizon)]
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

    models = _load_models(config, fixed_paths)
    synthetic = synthetic_sensitivity(config, models)
    synthetic.to_csv(output / "synthetic_sensitivity.csv", index=False)
    real_states = collect_real_states(config)
    real_sensitivity = in_distribution_sensitivity(models, real_states)
    real_sensitivity.to_csv(output / "in_distribution_sensitivity.csv", index=False)

    performance_runs, development, assignments = evaluate_development(config, fixed_paths)
    performance_runs.to_csv(output / "development_runs.csv", index=False)
    development.to_csv(output / "horizon_development_summary.csv", index=False)
    assignments.to_csv(output / "node_assignment_summary.csv", index=False)
    gaps = _gap_closure(development)
    gaps.to_csv(output / "gap_closure.csv", index=False)
    pd.DataFrame([{
        "replica": replica, "horizon": horizon, "fixed_checkpoint": str(fixed_paths[(replica, horizon)]),
        "best_so_far_checkpoint": str(best_paths[(replica, horizon)]),
        "best_so_far_selected_rollout": torch.load(
            best_paths[(replica, horizon)], map_location="cpu", weights_only=True)["selected_rollout"],
    } for replica in REPLICAS for horizon in HORIZONS]).to_csv(
        output / "checkpoint_manifest.csv", index=False)
    return verdict_and_report(output, config_source, validation_summary, development, gaps,
                              synthetic, real_sensitivity, update_summary, fixed_validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_training_horizon_scan")
    parser.add_argument("--reference-checkpoint", default=str(REFERENCE_CHECKPOINT))
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, Path(args.reference_checkpoint)))


if __name__ == "__main__":
    main()
