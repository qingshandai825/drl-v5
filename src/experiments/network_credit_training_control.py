"""Paired 2x2 trial of an exogenous-input baseline for Global PPO actor credit."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_ppo_dynamic_network_train import RATE, REFERENCE_CHECKPOINT, _config
from src.experiments.global_ppo_multifactor_interference_train import _hash_model
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = Path("outputs/network_credit_training_control")
REPLICA_SEEDS = (20260831, 20260832, 20260833, 20260834, 20260835)
TRAIN_START = 191001
TEST_SEEDS = tuple(range(192001, 192011))
TRAIN_SCENARIOS = ("static", "network")
TEST_SCENARIOS = ("network", "combined", "static")
ESTIMATORS = ("ct_gae", "input_baseline")
FEATURE_EDGES_S = (0.0, 0.05, 0.20, 0.60)
RIDGE = 256.0
METRICS = ("slo_goodput", "violation_rate", "p99_e2e", "system_cost_rate")


class ArrivalBaseline:
    """Fit future-arrival features to raw GAE from earlier rollouts only."""

    def __init__(self, config):
        self.config = config
        self.kinds = tuple(config["workload"]["task_mix"])
        width = len(self.kinds) * (len(FEATURE_EDGES_S) - 1) + 1
        self.gram = np.eye(width) * RIDGE
        self.cross = np.zeros(width)

    def features(self, workload_seed, delta_ts):
        params = self.config["ppo"]
        duration = params["rollout_duration_s"] + params["bootstrap_margin_s"]
        workload = generate_workload_trace(RATE, duration, self.config["workload"]["task_mix"],
                                           self.config["workload"]["slo_s"], workload_seed)
        arrivals = np.array([task.arrival_time for task in workload[:len(delta_ts) + 1]])
        if not np.allclose(np.diff(arrivals), delta_ts, rtol=0, atol=1e-12):
            raise AssertionError("Exogenous trace and PPO rollout timestamps differ")
        now = arrivals[:-1]
        if now[-1] + FEATURE_EDGES_S[-1] >= duration:
            raise ValueError("Rollout margin does not cover the longest arrival feature")
        mix = self.config["workload"]["task_mix"]
        features = [np.ones(len(now))]
        for kind in self.kinds:
            times = np.array([task.arrival_time for task in workload if task.task_type == kind])
            ends = np.searchsorted(times, now[:, None] + FEATURE_EDGES_S, side="right")
            expected = RATE * mix[kind] / sum(mix.values()) * np.diff(FEATURE_EDGES_S)
            features.extend(((np.diff(ends, axis=1) - expected) / np.sqrt(expected)).T)
        return np.column_stack(features)

    def adjust(self, rollout, workload_seed):
        features = self.features(workload_seed, rollout.delta_ts)
        coefficients = np.linalg.solve(self.gram, self.cross)
        baseline = features[:, 1:] @ coefficients[1:]
        adjusted = (rollout.advantages - baseline).astype(np.float32)
        # A future request is exogenous, but fitting on the same rollout could leak its actions.
        self.gram += features.T @ features
        self.cross += features.T @ rollout.advantages
        return replace(rollout, advantages=adjusted), float(baseline.std())


def evaluate(config, model, replica, eval_seeds):
    config = clone_config(config)
    config["experiment"].update(warmup_s=2.0, measurement_s=8.0)
    rows = []
    for seed in eval_seeds:
        workload = generate_workload_trace(RATE, 10.0, config["workload"]["task_mix"],
                                           config["workload"]["slo_s"], seed)
        for scenario in TEST_SCENARIOS:
            network, compute, _ = build_scenario(config, scenario, seed + 100000,
                                                 {"network": (3.0, 7.0), "compute": (3.0, 7.0)})
            policy = GlobalBatchAwarePPOPolicy(config, model=model, sampling_seed=seed + 300000 + replica,
                                               horizon_s=10.0)
            result = SafeReorderGlobalSimulator(config, workload, policy, network, compute).run(
                RATE, None, 180.0, scenario)
            reward = config["reward"]
            cost = reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses
            rows.append({"test_seed": seed, "test_scenario": scenario,
                         "system_cost_rate": cost / config["experiment"]["measurement_s"],
                         **{m: result.summary[m] for m in METRICS if m != "system_cost_rate"}})
    return rows


def write_progress(path, trainer, baseline, logs, initial_hash, protocol):
    payload = {"model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
               "rng": trainer.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
               "initial_state_hash": initial_hash, "protocol": protocol, "logs": logs,
               "gram": torch.as_tensor(baseline.gram), "cross": torch.as_tensor(baseline.cross)}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train_cell(job):
    config_path, output, train_scenario, estimator, replica, rollouts, eval_seeds = job
    torch.set_num_threads(1)
    config, _ = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    trainer = GlobalBatchAwarePPOTrainer(config, seed=REPLICA_SEEDS[replica - 1])
    baseline = ArrivalBaseline(config)
    initial_hash = _hash_model(trainer.model)
    tags = {"train_scenario": train_scenario, "estimator": estimator, "replica": replica}
    protocol = {**tags, "rollouts": rollouts, "model_seed": trainer.seed, "ppo": config["ppo"],
                "reference_sha256": file_sha256(REFERENCE_CHECKPOINT),
                "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, default=str)
                                                 .encode()).hexdigest(),
                "feature_edges": FEATURE_EDGES_S, "ridge": RIDGE, "train_start": TRAIN_START}
    path = output / f"{train_scenario}_{estimator}_replica_{replica}.pt"
    logs = []
    if path.exists():
        prior = torch.load(path, map_location="cpu", weights_only=True)
        if prior["protocol"] != protocol or prior["initial_state_hash"] != initial_hash:
            raise ValueError(f"Existing checkpoint has a different protocol: {path}")
        trainer.model.load_state_dict(prior["model"])
        trainer.optimizer.load_state_dict(prior["optimizer"])
        trainer.rng.bit_generator.state = prior["rng"]
        torch.set_rng_state(prior["torch_rng"])
        baseline.gram, baseline.cross = prior["gram"].numpy(), prior["cross"].numpy()
        logs = prior["logs"]
    for index in range(len(logs), rollouts):
        seed = TRAIN_START + index
        rollout = trainer.collect(train_scenario, RATE, seed, seed + 100000)
        train_rollout, baseline_std = (baseline.adjust(rollout, seed) if estimator == "input_baseline"
                                       else (rollout, 0.0))
        update = trainer.update(train_rollout)
        if not np.isfinite(list(update.values())).all():
            raise ValueError(f"Non-finite PPO update at {tags}, rollout {index + 1}")
        logs.append({**tags, "rollout": index + 1, "workload_seed": seed,
                     "steps": len(rollout.actions), "raw_advantage_std": float(rollout.advantages.std()),
                     "actor_advantage_std": float(train_rollout.advantages.std()),
                     "baseline_std": baseline_std, "system_reward": float(rollout.rewards.sum()), **update})
        if (index + 1) % 12 == 0 or index + 1 == rollouts:
            write_progress(path, trainer, baseline, logs, initial_hash, protocol)
            print(f"{train_scenario}/{estimator}/{replica} {index + 1}/{rollouts}", flush=True)
    rows = [{**tags, **row} for row in evaluate(config, trainer.model, replica, eval_seeds)]
    manifest = {**tags, "model_seed": trainer.seed, "initial_state_hash": initial_hash,
                "rollouts": rollouts, "steps": sum(row["steps"] for row in logs),
                "checkpoint": path.as_posix(), "sha256": file_sha256(path)}
    return logs, rows, manifest


def summarize(raw):
    by_replica = raw.groupby(["test_scenario", "replica", "train_scenario", "estimator"])[list(METRICS)].mean()
    group = by_replica.groupby(level=["test_scenario", "train_scenario", "estimator"]).agg(["mean", "std"])
    group.columns = [f"{metric}_{stat}" for metric, stat in group.columns]
    effects = []
    for (scenario, replica), data in by_replica.groupby(level=["test_scenario", "replica"]):
        arms = data.droplevel(["test_scenario", "replica"])
        for metric in METRICS:
            direction = 1 if metric == "slo_goodput" else -1
            base_gap = direction * (arms.loc[("static", "ct_gae"), metric] - arms.loc[("network", "ct_gae"), metric])
            new_gap = direction * (arms.loc[("static", "input_baseline"), metric] - arms.loc[("network", "input_baseline"), metric])
            dynamic_gain = direction * (arms.loc[("network", "input_baseline"), metric] - arms.loc[("network", "ct_gae"), metric])
            static_gain = direction * (arms.loc[("static", "input_baseline"), metric] - arms.loc[("static", "ct_gae"), metric])
            effects.append({"test_scenario": scenario, "replica": replica, "metric": metric,
                            "dynamic_gain": dynamic_gain, "static_gain": static_gain,
                            "original_static_lead": base_gap, "treatment_static_lead": new_gap,
                            "gap_reduction": base_gap - new_gap})
    effects = pd.DataFrame(effects)
    contrasts = []
    for (scenario, metric), data in effects.groupby(["test_scenario", "metric"]):
        for column in ("dynamic_gain", "static_gain", "original_static_lead",
                       "treatment_static_lead", "gap_reduction"):
            values = data[column]
            # Five paired initialization seeds; test seeds are averaged within each replica first.
            critical = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}.get(len(values), np.nan)
            half = critical * values.sem()
            contrasts.append({"test_scenario": scenario, "metric": metric, "contrast": column,
                              "mean": values.mean(), "lower95": values.mean() - half,
                              "upper95": values.mean() + half, "positive_replicas": int((values > 0).sum()),
                              "replicas": len(values)})
    return group, effects, pd.DataFrame(contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rollouts", type=int, default=72, choices=range(1, 73), metavar="1..72")
    parser.add_argument("--replicas", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--test-seeds", type=int, default=10, choices=range(1, 11))
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.config, output, scenario, estimator, replica, args.rollouts, TEST_SEEDS[:args.test_seeds])
            for replica in range(1, args.replicas + 1) for scenario in TRAIN_SCENARIOS for estimator in ESTIMATORS]
    evaluations, logs, manifests = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done in as_completed([pool.submit(train_cell, job) for job in jobs]):
            train_rows, eval_rows, manifest = done.result()
            logs.extend(train_rows)
            evaluations.extend(eval_rows)
            manifests.append(manifest)
            print(f"evaluated {len(manifests)}/{len(jobs)}", flush=True)
    raw = pd.DataFrame(evaluations).sort_values(["train_scenario", "estimator", "replica", "test_scenario", "test_seed"])
    manifest = pd.DataFrame(manifests).sort_values(["train_scenario", "estimator", "replica"])
    if not manifest.groupby("replica")[["initial_state_hash", "steps"]].nunique().eq(1).all().all():
        raise AssertionError("Matched arms differ in starting weights or number of training decisions")
    group, effects, contrasts = summarize(raw)
    pd.DataFrame([{"training_scenarios": "|".join(TRAIN_SCENARIOS), "test_scenarios": "|".join(TEST_SCENARIOS),
                   "estimators": "|".join(ESTIMATORS), "rate": RATE, "train_seed_start": TRAIN_START,
                   "rollouts": args.rollouts, "replicas": args.replicas, "test_seeds": args.test_seeds,
                   "feature_edges_s": json.dumps(FEATURE_EDGES_S), "ridge": RIDGE,
                   "primary_metric": "slo_goodput", "primary_test": "network"}]
                 ).to_csv(output / "experiment_config.csv", index=False)
    raw.to_csv(output / "test_episode_summary.csv", index=False)
    group.to_csv(output / "group_summary.csv")
    effects.to_csv(output / "replica_effect_summary.csv", index=False)
    contrasts.to_csv(output / "contrast_summary.csv", index=False)
    manifest.to_csv(output / "replica_manifest.csv", index=False)
    pd.DataFrame(logs).sort_values(["train_scenario", "estimator", "replica", "rollout"]
                                   ).to_csv(output / "training_summary.csv", index=False)
    print(contrasts.query("test_scenario == 'network' and metric == 'slo_goodput'").to_string(index=False))


if __name__ == "__main__":
    main()
