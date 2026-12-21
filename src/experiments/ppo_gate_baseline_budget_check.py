"""Extend the frozen comparison baselines from 72 to 144 Static-260 rollouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config
from src.experiments import ppo_gate_algorithm_comparison as comparison


OUTPUT = comparison.OUTPUT / "baseline_budget_check"
HORIZONS = (72, 96, 120, 144)
STATIC_SEEDS = tuple(range(212001, 212011))
VARIANTS = {"DQN": "multistep", "A2C": "separate"}


def train(job):
    config_path, output, algorithm, replica, original_path = job
    return train_baseline(config_path, output, algorithm, replica,
                          comparison.SafeReorderGlobalSimulator, original_path)


def train_baseline(config_path, output, algorithm, replica, simulator, original_path=None):
    torch.set_num_threads(1)
    cfg = comparison.config_for(config_path)
    if algorithm == "DQN":
        cfg["ddqn"]["learning_rate"] = 0.0003
    seed = comparison.INITIALIZATION_SEEDS[replica]
    torch.manual_seed(seed)
    horizon = cfg["ppo"]["rollout_duration_s"]
    duration = horizon + cfg["ppo"]["bootstrap_margin_s"]
    cfg["experiment"].update(warmup_s=0.0, measurement_s=duration)
    workloads = [comparison.generate_workload_trace(comparison.RATE, duration,
                cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], comparison.TRAIN_SEED_START + i)
                 for i in range(HORIZONS[-1])]
    counts = [sum(task.arrival_time < horizon for task in workload) for workload in workloads]
    original_steps = sum(counts[:72])
    if algorithm == "DQN":
        trainer = comparison.DQNTrainer(cfg, seed, sum(counts), VARIANTS[algorithm])
        # Preserve the original exploration schedule and its trajectory for the first 72 rollouts.
        trainer.total_steps = original_steps
        model = trainer.online
    else:
        trainer = comparison.A2CTrainer(cfg, VARIANTS[algorithm])
        model = trainer.model
    old = torch.load(original_path, map_location="cpu", weights_only=True) if original_path else None
    logs, manifest = [], []
    for index, workload in enumerate(workloads, 1):
        metrics = comparison.train_rollout(cfg, trainer, algorithm, workload, simulator=simulator)
        if metrics["steps"] != counts[index - 1] or not np.isfinite(metrics["loss"]):
            raise AssertionError(f"Unexpected training result {algorithm}/{replica}/{index}")
        row = {"algorithm": algorithm, "replica": replica, "rollout": index,
               "workload_seed": comparison.TRAIN_SEED_START + index - 1, **metrics}
        if index % 12 == 0:
            row["validation_goodput"] = comparison.val_score(cfg, algorithm, model, simulator=simulator)
            print(f"{algorithm} replica={replica} {index}/144 validation={row['validation_goodput']:.2f}", flush=True)
        logs.append(row)
        if index not in HORIZONS:
            continue
        state = model.state_dict()
        if old is not None and index == 72 and any(not torch.equal(w, old["model"][name]) for name, w in state.items()):
            raise AssertionError(f"Original 72-rollout weights did not reproduce: {algorithm}/{replica}")
        path = output / f"{algorithm}_replica_{replica}_{index}.pt"
        torch.save({"model": state, "algorithm": algorithm, "replica": replica,
                    "variant": VARIANTS[algorithm], "rollout": index, "steps": sum(counts[:index]),
                    "simulator": simulator.__name__}, path)
        manifest.append({"algorithm": algorithm, "replica": replica, "horizon": index,
                         "path": path.as_posix(), "sha256": comparison.file_sha256(path),
                         "steps": sum(counts[:index]), "validation_goodput": row["validation_goodput"],
                         "historical_match": True if old is not None and index == 72 else None})
        pd.DataFrame(logs).to_csv(output / f"{algorithm}_replica_{replica}_training_summary.csv", index=False)
        pd.DataFrame(manifest).to_csv(output / f"{algorithm}_replica_{replica}_checkpoint_summary.csv", index=False)
    return manifest


def init_test(config_path, manifest_path):
    global CONFIG, MODELS
    torch.set_num_threads(1)
    CONFIG = comparison.benchmark._resolved_config(comparison.config_for(config_path))
    MODELS = {}
    for row in pd.read_csv(manifest_path).itertuples():
        if row.horizon not in (72, 144):
            continue
        model = (comparison.q_model(CONFIG, VARIANTS[row.algorithm]) if row.algorithm == "DQN"
                 else comparison.GlobalBatchAwarePPOPolicy(CONFIG).model)
        payload = torch.load(row.path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        MODELS[row.algorithm, row.replica, row.horizon] = model.eval()


def test(job):
    scenario, rate, seed = job
    cfg = clone_config(CONFIG)
    b = comparison.benchmark
    workload = comparison.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                                  cfg["workload"]["slo_s"], seed)
    network, compute, _ = comparison.build_scenario(cfg, scenario, seed + 200000, b.WINDOWS)
    trace_hash = b._trace_hash(workload, network, compute)
    rows = []
    for (algorithm, replica, horizon), model in MODELS.items():
        if scenario == "combined" and horizon == 72:
            continue
        policy = (comparison.DQNPolicy(cfg, model, b.DURATION) if algorithm == "DQN"
                  else comparison.GlobalBatchAwarePPOPolicy(cfg, model=model, horizon_s=b.DURATION,
                                                           sampling_seed=seed + 300000))
        sim = comparison.SafeReorderGlobalSimulator(cfg, workload, policy, network, compute)
        result = sim.run(rate, None, 180.0, scenario)
        reward = cfg["reward"]
        cost = (reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses) / b.MEASUREMENT_S
        assigned = result.tasks.node_id.value_counts(normalize=True)
        rows.append({"scenario": scenario, "rate": rate, "seed": seed, "trace_hash": trace_hash,
                     "algorithm": algorithm, "replica": replica, "horizon": horizon,
                     **{m: result.summary[m] for m in comparison.METRICS if m != "system_cost_rate"},
                     "system_cost_rate": cost, "max_assignment_share": assigned.max()})
    return rows


def summarize(raw, output):
    raw = raw.copy()
    raw["tail_event"] = (raw.p99_e2e >= 1.0) | (raw.max_queue_depth >= 50)
    keys = ["scenario", "rate", "algorithm", "horizon"]
    metrics = [*comparison.METRICS, "tail_event"]
    summary = raw.groupby(keys)[metrics].mean()
    summary["tail_events"] = raw.groupby(keys).tail_event.sum()
    summary["runs"] = raw.groupby(keys).size()
    summary.to_csv(output / "performance_summary.csv")
    raw.groupby([*keys, "replica"])[metrics].mean().to_csv(output / "replica_summary.csv")
    paired = raw.pivot(index=["scenario", "rate", "algorithm", "replica", "seed"],
                       columns="horizon", values=list(comparison.METRICS))
    rows = []
    rng = np.random.default_rng(212800)
    for key, group in paired.groupby(level=["scenario", "rate", "algorithm"]):
        for metric in comparison.METRICS:
            matrix = (group[metric][144] - group[metric][72]).unstack("seed").to_numpy()
            ridx = rng.integers(0, matrix.shape[0], (10000, matrix.shape[0]))
            sidx = rng.integers(0, matrix.shape[1], (10000, matrix.shape[1]))
            estimates = matrix[ridx[:, :, None], sidx[:, None, :]].mean(axis=(1, 2))
            rows.append({**dict(zip(keys[:3], key)), "metric": metric, "144_minus_72": matrix.mean(),
                         "lower95": np.quantile(estimates, .025), "upper95": np.quantile(estimates, .975)})
    pd.DataFrame(rows).to_csv(output / "paired_summary.csv", index=False)

    gate = pd.read_csv(comparison.OUTPUT / "final/episode_summary.csv")
    gate = gate[gate.algorithm.eq("PPO-Gate")].set_index(["rate", "replica", "seed"])
    extended = raw[(raw.scenario == "combined") & raw.horizon.eq(144)]
    rows = []
    rng = np.random.default_rng(212801)
    for (rate, algorithm), group in extended.groupby(["rate", "algorithm"]):
        for metric in ("slo_goodput", "violation_rate", "mean_e2e", "p99_e2e", "max_queue_depth"):
            baseline = group.set_index(["rate", "replica", "seed"])[metric]
            matrix = (gate.loc[baseline.index, metric] - baseline).unstack("seed").to_numpy()
            ridx = rng.integers(0, matrix.shape[0], (10000, matrix.shape[0]))
            sidx = rng.integers(0, matrix.shape[1], (10000, matrix.shape[1]))
            estimates = matrix[ridx[:, :, None], sidx[:, None, :]].mean(axis=(1, 2))
            rows.append({"rate": rate, "algorithm": algorithm, "metric": metric,
                         "gate72_minus_baseline144": matrix.mean(),
                         "lower95": np.quantile(estimates, .025), "upper95": np.quantile(estimates, .975)})
    pd.DataFrame(rows).to_csv(output / "gate72_vs_baseline144_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "checkpoint_summary.csv"
    if not args.test_only:
        original = pd.read_csv(comparison.OUTPUT / "final/training_manifest.csv")
        jobs = [(args.config, output, row.algorithm, row.replica, row.path) for row in original.itertuples()]
        with ProcessPoolExecutor(max_workers=min(6, args.workers)) as pool:
            rows = [row for done in as_completed([pool.submit(train, job) for job in jobs]) for row in done.result()]
        pd.DataFrame(rows).sort_values(["algorithm", "replica", "horizon"]).to_csv(manifest_path, index=False)
    manifest = pd.read_csv(manifest_path)
    assert len(manifest) == 24 and manifest.query("horizon == 72").historical_match.eq(True).all()
    assert all(comparison.file_sha256(row.path) == row.sha256 for row in manifest.itertuples())
    jobs = [("combined", rate, seed) for rate in comparison.benchmark.RATES for seed in comparison.FINAL_TEST_SEEDS]
    jobs += [("static", comparison.RATE, seed) for seed in STATIC_SEEDS]
    partial = output / "test_cells"
    partial.mkdir(exist_ok=True)
    cached = {}
    pending = []
    for job in jobs:
        scenario, rate, seed = job
        path = partial / f"{scenario}_{int(rate)}_{seed}.csv"
        if path.exists():
            cell = pd.read_csv(path)
            expected = 6 if scenario == "combined" else 12
            if (len(cell) != expected or not cell.scenario.eq(scenario).all()
                    or not cell.rate.eq(rate).all() or not cell.seed.eq(seed).all()):
                raise AssertionError(f"Incomplete cached test cell {path}")
            cached[job] = cell.to_dict("records")
        else:
            pending.append(job)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_test,
                             initargs=(args.config, manifest_path)) as pool:
        submitted = {pool.submit(test, job): job for job in pending}
        for done in as_completed(submitted):
            job = submitted[done]
            scenario, rate, seed = job
            cell = done.result()
            path = partial / f"{scenario}_{int(rate)}_{seed}.csv"
            temporary = path.with_suffix(".tmp")
            pd.DataFrame(cell).to_csv(temporary, index=False)
            temporary.replace(path)
            cached[job] = cell
            print(f"tested {job} ({len(cached)}/{len(jobs)})", flush=True)
    rows = [row for job in jobs for row in cached[job]]
    old = pd.read_csv(comparison.OUTPUT / "final/episode_summary.csv")
    old = old[old.algorithm.isin(VARIANTS)].assign(scenario="combined", horizon=72)
    raw = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    assert raw.groupby(["scenario", "rate", "seed"]).trace_hash.nunique().eq(1).all()
    assert not raw.duplicated(["scenario", "rate", "algorithm", "replica", "seed", "horizon"]).any()
    assert len(raw) == 600
    raw.to_csv(output / "episode_summary.csv", index=False)
    summarize(raw, output)


if __name__ == "__main__":
    main()
