"""Compare frozen Static-260 and Combined-260 PPO on paired held-out traces."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_ppo_final_combined_load_benchmark import (
    CHECKPOINTS, DURATION, LAMBDA_REF_RR, WINDOWS, _baseline_policy,
    _resolved_config, _trace_hash,
)
from src.experiments.global_ppo_multifactor_interference_train import OUTPUT as DYNAMIC
from src.experiments.scenarios import SCENARIOS, build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import file_sha256, generate_workload_trace


RATE = 260.0
EVAL_SEEDS = tuple(range(180101, 180111))
PROBE_SEEDS = tuple(range(180201, 180211))
OUTPUT = Path("outputs/global_ppo_dynamic_response")
PATHS = {
    "static_train": CHECKPOINTS,
    "combined_train": {
        replica: DYNAMIC / f"combined_replica_{replica}_horizon_72.pt"
        for replica in CHECKPOINTS
    },
}
METRICS = ("slo_goodput", "violation_rate", "p99_e2e")
PHASES = {"all": (5.0, 25.0), "pre": (5.0, 8.0),
          "during": (8.0, 16.0), "recovery": (16.0, 25.0)}
_CONFIG = None
_MODELS = None


def initialize(config_path):
    global _CONFIG, _MODELS
    torch.set_num_threads(1)
    _CONFIG = _resolved_config(load_config(config_path))
    _MODELS = {}
    training_config = None
    for group, replicas in PATHS.items():
        for replica, path in replicas.items():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["horizon"] != 72 or payload["replica"] != replica:
                raise ValueError(f"Unexpected checkpoint identity: {path}")
            if group == "combined_train" and payload["scenario"] != "combined":
                raise ValueError(f"Unexpected training scenario: {path}")
            if training_config is None:
                training_config = payload["ppo"]
            if payload["ppo"] != training_config:
                raise ValueError(f"Mismatched PPO configuration: {path}")
            seed_field = "initialization_seed" if group == "static_train" else "model_seed"
            if payload[seed_field] != 20260830 + replica:
                raise ValueError(f"Unexpected initialization seed: {path}")
            _CONFIG["ppo"] = training_config
            _MODELS[group, replica] = GlobalBatchAwarePPOPolicy(
                _CONFIG, checkpoint=path, horizon_s=DURATION).model


def workload(seed, duration):
    spec = _CONFIG["workload"]
    return generate_workload_trace(RATE, duration, spec["task_mix"], spec["slo_s"], seed)


def cross_cell(job):
    scenario, seed = job
    arrivals = workload(seed, DURATION)
    network, compute, _ = build_scenario(_CONFIG, scenario, seed + 200000, WINDOWS)
    trace_hash = _trace_hash(arrivals, network, compute)
    policies = [
        (group, replica, GlobalBatchAwarePPOPolicy(
            _CONFIG, model=model, sampling_seed=seed + 300000, horizon_s=DURATION))
        for (group, replica), model in _MODELS.items()
    ]
    policies.append(("batch_aware_greedy", 0, _baseline_policy("batch_aware_greedy")))
    rows = []
    for group, replica, policy in policies:
        sim = SafeReorderGlobalSimulator(_CONFIG, arrivals, policy, network, compute)
        result = sim.run(RATE, None, LAMBDA_REF_RR, scenario)
        for phase, (start, end) in PHASES.items():
            tasks = result.tasks[result.tasks.arrival_time.between(start, end, inclusive="left")]
            if tasks.empty:
                raise ValueError(f"No arrivals in {scenario}/{seed}/{phase}")
            rows.append({
                "train": group, "replica": replica, "scenario": scenario, "seed": seed,
                "phase": phase, "arrivals": len(tasks), "trace_hash": trace_hash,
                "slo_goodput": tasks.slo_met.sum() / (end - start),
                "violation_rate": 1 - tasks.slo_met.mean(),
                "p99_e2e": tasks.e2e_latency.quantile(.99),
                "max_queue_depth": result.summary["max_queue_depth"] if phase == "all" else np.nan,
            })
    return rows


def paired_interval(cells):
    """Resample paired rows (training replicas) and columns (environment seeds)."""
    rng = np.random.default_rng(180100)
    cells = np.asarray(cells, dtype=float)
    r, s = cells.shape
    rep = rng.integers(r, size=(10000, r, 1))
    seed = rng.integers(s, size=(10000, 1, s))
    low, high = np.quantile(cells[rep, seed].mean(axis=(1, 2)), [.025, .975])
    return dict(mean=float(cells.mean()), ci95_low=float(low), ci95_high=float(high))


def cross_summaries(raw, output):
    raw.to_csv(output / "cross_runs.csv", index=False)
    raw.groupby(["scenario", "phase", "train"])[list(METRICS)].mean().to_csv(
        output / "cross_summary.csv")
    raw.groupby(["scenario", "phase", "train", "replica"])[list(METRICS)].mean().to_csv(
        output / "cross_replica_summary.csv")
    whole_runs = raw[raw.phase == "all"].assign(
        second_level_p99=lambda frame: frame.p99_e2e >= 1,
        queue_explosion=lambda frame: frame.max_queue_depth >= 50,
    )
    whole_runs.groupby(["scenario", "train", "replica"]).agg(
        runs=("seed", "size"), second_level_p99=("second_level_p99", "sum"),
        queue_explosion=("queue_explosion", "sum"), worst_p99=("p99_e2e", "max"),
        worst_queue=("max_queue_depth", "max"),
    ).to_csv(output / "cross_tail_summary.csv")
    rows = []
    for phase in PHASES:
        phase_runs = raw[(raw.phase == phase) & (raw.replica > 0)]
        for metric in METRICS:
            cells = phase_runs.pivot(index=["replica", "seed"], columns=["scenario", "train"],
                                    values=metric)
            deltas = cells.xs("combined_train", axis=1, level="train") - cells.xs(
                "static_train", axis=1, level="train")
            for scenario in SCENARIOS:
                contrasts = {"combined_minus_static_train": deltas[scenario]}
                if scenario != "static":
                    contrasts["disturbance_interaction"] = deltas[scenario] - deltas["static"]
                for contrast, values in contrasts.items():
                    by_replica = values.groupby(level="replica").mean()
                    rows.append({
                        "phase": phase, "scenario": scenario, "metric": metric, "contrast": contrast,
                        **paired_interval(values.unstack("seed").to_numpy()),
                        **{f"replica_{rep}": value for rep, value in by_replica.items()},
                    })
    pd.DataFrame(rows).to_csv(output / "cross_paired_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mode", choices=("cross", "probe"), required=True)
    parser.add_argument("--futures", type=int, default=16,
                        help="Number of future traces per probe state, even and at least two")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.output == OUTPUT:
        parser.error("Specify a separate output directory for smoke runs")
    if args.futures < 2 or args.futures % 2:
        parser.error("--futures must be an even number >= 2")
    args.output.mkdir(parents=True, exist_ok=True)
    initialize(args.config)
    manifest = [{"train": group, "replica": replica, "path": path.as_posix(),
                 "sha256": file_sha256(path)}
                for group, replicas in PATHS.items() for replica, path in replicas.items()]
    pd.DataFrame(manifest).to_csv(args.output / f"{args.mode}_checkpoint_summary.csv", index=False)
    if args.mode == "probe":
        from src.experiments.global_ppo_dynamic_response_probe import run_probe
        run_probe(args)
        return
    seeds = EVAL_SEEDS[:1] if args.smoke else EVAL_SEEDS
    jobs = [(scenario, seed) for seed in seeds for scenario in SCENARIOS]
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(args.config,)) as pool:
        rows = []
        for index, cell in enumerate(pool.map(cross_cell, jobs), start=1):
            rows.extend(cell)
            print(f"Crossed evaluation: {index}/{len(jobs)} cells", flush=True)
    raw = pd.DataFrame(rows)
    assert len(raw) == len(jobs) * 7 * len(PHASES)
    assert raw.groupby(["scenario", "seed"]).trace_hash.nunique().eq(1).all()
    assert raw.groupby(["seed", "phase"]).arrivals.nunique().eq(1).all()
    cross_summaries(raw, args.output)


if __name__ == "__main__":
    main()
