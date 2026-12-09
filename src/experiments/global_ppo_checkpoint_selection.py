"""Select PPO checkpoints on Combined validation traces and evaluate on fresh traces."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_ppo_dynamic_response import (
    DURATION, LAMBDA_REF_RR, METRICS, PATHS, PHASES, RATE, WINDOWS,
    _resolved_config, _trace_hash, paired_interval,
)
from src.experiments.global_ppo_training_horizon_scan import (
    INITIALIZATION_SEEDS, TRAIN_SEED_START, VALIDATION_CADENCE,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = Path("outputs/global_ppo_checkpoint_selection")
ROLLOUTS = tuple(range(VALIDATION_CADENCE, 73, VALIDATION_CADENCE))
VALIDATION_SEEDS = tuple(range(181101, 181107))
TEST_SEEDS = tuple(range(181201, 181211))
P99_LIMIT = 1.0
QUEUE_LIMIT = 50
_CONFIG = None


def initialize(config_path, ppo):
    global _CONFIG
    torch.set_num_threads(1)
    _CONFIG = _resolved_config(load_config(config_path))
    _CONFIG["ppo"] = ppo


def train_replica(job):
    group, replica, output = job
    scenario = {"static_train": "static", "combined_train": "combined"}[group]
    trainer = GlobalBatchAwarePPOTrainer(_CONFIG, seed=INITIALIZATION_SEEDS[replica])
    original72 = PATHS[group][replica]
    last = ROLLOUTS[-1]
    rows = []
    for rollout in range(1, last + 1):
        seed = TRAIN_SEED_START + rollout - 1
        data = trainer.collect(scenario, RATE, seed, seed + 100000)
        trainer.update(data)
        trainer.total_steps += len(data.actions)
        if rollout not in ROLLOUTS:
            continue
        path = output / "checkpoints" / f"{group}_replica_{replica}_rollout_{rollout}.pt"
        torch.save({"model": trainer.model.state_dict(), "ppo": trainer.params,
                    "scenario": scenario, "replica": replica, "horizon": rollout,
                    "initialization_seed": INITIALIZATION_SEEDS[replica]}, path)
        row = {"train": group, "replica": replica, "rollout": rollout, "path": path.as_posix(),
               "sha256": file_sha256(path), "historical_weights_exact": None,
               "historical_max_abs_weight_diff": None, "historical_sha256": None}
        if rollout in (24, 48, 72):
            original = original72.with_name(original72.name.replace("_72.pt", f"_{rollout}.pt"))
            weights = torch.load(original, map_location="cpu", weights_only=True)["model"]
            delta = max(float((weights[name] - value).abs().max())
                        for name, value in trainer.model.state_dict().items())
            row.update(historical_weights_exact=delta == 0, historical_max_abs_weight_diff=delta,
                       historical_sha256=file_sha256(original))
        rows.append(row)
        print(f"{group} replica {replica}: saved rollout {rollout}/{last}", flush=True)
    return rows


def evaluate(job):
    candidate, seeds, phases = job
    rows = []
    policy = GlobalBatchAwarePPOPolicy(_CONFIG, checkpoint=candidate["path"], horizon_s=DURATION)
    spec = _CONFIG["workload"]
    for seed in seeds:
        workload = generate_workload_trace(RATE, DURATION, spec["task_mix"], spec["slo_s"], seed)
        network, compute, _ = build_scenario(_CONFIG, "combined", seed + 200000, WINDOWS)
        policy.sampling_seed = seed + 300000
        sim = SafeReorderGlobalSimulator(_CONFIG, workload, policy, network, compute)
        result = sim.run(RATE, None, LAMBDA_REF_RR, "combined")
        trace_hash = _trace_hash(workload, network, compute)
        for phase in phases:
            start, end = PHASES[phase]
            frame = result.tasks[result.tasks.arrival_time.between(start, end, inclusive="left")]
            if frame.empty:
                raise ValueError(f"No tasks measured for seed {seed}, phase {phase}")
            rows.append({
                **candidate, "seed": seed, "phase": phase, "trace_hash": trace_hash,
                "arrivals": len(frame), "slo_goodput": frame.slo_met.sum() / (end - start),
                "violation_rate": 1 - frame.slo_met.mean(),
                "p99_e2e": frame.e2e_latency.quantile(.99),
                "max_queue_depth": result.summary["max_queue_depth"] if phase == "all" else np.nan,
            })
    return rows


def iter_jobs(pool, function, jobs, label):
    futures = [pool.submit(function, job) for job in jobs]
    for done, future in enumerate(as_completed(futures), start=1):
        yield from future.result()
        print(f"{label}: {done}/{len(jobs)}", flush=True)


def select_checkpoints(validation):
    rows = validation.assign(disaster=lambda df: (df.p99_e2e >= P99_LIMIT)
                             | (df.max_queue_depth >= QUEUE_LIMIT))
    keys = ["train", "replica", "rollout", "path", "sha256"]
    summary = rows.groupby(keys, as_index=False).agg(
        runs=("seed", "size"), disasters=("disaster", "sum"),
        goodput=("slo_goodput", "mean"), mean_p99=("p99_e2e", "mean"),
        worst_p99=("p99_e2e", "max"), worst_queue=("max_queue_depth", "max"),
    )
    eligible = summary[summary.disasters == 0].sort_values(
        ["goodput", "mean_p99", "rollout"], ascending=[False, True, True])
    selected = eligible.groupby(["train", "replica"]).head(1)
    return summary, selected.sort_values(["train", "replica"])


def test_summaries(raw, output):
    raw.to_csv(output / "test_runs.csv", index=False)
    raw.groupby(["train", "policy", "phase", "replica"])[list(METRICS)].mean().to_csv(
        output / "test_replica_summary.csv")
    raw.groupby(["train", "policy", "phase"])[list(METRICS)].mean().to_csv(
        output / "test_summary.csv")
    whole = raw[raw.phase == "all"].assign(
        second_level=lambda df: df.p99_e2e >= P99_LIMIT,
        explosion=lambda df: df.max_queue_depth >= QUEUE_LIMIT,
    )
    whole.groupby(["train", "policy", "replica"]).agg(
        runs=("seed", "size"), second_level_p99=("second_level", "sum"),
        queue_explosions=("explosion", "sum"), worst_p99=("p99_e2e", "max"),
        worst_queue=("max_queue_depth", "max"),
    ).to_csv(output / "tail_summary.csv")
    contrasts = []
    for phase, subset in raw.groupby("phase"):
        for metric in METRICS:
            wide = subset.pivot(index=["replica", "seed"], columns=["train", "policy"], values=metric)
            comparisons = [
                (f"{group}: selected - {baseline}", (group, "selected"), (group, baseline))
                for group in PATHS for baseline in ("replay72", "historical72")
            ]
            comparisons.append(("combined_train - static_train: selected",
                                ("combined_train", "selected"), ("static_train", "selected")))
            for label, left, right in comparisons:
                if left not in wide or right not in wide:
                    continue
                delta = (wide[left] - wide[right]).dropna()
                by_seed = delta.unstack("seed").to_numpy()
                assert np.isfinite(by_seed).all()
                contrasts.append({"phase": phase, "metric": metric, "contrast": label,
                                  "replicas": by_seed.shape[0], **paired_interval(by_seed)})
    pd.DataFrame(contrasts).to_csv(output / "test_paired_summary.csv", index=False)


def verify_pairs(frame, seeds):
    assert set(frame.seed) == set(seeds)
    assert frame.groupby("seed").trace_hash.nunique().eq(1).all()
    assert frame.groupby(["seed", "phase"]).arrivals.nunique().eq(1).all()
    assert frame.groupby(["train", "replica", "rollout", "path", "phase"]).seed.nunique().eq(
        len(seeds)).all()


def historical_candidates():
    for group, paths in PATHS.items():
        for replica, last in paths.items():
            for rollout in (24, 48, 72):
                path = last.with_name(last.name.replace("_72.pt", f"_{rollout}.pt"))
                yield {"train": group, "replica": replica, "rollout": rollout,
                       "path": path.as_posix(), "sha256": file_sha256(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "historical"), default="all")
    args = parser.parse_args()
    output = args.output / "historical_grid" if args.stage == "historical" else args.output
    output.mkdir(parents=True, exist_ok=True)
    ppo = None
    for group, paths in PATHS.items():
        for replica, path in paths.items():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if ppo is None:
                ppo = payload["ppo"]
            seed_field = "initialization_seed" if group == "static_train" else "model_seed"
            assert payload[seed_field] == INITIALIZATION_SEEDS[replica]
            assert payload["ppo"] == ppo
    assert not set(VALIDATION_SEEDS).intersection(TEST_SEEDS)
    protocol = {
        "rate": RATE, "scenario": "combined", "warmup_s": 5, "measurement_s": 20,
        "windows": WINDOWS, "training_seed_start": TRAIN_SEED_START,
        "candidate_rollouts": (24, 48, 72) if args.stage == "historical" else ROLLOUTS,
        "validation_seeds": VALIDATION_SEEDS, "test_seeds": TEST_SEEDS,
        "tail_event": "P99 >= 1 second or max queue >= 50",
        "selection": "zero tail events, then max full-window goodput, then lower mean P99, then earlier rollout",
        "ppo": ppo,
    }
    protocol_text = json.dumps(protocol, indent=2) + "\n"
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and protocol_path.read_text(encoding="utf-8") != protocol_text:
        raise ValueError("Saved protocol differs. Use a new output directory.")
    protocol_path.write_text(protocol_text, encoding="utf-8")
    manifest_path = output / "candidate_checkpoint_summary.csv"
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.config, ppo)) as pool:
        if args.stage == "historical":
            manifest = pd.DataFrame(historical_candidates())
            manifest.to_csv(manifest_path, index=False)
        elif args.stage == "evaluate":
            manifest = pd.read_csv(manifest_path)
        else:
            (output / "checkpoints").mkdir(exist_ok=True)
            jobs = [(group, replica, output) for group, paths in PATHS.items() for replica in paths]
            rows = list(iter_jobs(pool, train_replica, jobs, "Training replicas"))
            manifest = pd.DataFrame(rows).sort_values(["train", "replica", "rollout"])
            manifest.to_csv(manifest_path, index=False)
        if args.stage == "train":
            return
        candidates = manifest[["train", "replica", "rollout", "path", "sha256"]].to_dict("records")
        validation_jobs = [(row, VALIDATION_SEEDS, ("all",)) for row in candidates]
        validation = pd.DataFrame(iter_jobs(pool, evaluate, validation_jobs, "Validation checkpoints"))
        verify_pairs(validation, VALIDATION_SEEDS)
        validation.to_csv(output / "validation_runs.csv", index=False)
        summary, selected = select_checkpoints(validation)
        summary.to_csv(output / "validation_summary.csv", index=False)
        selected.to_csv(output / "selected_summary.csv", index=False)
        print(selected[["train", "replica", "rollout", "goodput"]].to_string(index=False), flush=True)
        comparisons = [{**row, "policy": "selected"} for row in selected[
            ["train", "replica", "rollout", "path", "sha256"]].to_dict("records")]
        for row in candidates:
            if row["rollout"] != 72:
                continue
            if args.stage != "historical":
                comparisons.append({**row, "policy": "replay72"})
            path = PATHS[row["train"]][row["replica"]]
            comparisons.append({**row, "path": path.as_posix(), "sha256": file_sha256(path),
                                "policy": "historical72"})
        tests = [(row, TEST_SEEDS, tuple(PHASES)) for row in comparisons]
        trial = pd.DataFrame(iter_jobs(pool, evaluate, tests, "Holdout checkpoints"))
    verify_pairs(trial, TEST_SEEDS)
    test_summaries(trial, output)


if __name__ == "__main__":
    main()
