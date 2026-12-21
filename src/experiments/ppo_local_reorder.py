"""Frozen three-source PPO, FIFO vs safe local reordering without a backlog gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import ppo_batch_awareness as prior
from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.rl.global_batch_aware_ppo_trainer import FifoGlobalSimulator, SafeReorderGlobalSimulator


OUTPUT = Path("outputs/ppo_local_reorder")
MODES = {"fifo": FifoGlobalSimulator, "batch_reorder": SafeReorderGlobalSimulator}
KEYS = ["rate", "seed", "replica"]
METRICS = (*prior.METRICS, "changed_batches", "bypassed_share", "max_task_wait",
           "starvation_count", "bypassed_misses")


def execution_metrics(sim, tasks):
    # A batch action can select the same four tasks as FIFO. Count actual departures
    # from the head prefix, limited to units containing a measured task.
    measured = set(tasks.task_id)
    changed = 0
    for event in sim.local_decision_trace:
        unit = event["execution_unit"]
        if unit != event["queue_before"][:len(unit)]:
            if sim.queue_control_mode == "fifo" or len(unit) != 4:
                raise ValueError("Unexpected out-of-order execution")
            changed += not measured.isdisjoint(unit)
    bypassed = tasks.bypassed_count.gt(0)
    return dict(changed_batches=changed, bypassed_share=float(bypassed.mean()),
                bypassed_misses=int((bypassed & ~tasks.slo_met).sum()))


def run_cell(rate, seed, paths):
    torch.set_num_threads(1)
    b = cmp.benchmark
    cfg = b._resolved_config(cmp.config_for("configs/base.yaml"))
    workload = cmp.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, b.SCENARIO, seed + 200000, b.WINDOWS)
    digest = b._trace_hash(workload, network, compute)
    count = sum(b.WARMUP_S <= task.arrival_time < b.DURATION for task in workload)
    rows, comparisons = [], []
    for (_, replica), path in paths.items():
        sha = cmp.file_sha256(path)
        paired_tasks = {}
        for mode, simulator in MODES.items():
            policy = cmp.GlobalBatchAwarePPOPolicy(cfg, checkpoint=path, deterministic=False,
                                                  sampling_seed=seed + 300000, horizon_s=b.DURATION)
            sim = simulator(cfg, workload, policy, network, compute)
            result = sim.run(rate, None, b.LAMBDA_REF_RR, b.SCENARIO)
            tasks = result.tasks
            if (sim.active_tasks or len(tasks) != count or len(policy.records) != len(workload)
                    or not tasks.batch_size.isin([1, 4]).all() or not tasks.task_id.is_unique
                    or result.summary["queue_control_mode"] != mode):
                raise ValueError(f"Invalid episode {mode}/{replica}/{rate}/{seed}")
            reward = cfg["reward"]
            cost = reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses
            metrics = {k: result.summary[k] for k in METRICS if k in result.summary}
            metrics.update(execution_metrics(sim, tasks), system_cost_rate=cost / b.MEASUREMENT_S)
            rows.append(dict(replica=replica, rate=rate, seed=seed, horizon=prior.HORIZON,
                             checkpoint_sha=sha, sampling_seed=policy.sampling_seed,
                             trace_hash=digest, measured_tasks=count, max_batch_size=sim.max_batch_size,
                             local_mode=mode, gate=False, **metrics))
            paired_tasks[mode] = tasks.set_index("task_id")[
                ["arrival_time", "task_type", "node_id", "slo_met", "bypassed_count"]].sort_index()
            del result, tasks, sim, policy
        fifo, reorder = paired_tasks["fifo"], paired_tasks["batch_reorder"]
        if not fifo[["arrival_time", "task_type"]].equals(reorder[["arrival_time", "task_type"]]):
            raise ValueError("Unmatched task arrivals")
        gained = reorder.slo_met & ~fifo.slo_met
        lost = fifo.slo_met & ~reorder.slo_met
        bypassed = reorder.bypassed_count.gt(0)
        comparisons.append(dict(rate=rate, seed=seed, replica=replica, measured_tasks=count,
                                changed_routes=int((fifo.node_id != reorder.node_id).sum()),
                                gained=int(gained.sum()), lost=int(lost.sum()),
                                bypassed_gained=int((gained & bypassed).sum()),
                                bypassed_lost=int((lost & bypassed).sum())))
    return rows, comparisons


def evaluate(output, workers):
    manifest = pd.read_csv(prior.OUTPUT / "checkpoint_summary.csv")
    paths = prior.checkpoints(manifest, "full")
    rows, pairs = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(run_cell, rate, seed, paths)
                for seed in prior.SEEDS for rate in cmp.benchmark.RATES]
        for i, job in enumerate(as_completed(jobs), 1):
            episodes, comparisons = job.result()
            rows.extend(episodes)
            pairs.extend(comparisons)
            print(f"Completed {i}/{len(jobs)} traces, {len(rows)} episodes", flush=True)
    raw = pd.DataFrame(rows).sort_values(KEYS + ["local_mode"])
    raw["tail_event"] = (raw.p99_e2e >= 1) | (raw.max_queue_depth >= 50)
    raw.to_csv(output / "episode_summary.csv", index=False)
    pd.DataFrame(pairs).sort_values(KEYS).to_csv(output / "task_pair_summary.csv", index=False)


def validate(raw, pairs):
    grid = pd.MultiIndex.from_product([cmp.benchmark.RATES, prior.SEEDS, cmp.REPLICAS], names=KEYS)
    for frame in [pairs, *(raw[raw.local_mode == mode] for mode in MODES)]:
        if len(frame) != len(grid) or not grid.isin(pd.MultiIndex.from_frame(frame[KEYS])).all():
            raise ValueError("Incomplete or duplicated evaluation grid")
        if frame.isna().any().any() or not np.isfinite(frame.select_dtypes("number")).all().all():
            raise ValueError("Nonfinite observation")
    if (len(raw) != len(grid) * len(MODES) or not raw.horizon.eq(prior.HORIZON).all()
            or not raw.max_batch_size.eq(4).all() or raw.gate.any()
            or not raw.sampling_seed.eq(raw.seed + 300000).all()
            or not raw.groupby(["rate", "seed"])[["trace_hash", "measured_tasks"]].nunique().eq(1).all().all()
            or not raw.groupby("replica").checkpoint_sha.nunique().eq(1).all()):
        raise ValueError("Unmatched weights, traces, budget or configuration")
    indexed = raw.set_index(["local_mode", *KEYS]).sort_index()
    fifo, reorder = indexed.loc["fifo"], indexed.loc["batch_reorder"]
    if not fifo[["changed_batches", "bypassed_task_count", "bypassed_misses", "bypassed_share"]].eq(0).all().all():
        raise ValueError("FIFO bypassed a request")
    requests = pairs.set_index(KEYS).sort_index()
    if (not requests.measured_tasks.equals(fifo.measured_tasks)
            or not np.allclose(requests.gained - requests.lost,
                               (reorder.slo_goodput - fifo.slo_goodput) * cmp.benchmark.MEASUREMENT_S,
                               rtol=0, atol=1e-8)
            or (requests.bypassed_lost > reorder.bypassed_misses).any()
            or (requests.bypassed_gained + requests.bypassed_lost > reorder.bypassed_task_count).any()):
        raise ValueError("Task counts do not match the paired simulation")
    return reorder[list(METRICS)] - fifo[list(METRICS)]


def check_replay(raw):
    """The reordering arm must reproduce all 120 full-observation episodes."""
    previous = pd.read_csv(prior.OUTPUT / "episode_summary.csv", float_precision="round_trip")
    saved = pd.read_csv(prior.OUTPUT / "checkpoint_summary.csv")
    hashes = saved[(saved.variant == "full") & (saved.horizon == prior.HORIZON)].set_index("replica").sha256
    if not raw.checkpoint_sha.eq(raw.replica.map(hashes)).all():
        raise ValueError("Unexpected checkpoint")
    cols = ["trace_hash", "measured_tasks", *prior.METRICS]
    pd.testing.assert_frame_equal(
        raw[raw.local_mode == "batch_reorder"].set_index(KEYS)[cols].sort_index(),
        previous[previous.variant == "full"].set_index(KEYS)[cols].sort_index(),
        rtol=1e-10, atol=1e-10)


def summarize(output):
    raw = pd.read_csv(output / "episode_summary.csv", float_precision="round_trip")
    pairs = pd.read_csv(output / "task_pair_summary.csv")
    delta = validate(raw, pairs)
    check_replay(raw)
    prior.bootstrap_differences(delta).to_csv(output / "paired_summary.csv", index=False)
    for extra, name in [([], "performance"), (["replica"], "replica")]:
        grouped = raw.groupby(["rate", "local_mode", *extra])
        table = grouped[list(METRICS)].mean()
        table["worst_queue"] = grouped.max_queue_depth.max()
        table["tail_events"] = grouped.tail_event.sum()
        table["runs"] = grouped.size()
        table.to_csv(output / f"{name}_summary.csv")
    totals = pairs.drop(columns=["replica", "seed"]).groupby("rate").sum()
    reorder = raw[raw.local_mode == "batch_reorder"].groupby("rate")
    totals["changed_batches"] = reorder.changed_batches.sum()
    totals["bypassed_tasks"] = reorder.bypassed_task_count.sum()
    totals["bypassed_misses"] = reorder.bypassed_misses.sum()
    totals["net_gained"] = totals.gained - totals.lost
    totals.to_csv(output / "task_totals_summary.csv")
    styles = [("fifo", "PPO + FIFO", "#2166a5", "o"),
              ("batch_reorder", "PPO + Reorder", "#c64d18", "D")]
    prior.plot_comparison(output, "local_mode", styles, "PPO + Reorder minus PPO + FIFO")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if not args.summarize_only:
        evaluate(args.output_dir, args.workers)
    summarize(args.output_dir)


if __name__ == "__main__":
    main()
