"""Frozen 144-rollout PPO sensitivity to synthetic full-batch speedups."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import batch_benchmark_table
from src.experiments import ppo_batch_awareness as prior
from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.rl.global_batch_aware_ppo_trainer import FifoGlobalSimulator, SafeReorderGlobalSimulator


b = cmp.benchmark
OUTPUT = Path("outputs/batch_efficiency")
SEEDS = tuple(range(214001, 214011))
PAIRS = tuple((task, gpu) for gpu in ("A100", "T4") for task in ("resnet", "bert"))
PROFILES = {
    "U3": (2.,) * 4,  # also H0
    "H5": (2.5, 1.5, 1.5, 2.5),
    "H6": (1.5, 2.5, 2.5, 1.5),
    "U2": (1.5,) * 4,
    "U4": (2.5,) * 4,
    "H1": (2.5, 2.5, 1.5, 1.5),
    "H2": (1.5, 1.5, 2.5, 2.5),
    "H3": (2.5, 1.5, 2.5, 1.5),
    "H4": (1.5, 2.5, 1.5, 2.5),
    "U5": (3.,) * 4,
    "U1": (1.,) * 4,
}
METHODS = ("greedy", "no_batch", "fifo", "full", "gate", "fixed")
KEYS = ["profile", "rate", "seed", "method", "replica"]
METRICS = (*prior.METRICS, "saved_gpu_s", "saving_ratio", "tail_event", "gate_rate",
           "resnet_miss", "bert_miss")


def grid():
    for rate in (280., 260., 300., 240.):
        for profile in PROFILES:
            for seed in SEEDS:
                yield profile, rate, seed, "greedy", 0
                for replica in cmp.REPLICAS:
                    for method in METHODS[1:]:
                        yield profile, rate, seed, method, replica


def write_profiles(cfg, output):
    original = batch_benchmark_table(cfg)
    folder = output / "profiles"
    folder.mkdir(parents=True, exist_ok=True)
    for name, gains in PROFILES.items():
        rows = []
        for (task, gpu), gain in zip(PAIRS, gains, strict=True):
            t1 = original[task, gpu, 1]
            rows.extend([(task, gpu, 1, t1, "synthetic_calibration"),
                         (task, gpu, 4, 4 * t1 / gain, "synthetic_batch_calibration")])
        path = folder / f"{name}.csv"
        pd.DataFrame(rows, columns=["task_type", "gpu_type", "batch_size",
                                    "base_service_time_s", "source_type"]).to_csv(path, index=False)
        table = batch_benchmark_table(dict(cfg, benchmark_file=path))
        if name == "U3" and table != original:
            raise ValueError("U3 must reproduce the original benchmark")
        for (task, gpu), gain in zip(PAIRS, gains, strict=True):
            if not np.isclose(4 * original[task, gpu, 1] / table[task, gpu, 4], gain):
                raise ValueError(f"Wrong batch gain in {path}")


class FixedGainView:
    """Only the global observation sees eta=2. The real queue and clock stay visible."""

    def __init__(self, simulator):
        self.simulator = simulator

    def __getattr__(self, name):
        return getattr(self.simulator, name)

    def base_service_time(self, task_type, gpu_type, batch_size=1):
        if batch_size == 4:
            return 2 * self.simulator.base_service_time(task_type, gpu_type, 1)
        return self.simulator.base_service_time(task_type, gpu_type, batch_size)


class EvaluationEncoder(prior.ab.MaskedGlobalBatchAwareEncoder):
    # Scalar equivalents of the original np.clip calls on finite features.
    @staticmethod
    def _clip(value, scale):
        return min(1., max(0., float(value) / max(float(scale), 1e-12)))

    def _slack(self, value, slo):
        return min(1., max(0., .5 + .5 * value / max(slo, 1e-12)))

    def encode(self, simulator, task, horizon_s=None):
        if self.fixed:
            simulator = FixedGainView(simulator)
        return super().encode(simulator, task, horizon_s)

    def __init__(self, cfg, method):
        super().__init__(cfg, "no_batch" if method == "no_batch" else "full")
        self.fixed = method == "fixed"


def make_policy(cfg, method, path, seed):
    if method == "greedy":
        return b._baseline_policy("batch_aware_greedy")
    if method == "gate":
        policy = b._ppo_policy(cfg, path, "enforce", seed)
        actor = policy.ppo
    else:
        actor = policy = cmp.GlobalBatchAwarePPOPolicy(
            cfg, checkpoint=path, sampling_seed=seed + 300000, horizon_s=b.DURATION)
    actor.encoder = EvaluationEncoder(cfg, method)
    return policy


def measured_metrics(sim, tasks):
    # Allocate the measured fraction of a mixed warmup/measurement batch.
    # Compare with serial execution on the same GPU at its batch-start slowdown.
    nodes = {node.node_id: node for node in sim.nodes}
    serial = actual = 0.
    counts = {pair: [0, 0, 0] for pair in PAIRS}
    for row in tasks.itertuples():
        node = nodes[row.node_id]
        pair = (row.task_type, node.gpu_type)
        slowdown = node.slowdown_factor(row.compute_start_time)
        t1 = sim.base_service_time(*pair, 1) * slowdown
        duration = sim.base_service_time(*pair, row.batch_size) * slowdown
        if abs(duration - row.compute_time) > 1e-10:
            raise ValueError("Observed service differs from the selected profile")
        serial += t1
        actual += duration / row.batch_size
        counts[pair][0] += 1
        counts[pair][1] += int(row.batch_size == 4)
        counts[pair][2] += int(not row.slo_met)
    out = dict(saved_gpu_s=serial - actual, saving_ratio=1 - actual / serial)
    for (task, gpu), values in counts.items():
        for label, value in zip(("tasks", "batched", "missed"), values):
            out[f"{gpu}_{task}_{label}"] = value
    for task, block in tasks.groupby("task_type"):
        out[f"{task}_miss"] = 1 - block.slo_met.mean()
    return out


def run_episode(key, config, paths, output):
    profile, rate, seed, method, replica = key
    cfg = dict(config, benchmark_file=output / "profiles" / f"{profile}.csv")
    workload = cmp.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, b.SCENARIO, seed + 200000, b.WINDOWS)
    path = None if not replica else paths["no_batch" if method == "no_batch" else "full", replica]
    policy = make_policy(cfg, method, path, seed)
    simulator = FifoGlobalSimulator if method == "fifo" else SafeReorderGlobalSimulator
    sim = simulator(cfg, workload, policy, network, compute)
    result = sim.run(rate, None, b.LAMBDA_REF_RR, b.SCENARIO)
    tasks = result.tasks
    count = sum(b.WARMUP_S <= t.arrival_time < b.DURATION for t in workload)
    if (sim.active_tasks or len(tasks) != count or not tasks.task_id.is_unique
            or (replica and len(policy.records) != len(workload)) or sim.max_batch_size != 4
            or not tasks.batch_size.isin([1, 4]).all()):
        raise ValueError(f"Invalid episode {key}")
    reward = cfg["reward"]
    cost = reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses
    metrics = {k: result.summary[k] for k in prior.METRICS if k != "system_cost_rate"}
    gate_count = sum(d["intervened"] for d in getattr(policy, "decision_log", [])
                     if d["measurement_eligible"])
    actions = hashlib.sha256(",".join(t.assigned_node_id for t in sim.tasks).encode()).hexdigest()
    row = dict(zip(KEYS, key), trace_hash=b._trace_hash(workload, network, compute),
               route_hash=actions, measured_tasks=count, system_cost_rate=cost / b.MEASUREMENT_S,
               gate_rate=gate_count / count, local_mode=sim.queue_control_mode,
               tail_event=int(metrics["p99_e2e"] >= 1 or metrics["max_queue_depth"] >= 50),
               **metrics, **measured_metrics(sim, tasks))
    if not all(np.isfinite(row[k]) for k in METRICS):
        raise ValueError(f"Nonfinite metrics {key}")
    return row


def setup(output):
    torch.set_num_threads(1)
    cfg = b._resolved_config(cmp.config_for("configs/base.yaml"))
    manifest = pd.read_csv(prior.OUTPUT / "checkpoint_summary.csv")
    paths = {k: v for variant in prior.VARIANTS
             for k, v in prior.checkpoints(manifest, variant).items()}
    cfg["batch"].pop("efficiency_gain", None)
    protocol = dict(profiles=PROFILES, pairs=PAIRS, seeds=SEEDS, rates=b.RATES, methods=METHODS,
                    scenario=b.SCENARIO, windows=b.WINDOWS, horizon=prior.HORIZON,
                    gate_threshold=b.THRESHOLD, config=cfg, episodes=len(list(grid())),
                    weights={p: cmp.file_sha256(p) for p in paths.values()},
                    base_sha=cmp.file_sha256(cfg["benchmark_file"]),
                    runner_sha=cmp.file_sha256(__file__))
    content = json.dumps(protocol, indent=2, sort_keys=True, default=str)
    output.mkdir(parents=True, exist_ok=True)
    file = output / "protocol.json"
    if file.exists() and file.read_text(encoding="utf-8") != content:
        raise ValueError("Protocol changed. Use a fresh output directory.")
    write_profiles(cfg, output)
    file.write_text(content, encoding="utf-8")
    return cfg, paths


def smoke(cfg, paths, output):
    previous = pd.read_csv(prior.OUTPUT / "episode_summary.csv")
    fifo = pd.read_csv("outputs/ppo_local_reorder/episode_summary.csv")
    rows = []
    for method in ("full", "fixed", "no_batch", "fifo", "gate", "greedy"):
        row = run_episode(("U3", 280., 213001, method, int(method != "greedy")), cfg, paths, output)
        if method in ("full", "fixed", "no_batch", "fifo"):
            variant = "full" if method == "fixed" else method
            ref = (fifo[fifo.local_mode == "fifo"] if method == "fifo"
                   else previous[previous.variant == variant])
            ref = ref.query("rate == 280 and seed == 213001 and replica == 1").iloc[0]
            if row["trace_hash"] != ref.trace_hash or any(
                    abs(row[k] - ref[k]) > 1e-10 for k in prior.METRICS):
                raise ValueError(f"Original benchmark replay failed for {method}")
        if method == "fixed" and row["route_hash"] != rows[0]["route_hash"]:
            raise ValueError("Fixed and full routing must match at U3")
        rows.append(row)
        print("Smoke", method, row["slo_goodput"], flush=True)
    pd.DataFrame(rows).to_csv(output / "smoke.csv", index=False)


def save_atomic(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    tmp.replace(file)


def evaluate(output, cfg, paths, workers):
    folder = output / "episodes"
    folder.mkdir(exist_ok=True)
    jobs = list(grid())
    start = time.monotonic()
    files = {key: folder / ("_".join(map(str, key)) + ".json") for key in jobs}
    missing = [key for key in jobs if not files[key].exists()]
    done = len(jobs) - len(missing)
    print(f"Starting {len(missing)} episodes with {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:
        pending = {pool.submit(run_episode, key, cfg, paths, output): key for key in missing}
        try:
            for i, job in enumerate(as_completed(pending), 1):
                key = pending[job]
                save_atomic(files[key], job.result())
                elapsed = time.monotonic() - start
                status = dict(completed=done+i, total=len(jobs), last=key,
                              elapsed_s=round(elapsed), remaining_s=round(elapsed*(len(missing)-i)/i))
                save_atomic(output / "progress.json", status)
                if i % 16 == 0 or i == len(missing):
                    print(status, flush=True)
        except BaseException:
            for job in pending:
                job.cancel()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not args.summarize:
        cfg, paths = setup(args.output)
        smoke(cfg, paths, args.output)
        if args.smoke_only:
            return
        evaluate(args.output, cfg, paths, args.workers)
    from src.experiments.batch_efficiency_report import summarize
    summarize(args.output, partial=args.summarize)


if __name__ == "__main__":
    main()
