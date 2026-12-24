"""Final Combined evaluation. Only Greedy and BA-Greedy execute new simulations."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import batch_benchmark_table, load_config
from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments import ppo_gate_extended_evaluation as ext
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.greedy import GreedyPolicy
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic

B = cmp.benchmark
OUT = Path("outputs/final_paper_baseline_comparison")
PPO = cmp.OUTPUT / "ppo_budget_check"
A2C = cmp.OUTPUT / "baseline_budget_check"
REFERENCE = cmp.OUTPUT / "fifo_baselines/episode_summary.csv"
NAMES = ("Greedy", "BA-Greedy", "A2C", "BAC-PPO")
KEY = ["rate", "seed"]
GRID = [(r, s) for r in B.RATES for s in cmp.FINAL_TEST_SEEDS]
BATCH = "tasks_processed_in_batch_ratio"
METRICS = (*cmp.METRICS[:-1], BATCH, "tail_event")
TIMES = ("mean_e2e", "p95_e2e", "p99_e2e", "mean_queue_wait")
PROFILES = {("resnet", "A100"): 18, ("resnet", "T4"): 35,
            ("bert", "A100"): 32, ("bert", "T4"): 60}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def config():
    # The old final protocol stores the pre-resolution config (including 20/120).
    # Both original budget evaluators apply the same 5/20 benchmark overrides.
    old = json.loads((cmp.OUTPUT / "final/protocol.json").read_text(encoding="utf-8"))
    prior = B._resolved_config(old["config"])
    cfg = load_config("configs/base.yaml")
    cfg["ppo"] = prior["ppo"]
    cfg = B._resolved_config(cfg)
    if cmp.REFERENCE_CHECKPOINT.exists():
        require(cfg == B._resolved_config(cmp.config_for("configs/base.yaml")), "PPO config drift")
    for k in ("topology", "workload", "experiment", "batch", "reward", "compute_dynamics"):
        require(cfg[k] == prior[k], f"Historical config mismatch: {k}")
    require(old["test_seeds"] == list(cmp.FINAL_TEST_SEEDS) == list(range(211001, 211011))
            and old["test_rates"] == list(B.RATES) == [240, 260, 280, 300]
            and B.WINDOWS == {"network": [8, 16], "compute": [8, 16]}
            and (B.SCENARIO, B.WARMUP_S, B.MEASUREMENT_S, B.DURATION, B.THRESHOLD)
            == ("combined", 5, 20, 25, 1) and cfg["experiment"]["drain_until_empty"]
            and ext.METHODS["PPO-Gate"] == "enforce" and cmp.REPLICAS == (1, 2, 3),
            "Protocol mismatch")
    centers = cfg["topology"]["centers"]
    require([(c["base_network_delay_s"], [n["gpu_type"] for n in c["nodes"]]) for c in centers]
            == [(.005, ["A100", "A100", "T4"]), (.015, ["A100", "T4", "T4"]),
                (.030, ["A100", "T4", "T4"])], "Topology mismatch")
    require(list(cfg["workload"]["task_mix"].items()) == [("resnet", .6), ("bert", .4)]
            and cfg["workload"]["slo_s"] == {"resnet": .1, "bert": .18}
            and cfg["batch"] == dict(enabled=True, max_batch_size=4, efficiency_gain=2)
            and cfg["compute_dynamics"] == dict(normal_factor=1, busy_factor=1.5)
            and batch_benchmark_table(cfg) == {(t, g, size): ms * factor / 1000
                 for (t, g), ms in PROFILES.items() for size, factor in [(1, 1), (4, 2)]},
            "Workload, service profile or batching mismatch")
    return cfg


def checkpoints(cfg, verify):
    rows = []
    for d, algorithm in [(PPO, "BAC-PPO"), (A2C, "A2C")]:
        frame = read(d / "checkpoint_summary.csv").query("horizon == 144")
        if d == A2C:
            frame = frame.query("algorithm == 'A2C'")
        require(sorted(frame.replica) == [1, 2, 3] and frame.steps.eq(299702).all()
                and frame.sha256.nunique() == 3, f"Budget mismatch: {algorithm}")
        for r in frame.itertuples():
            if verify:
                require(cmp.file_sha256(r.path) == r.sha256, f"Checkpoint mismatch: {r.path}")
                obj = torch.load(r.path, weights_only=True, map_location="cpu")
                require(obj["replica"] == r.replica and obj.get("rollout", obj.get("horizon")) == 144,
                        f"Checkpoint identity: {r.path}")
                if d == PPO:
                    gate = B._ppo_policy(cfg, Path(r.path), ext.METHODS["PPO-Gate"], GRID[0][1]).config
                    require((gate.mode, gate.max_normalized_backlog, gate.min_slo_slack, gate.max_delta_L)
                            == ("enforce", 1., None, None), "Gate mismatch")
                else:
                    require((obj["algorithm"], obj["variant"]) == ("A2C", "separate"), "A2C mismatch")
            rows.append(dict(algorithm=algorithm, replica=r.replica, horizon=144, steps=r.steps,
                             initialization_seed=cmp.INITIALIZATION_SEEDS[r.replica],
                             path=r.path, sha256=r.sha256))
    return rows


def traces(cfg, rate, seed):
    w = cfg["workload"]
    tasks = cmp.generate_workload_trace(rate, B.DURATION, w["task_mix"], w["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, B.SCENARIO, seed + 200000, B.WINDOWS)
    return tasks, network, compute


def trace_info(cfg, rate, seed, tasks, network, compute):
    affected = [x for x in network if x["time"] == 8]
    slow = [x for x in compute if x["time"] == 8]
    centers = cfg["topology"]["centers"]
    center = centers[(seed + 200000) % len(centers)]
    require(len(affected) == 1 and affected[0]["center_id"] == center["center_id"]
            and affected[0]["network_delay_s"] == center["base_network_delay_s"] + .020
            and len({x["node_id"] for x in slow}) == 3 and len(slow) == 3
            and all(x["slowdown_factor"] == 1.5 for x in slow), "Disturbance mismatch")
    for events, key, field, size in [(network, "center_id", "network_delay_s", 3),
                                     (compute, "node_id", "slowdown_factor", 9)]:
        initial = {x[key]: x[field] for x in events if x["time"] == 0}
        changed = {x[key] for x in events if x["time"] == 8}
        restored = {x[key]: x[field] for x in events if x["time"] == 16}
        require(len(initial) == size and len(events) == size + 2*len(changed)
                and restored == {k: initial[k] for k in changed}, "Restoration mismatch")
    return dict(rate=rate, seed=seed, disturbance_seed=seed+200000,
                affected_center=center["center_id"], slow_nodes="|".join(x["node_id"] for x in slow),
                total_tasks=len(tasks), measured_tasks=sum(B.WARMUP_S <= x.arrival_time < B.DURATION for x in tasks),
                trace_hash=B._trace_hash(tasks, network, compute), workload_hash=B._trace_hash(tasks, [], []),
                network_hash=B._trace_hash([], network, []), compute_hash=B._trace_hash([], [], compute))


def count_check(frame):
    met = frame.slo_goodput * B.MEASUREMENT_S
    require(np.allclose(met, met.round(), atol=1e-8, rtol=0) and met.gt(0).all()
            and np.allclose(1 - met.round() / frame.measured_tasks, frame.violation_rate, atol=1e-12, rtol=0),
            "Measured task count inconsistent with Goodput and violation rate")


def history(audit, manifest, verify_cells=False):
    old = read(PPO / "episode_summary.csv").query("horizon == 144")
    gate = old.query("algorithm == 'PPO-Gate'").copy()
    a2c = read(A2C / "episode_summary.csv").query(
        "scenario == 'combined' and algorithm == 'A2C' and horizon == 144").copy()
    ref = read(REFERENCE).query("algorithm == 'PPO-Gate'").copy()
    require(ref.gate.eq(True).all() and ref.local_mode.eq("batch_reorder").all()
            and ref.max_batch_size.eq(4).all(), "Wrong reference mode")
    require(gate.intervention_rate.between(0, 1).all()
            and gate.groupby("replica").intervention_rate.sum().gt(0).all(), "Missing gate interventions")

    def match(first, second, extra=()):
        cols = ["trace_hash", *cmp.METRICS, *extra]
        pd.testing.assert_frame_equal(first.set_index(ext.KEYS)[cols].sort_index(),
                                      second.set_index(ext.KEYS)[cols].sort_index(), rtol=1e-12, atol=1e-12)

    match(a2c, old.query("algorithm == 'A2C'"))
    match(gate, ref, ["intervention_rate"])
    if verify_cells:
        for folder, frame in [(PPO, gate), (A2C, a2c)]:
            cells = pd.concat([read(folder / "test_cells" / f"combined_{int(r)}_{s}.csv")
                               for r, s in GRID])
            match(frame, cells[cells.algorithm == frame.algorithm.iloc[0]],
                  ["intervention_rate"] if folder == PPO else [])
    # Supplement only the matching gate reference's batch share, never FIFO A2C.
    gate = gate.merge(ref[ext.KEYS + [BATCH, "measured_tasks"]], on=ext.KEYS, validate="one_to_one")
    a2c[BATCH] = np.nan
    frames = []
    for f, name, folder in [(gate, "BAC-PPO", PPO), (a2c, "A2C", A2C)]:
        expected = {(r, s, i) for r, s in GRID for i in cmp.REPLICAS}
        require(len(f) == 120 and set(zip(f.rate, f.seed, f.replica)) == expected, f"Missing {name} cells")
        check = f.merge(audit, on=KEY+["trace_hash"], validate="many_to_one", suffixes=("_old", ""))
        require(len(check) == 120, f"Historical trace mismatch: {name}")
        count_check(check)
        if name == "BAC-PPO":
            require(check.measured_tasks_old.eq(check.measured_tasks).all(), "Reference count mismatch")
        f = check[[*KEY, "replica", "horizon", *cmp.METRICS, BATCH, *audit.columns[2:]]].copy()
        f["algorithm"], f["source"], f["gate"] = name, (folder/"episode_summary.csv").as_posix(), name == "BAC-PPO"
        f["intervention_rate"] = check.intervention_rate if name == "BAC-PPO" else 0.
        f["sampling_seed"] = f.seed + 300000
        f["checkpoint_sha256"] = f.replica.map({x["replica"]: x["sha256"] for x in manifest
                                                if x["algorithm"] == name})
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def run_cell(cfg, rate, seed):
    torch.set_num_threads(1)
    tasks, network, compute = traces(cfg, rate, seed)
    info = trace_info(cfg, rate, seed, tasks, network, compute)
    rows = []
    for name, policy in zip(NAMES[:2], (GreedyPolicy(), BatchAwareGreedyFIFO())):
        sim = cmp.SafeReorderGlobalSimulator(cfg, tasks, policy, network, compute)
        result = sim.run(rate, None, B.LAMBDA_REF_RR, B.SCENARIO)
        data, summary = result.tasks, result.summary
        require(isinstance(sim.safe_heuristic, SafeBatchReorderHeuristic)
                and summary["queue_control_mode"] == "batch_reorder" and sim.max_batch_size == 4
                and data.batch_size.isin([1, 4]).all() and not sim.active_tasks and summary["drained"]
                and len(sim.tasks) == len(tasks) and len(data) == info["measured_tasks"]
                and data.task_id.tolist() == [t.task_id for t in tasks if B.WARMUP_S <= t.arrival_time < B.DURATION]
                and np.isclose(data.batch_size.eq(4).mean(), summary[BATCH])
                and B._trace_hash(tasks, network, compute) == info["trace_hash"], f"Invalid simulation {name} {rate}/{seed}")
        cost = cfg["reward"]["alpha"]*result.holding_cost + cfg["reward"]["beta"]*result.deadline_misses
        rows.append(dict(**info, algorithm=name, replica=0, horizon=0, source="new",
                         gate=False, intervention_rate=0., system_cost_rate=cost / B.MEASUREMENT_S,
                         **{m: summary[m] for m in (*cmp.METRICS[:-1], BATCH)}))
    return rows


def run(cfg, workers, output):
    # Save complete two-policy cells, so an interruption cannot cause duplicate records.
    cells = output / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    paths = {(r, s): cells / f"{int(r)}_{s}.csv" for r, s in GRID}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_cell, cfg, *key): path for key, path in paths.items() if not path.exists()}
        for i, job in enumerate(as_completed(jobs), 1):
            path = jobs[job]
            temp = path.with_suffix(".tmp")
            pd.DataFrame(job.result()).to_csv(temp, index=False)
            temp.replace(path)
            print(f"{i}/{len(jobs)}  {path.name}", flush=True)
    return pd.concat([read(p) for p in paths.values()], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output
    require(output.resolve() == OUT.resolve() or not output.exists()
            or not any(output.iterdir()), "Use a new directory to protect historical results")
    cfg = config()
    manifest = checkpoints(cfg, not args.summarize)
    audit = pd.DataFrame([trace_info(cfg, r, s, *traces(cfg, r, s)) for r, s in GRID])
    learned = history(audit, manifest, verify_cells=not args.summarize)
    print("Verified all 240 historical episodes against 40 regenerated traces.", flush=True)
    if args.summarize:
        saved = read(output / "episode_summary.csv").astype({"sampling_seed": "Int64"})
        new = saved.query("source == 'new'").copy()
        from src.experiments.final_paper_analysis import combine
        pd.testing.assert_frame_equal(saved, combine(learned, new, audit, manifest),
                                      check_dtype=False, rtol=0, atol=1e-12)
    else:
        new = run(cfg, args.workers, output)
    from src.experiments.final_paper_analysis import publish
    publish(cfg, manifest, audit, learned, new, output)


if __name__ == "__main__":
    main()
