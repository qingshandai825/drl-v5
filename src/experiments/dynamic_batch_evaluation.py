"""Paired validation, main benchmark and subsequent gate replay. No optimizer is loaded."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch

from src.experiments import dynamic_batch_efficiency_comparison as run


def jobs(stage):
    if stage == "validation":
        for horizon in run.MILESTONES:
            for i, profile in enumerate(run.TRAIN, 1):
                for rep in run.REPS:
                    for name in run.LEARNERS:
                        yield (profile, 260., 217000+i, name, rep, horizon)
        return
    run.require(stage in ("main", "gate"), "Unknown stage")
    for seed in run.SEEDS:
        for profile in run.TEST:
            for rate in run.RATES:
                if stage == "main":
                    yield (profile, rate, seed, run.GREEDY, 0, 0)
                for rep in run.REPS:
                    for name in (run.LEARNERS if stage == "main" else [run.GATE]):
                        yield (profile, rate, seed, name, rep, 144)


def model_key(key):
    _, _, _, name, rep, horizon = key
    return (run.BAC if name == run.GATE else name, rep, horizon)


def model_digest(model):
    check = hashlib.sha256()
    for param in model.state_dict().values():
        check.update(param.detach().cpu().numpy().tobytes())
    return check.hexdigest()


def load_weights(output, identity, cfg, name, rep, horizon, checksum):
    path = output / "models" / f"{name}_{rep}" / f"weights_{horizon}.pt"
    run.require(run.file_sha256(path) == checksum, f"Checkpoint changed: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    run.require((payload["identity"], payload["algorithm"], payload["replica"], payload["rollout"]) ==
                (identity, name, rep, horizon), f"Mismatched model: {path}")
    model = (run.cmp.q_model(cfg, run.VARIANTS["DQN"]) if name == "DQN"
             else run.cmp.GlobalBatchAwarePPOPolicy(cfg).model)
    model.load_state_dict(payload["model"])
    return model.eval().requires_grad_(False)


def init_worker(output, identity, checksums):
    global CONFIG, OUTPUT, PROTOCOL, CHECKSUMS, MODELS
    torch.set_num_threads(1)
    CONFIG, OUTPUT, PROTOCOL, CHECKSUMS = run.base_config(), output, identity, checksums
    MODELS = {}


def episode(stage, key):
    profile, _, _, name, _, horizon = key
    cfg = run.config_for(CONFIG, OUTPUT, profile)
    model, checksum = None, "deterministic"
    if name != run.GREEDY:
        tag = model_key(key)
        checksum = CHECKSUMS[tag]
        if tag not in MODELS:
            MODELS[tag] = load_weights(OUTPUT, PROTOCOL, cfg, *tag, checksum)
        model = MODELS[tag]
        before = model_digest(model)
    result = run.evaluate(cfg, key[:5], model, diagnostic=stage == "validation")
    if model is not None:
        run.require(before == model_digest(model), "Frozen evaluation mutated model weights")
    # Release cyclic references to task queues, per-decision PPO records and SimPy events.
    gc.collect()
    return dict(stage=stage, horizon=horizon, checkpoint_sha=checksum, protocol_sha=PROTOCOL, **result)


def validate(raw, stages, identity, checksums):
    expected = {job for stage in stages for job in jobs(stage)}
    keys = [*run.KEYS, "horizon"]
    actual = list(raw[keys].itertuples(index=False, name=None))
    run.require(set(actual) == expected and len(expected) == len(raw), "Missing or duplicate episodes")
    run.require(raw.protocol_sha.eq(identity).all() and raw.measured_tasks.gt(0).all() and
                np.isfinite(raw[list(run.METRICS)].to_numpy()).all() and not raw.isna().any().any(),
                "Unpaired protocol or invalid test metrics")
    for key, sha in zip(actual, raw.checkpoint_sha):
        ref = "deterministic" if key[3] == run.GREEDY else checksums[model_key(key)]
        run.require(sha == ref, "Unexpected checkpoint")
    run.require(raw.groupby(["rate","seed"])[["trace_hash","measured_tasks"]].nunique().eq(1).all().all(),
                "External traces must match across all policies, profiles and checkpoints")
    totals = sum(raw[f"{g}_{t}_tasks"] for t,g in run.be.PAIRS)
    missed = sum(raw[f"{g}_{t}_missed"] for t,g in run.be.PAIRS)
    batched = sum(raw[f"{g}_{t}_batched"] for t,g in run.be.PAIRS)
    duration = 8. if "validation" in stages else 20.
    run.require(totals.eq(raw.measured_tasks).all() and
                np.allclose((totals-missed)/duration, raw.slo_goodput) and
                np.allclose(batched/totals, raw.tasks_processed_in_batch_ratio) and
                np.allclose(missed/totals, raw.violation_rate), "Task-level aggregates disagree")
    run.require(raw.loc[raw.algorithm != run.GATE, "gate_triggers"].eq(0).all() and
                raw.action_changes.le(raw.gate_triggers).all(), "Gate contamination")


def memory_limit(requested):
    # CUDA-enabled PyTorch on Windows reserves substantial commit even for CPU workers.
    if sys.platform != "win32":
        return requested
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(memory):
        return min(requested, 6)
    available = min(memory[2], memory[4]) / 2**30
    return min(requested, max(1, int((available-1.5)/2.1)))


def run_evaluation(output, identity, requested):
    manifest = pd.read_csv(output / "checkpoint_summary.csv")
    checksums = manifest.set_index(["algorithm","replica","rollout"]).sha256.to_dict()
    run.require(len(checksums) == 27 and manifest.selected.eq(manifest.rollout.eq(144)).all(),
                "Expected 27 checkpoints and fixed final evaluation")
    workers = memory_limit(requested)
    print(f"Evaluation workers: {workers}", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(output, identity, checksums)) as pool:
        results = []
        for stage, n in [("validation",162), ("main",1200), ("gate",360)]:
            folder = output / "episodes" / stage
            folder.mkdir(exist_ok=True, parents=True)
            paths = {k: folder / ("_".join(map(str,k))+".json") for k in jobs(stage)}
            run.require(len(paths) == n, "Unexpected evaluation grid")
            pending = {pool.submit(episode, stage, k): k for k,p in paths.items() if not p.exists()}
            start = time.monotonic()
            print(f"Starting {stage}: {len(pending)} remaining", flush=True)
            try:
                for i, f in enumerate(as_completed(pending), 1):
                    key = pending[f]
                    run.be.save_atomic(paths[key], f.result())
                    completed = n-len(pending)+i
                    elapsed = time.monotonic()-start
                    progress = dict(stage=stage, workers=workers, completed=completed, total=n,
                                    elapsed_s=round(elapsed), stage_remaining_s=round(elapsed*(n-completed)/i))
                    run.be.save_atomic(output / "progress.json", progress)
                    if i % 12 == 0 or i == len(pending):
                        print(progress, flush=True)
            except BaseException:
                for f in pending:
                    f.cancel()
                raise
            raw = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for p in paths.values()])
            validate(raw, [stage], identity, checksums)
            run.require(raw.stage.eq(stage).all(), "Mismatched phase")
            run.save_csv(raw, output / f"{stage}_episode_summary.csv")
            if stage == "validation":
                validation = raw.groupby(["algorithm","replica","horizon"])[list(run.METRICS)].mean()
                validation.reset_index().to_csv(output / "validation_summary.csv", index=False)
                print("Independent validation (diagnostic only)", flush=True)
                print(validation.groupby(["algorithm","horizon"])[["slo_goodput","p99_e2e"]].mean(), flush=True)
            else:
                results.append(raw)
    data = pd.concat(results, ignore_index=True)
    validate(data, ["main","gate"], identity, checksums)
    run.save_csv(data, output / "episode_summary.csv")
    print("All 1,560 formal episodes verified", flush=True)
