"""Compare saved Actors on identical pre-dispatch states and closed-loop traces."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import global_ppo_dynamic_response as original
from src.experiments import global_ppo_queue_failure_replay as failure
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder
from src.workload.trace import file_sha256


OUTPUT = Path("outputs/global_ppo_queue_checkpoint_replay")
HORIZONS = (24, 48, 72)
REPLICAS = (1, 3)
REFERENCE = ((1, 72), (3, 72))
MODELS = {}


def checkpoint(replica, horizon):
    return original.DYNAMIC / f"combined_replica_{replica}_horizon_{horizon}.pt"


def initialize(config_path, extra_dir=None, probe_only=False):
    original.initialize(config_path)
    MODELS.clear()
    for replica in REPLICAS:
        for horizon in HORIZONS:
            if probe_only and (replica, horizon) not in REFERENCE:
                continue
            path = checkpoint(replica, horizon)
            payload = torch.load(path, weights_only=True, map_location="cpu")
            if (payload["replica"], payload["horizon"], payload["scenario"], payload["ppo"]) != (
                    replica, horizon, "combined", original._CONFIG["ppo"]):
                raise AssertionError(f"Unexpected checkpoint metadata: {path}")
            MODELS[replica, horizon] = original.GlobalBatchAwarePPOPolicy(original._CONFIG, checkpoint=path).model
    if extra_dir is not None:
        for path in sorted(Path(extra_dir).glob("replica3_rollout_*.pt")):
            horizon = int(path.stem.rsplit("_", 1)[1])
            if horizon < 60:
                continue
            MODELS["rerun3", horizon] = original.GlobalBatchAwarePPOPolicy(original._CONFIG, checkpoint=path).model


class CaptureEncoder(GlobalBatchAwareEncoder):
    def __init__(self, config, start, end):
        super().__init__(config)
        self.start, self.end = start, end
        self.states = []

    def encode(self, sim, task, horizon_s=None):
        encoded = super().encode(sim, task, horizon_s)
        if self.start <= sim.env.now < self.end:
            self.states.append((float(sim.env.now), task.task_type, float(task.slo_s), encoded))
        return encoded


def score_states(states, target, source, keys):
    features = torch.from_numpy(np.stack([s[3].node_features for s in states]))
    masks = torch.from_numpy(np.stack([s[3].action_mask for s in states]))
    backlog = np.asarray([[n["committed_backlog"] for n in s[3].raw_nodes] for s in states])
    waiting = np.asarray([[n["waiting_queue_length"] for n in s[3].raw_nodes] for s in states])
    slack = np.asarray([[n["estimated_batch_completion_slack"] for n in s[3].raw_nodes] for s in states])
    normalized = backlog / np.asarray([s[2] for s in states])[:, None]
    spare = (normalized < 1.0) & (slack >= 0.0) & masks.numpy()
    spare[:, target] = False
    assert masks[:, target].all()
    observations = []
    for (replica, horizon), model in MODELS.items():
        with torch.no_grad():
            probs = model.distribution(features, masks).probs.numpy()
        if (replica, horizon) == source:
            np.testing.assert_allclose(probs, np.stack([s[4] for s in states]), atol=1e-6, rtol=1e-6)
        mass = (probs * spare).sum(axis=1)
        for i, s in enumerate(states):
            observations.append({**keys, "source_replica": source[0], "actor_replica": replica,
                                 "horizon": horizon, "time": s[0], "task_type": s[1],
                                 "waiting": waiting[i, target], "normalized_backlog": normalized[i, target],
                                 "culprit_probability": probs[i, target], "spare_probability": mass[i],
                                 "spare_count": int(spare[i].sum())})
    return observations


def replay(job):
    scenario, seed, event, probe_only = job
    arrivals = original.workload(seed, original.DURATION)
    network, compute, _ = original.build_scenario(original._CONFIG, scenario, seed + 200000, original.WINDOWS)
    trace_hash = original._trace_hash(arrivals, network, compute)
    score, windows, runs = [], [], []
    if event is not None:
        if trace_hash != event["trace_hash"]:
            raise AssertionError("Accident trace hash differs")
        start, first_50 = event["onset"], event["first_50"]
        nodes = [n["node_id"] for c in original._CONFIG["topology"]["centers"] for n in c["nodes"]]
        target = nodes.index(event["node"])
    for identity, model in MODELS.items():
        if probe_only and identity not in REFERENCE:
            continue
        replica, horizon = identity
        policy = failure.RecordedPolicy(model, seed, None)
        capture = event is not None and identity in REFERENCE
        if capture:
            policy.inner.encoder = CaptureEncoder(original._CONFIG, start - 0.5, first_50 + 0.001)
        sim = original.SafeReorderGlobalSimulator(original._CONFIG, arrivals, policy, network, compute)
        result = sim.run(original.RATE, None, original.LAMBDA_REF_RR, scenario)
        keys = {"scenario": scenario, "seed": seed, "replica": replica, "horizon": horizon}
        first = next((row[0] for row in policy.rows if max(row[5]) >= failure.FAILURE_QUEUE), np.nan)
        runs.append({**keys, "trace_hash": trace_hash, "first_50": first,
                     **{m: result.summary[m] for m in (*original.METRICS, "max_queue_depth")}})
        if event is None:
            continue
        if identity == (3, 72):
            prefix = [row for row in policy.rows if row[0] < start]
            if failure.decision_digest(prefix) != event["prefix_sha256"] or first != first_50:
                raise AssertionError("Historical accident prefix differs")
        for label, low, high in (("preceding", start - 0.5, start), ("growth", start, first_50)):
            detail = failure.summarize_interval(scenario, seed, "", policy.rows, sim.tasks, low, high, label, nodes)
            metrics = {k: v for k, v in detail[target].items() if k not in ("arm", "seed", "scenario")}
            windows.append({**keys, **metrics})
        if capture:
            by_time = {row[0]: row[4] for row in policy.rows}
            states = [(*state, by_time[state[0]]) for state in policy.inner.encoder.states]
            score.extend(score_states(states, target, identity, {"scenario": scenario, "seed": seed,
                         "node": event["node"], "onset": start, "first_50": first_50}))
    return score, windows, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extra-dir", type=Path)
    parser.add_argument("--probe-only", action="store_true", help="Run only the two reference trajectories")
    parser.add_argument("--scenario", choices=("combined", "static"), nargs="+", default=("combined", "static"))
    args = parser.parse_args()
    events = pd.read_csv(failure.OUTPUT / "onset_summary.csv", float_precision="round_trip")
    events = {(r["scenario"], r["seed"]): r for r in events.to_dict("records") if r["suspect_crossed_50"]}
    jobs = [(scenario, seed, events.get((scenario, seed)), args.probe_only)
            for scenario in args.scenario for seed in original.EVAL_SEEDS
            if not args.probe_only or (scenario, seed) in events]
    scores, windows, runs = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.config, args.extra_dir, args.probe_only)) as pool:
        for job, (s, w, r) in zip(jobs, pool.map(replay, jobs)):
            scores.extend(s)
            windows.extend(w)
            runs.extend(r)
            print(f"replayed {job[0]}/{job[1]}", flush=True)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(scores)
    frame["band"] = pd.cut(frame.waiting, [-1, 5, 11, np.inf], labels=["0–5", "6–11", "12+"])
    frame["phase"] = np.where(frame.time < frame.onset, "preceding", "growth")
    keys = ["scenario", "seed", "source_replica", "actor_replica", "horizon", "band", "task_type"]
    metrics = ["culprit_probability", "spare_probability", "spare_count"]
    frame.groupby(keys, observed=True)[metrics].agg(["mean", "size"]).to_csv(output / "actor_band_summary.csv")
    high = frame[(frame.source_replica == 3) & (frame.waiting >= 12)]
    by_seed = high.groupby(["scenario", "seed", "actor_replica", "horizon"])[metrics].mean()
    by_seed.groupby(level=["scenario", "actor_replica", "horizon"]).agg(["mean", "size"]).to_csv(
        output / "high_backlog_actor_summary.csv")
    frame.to_csv(output / "common_states.csv", index=False)
    pd.DataFrame(windows).to_csv(output / "closed_loop_window_summary.csv", index=False)
    run_frame = pd.DataFrame(runs)
    run_frame.to_csv(output / "closed_loop_run_summary.csv", index=False)
    historical = pd.read_csv(original.OUTPUT / "cross_runs.csv").query("phase == 'all' and train == 'combined_train'")
    fixed = run_frame[run_frame.horizon.eq(72) & run_frame.replica.isin(REPLICAS)].copy()
    fixed["replica"] = fixed.replica.astype(int)
    checks = fixed.merge(historical, on=["scenario", "seed", "replica", "trace_hash"], validate="one_to_one")
    if len(checks) != len(jobs) * len(REFERENCE) or any(
            not np.allclose(checks[f"{metric}_x"], checks[f"{metric}_y"], rtol=0, atol=1e-10)
            for metric in (*original.METRICS, "max_queue_depth")):
        raise AssertionError("Original 72-rollout replay metrics differ")
    paths = [(r, h, checkpoint(r, h)) for r in REPLICAS for h in HORIZONS
             if not args.probe_only or (r, h) in REFERENCE]
    if args.extra_dir is not None:
        paths.extend(("rerun3", int(p.stem.rsplit("_", 1)[1]), p)
                     for p in sorted(args.extra_dir.glob("replica3_rollout_*.pt"))
                     if int(p.stem.rsplit("_", 1)[1]) >= 60)
    pd.DataFrame([{"replica": r, "horizon": h, "path": p.as_posix(), "sha256": file_sha256(p)}
                  for r, h, p in paths]).to_csv(output / "checkpoint_summary.csv", index=False)


if __name__ == "__main__":
    main()
