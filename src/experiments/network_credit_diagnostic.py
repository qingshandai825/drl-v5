"""Paired network-delay intervention at decisions visited by frozen Network-only PPO."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.core.network import TracePoint
from src.experiments.global_batch_aware_ppo_diagnosis import TrackedBatchAwareGreedy
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    CHECKPOINT_DIR, RATE, ROLLOUT_HORIZON, ROLLOUT_MARGIN, WINDOWS,
    _diagnostic_config, run_timeline,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = Path("outputs/network_credit_diagnostic")
SEEDS = tuple(range(182101, 182107))
REPLICAS = (1, 2, 3)
PHASES = {"low": (1.0, 1.35), "high": (2.25, 2.75)}
HORIZON = 0.6
COST_MARGIN = 0.05
PREDICTION_MARGIN = 0.001
CONDITIONS = ("low", "high")


@dataclass(frozen=True)
class Target:
    row: object
    valid: np.ndarray
    prefix: list[int]
    center: str
    affected: int
    unaffected: int
    gap_low: float
    gap_high: float


def select_target(decisions, phase, task_type, center, low, high):
    start, end = PHASES[phase]
    candidates = decisions.loc[decisions.dispatch_time.between(start, end)
                               & decisions.task_type.eq(task_type)]
    best = None
    best_margin = -np.inf
    for row in candidates.itertuples(index=False):
        nodes = json.loads(row.raw_nodes)
        valid = np.flatnonzero(json.loads(row.action_mask))
        affected = [i for i in valid if nodes[i]["center_id"] == center]
        unaffected = [i for i in valid if nodes[i]["center_id"] != center]
        for a in affected:
            for b in unaffected:
                gap = (nodes[b]["estimated_batch_completion_slack"]
                       - nodes[a]["estimated_batch_completion_slack"])
                gap_low = gap + low - nodes[a]["network_delay"]
                gap_high = gap_low + high - low
                margin = min(-gap_low, gap_high)
                if margin > best_margin:
                    best_margin = margin
                    best = (row, valid, a, b, gap_low, gap_high)
    if best is None:
        raise ValueError(f"No cross-center pair in {phase=} for {task_type=}")
    row, valid, a, b, gap_low, gap_high = best
    prefix = decisions.chosen_node_index.iloc[:row.decision_index].tolist()
    return Target(row, valid, prefix, center, a, b, gap_low, gap_high)


class PairedReplay:
    """Replay PPO prefix, force one action, then use deterministic batch-aware routing."""

    def __init__(self, target, delay, action, model=None):
        self.target = target
        self.delay = delay
        self.action = action
        self.model = model
        self.greedy = TrackedBatchAwareGreedy()

    def reset(self):
        self.index = 0
        self.initial_cost = None
        self.probabilities = None
        self.greedy.reset()

    def select_node(self, task, sim):
        index = self.index
        self.index += 1
        target = self.target
        if index > target.row.decision_index:
            return self.greedy.select_node(task, sim)
        cost = sim.reward_totals()
        if index < target.row.decision_index:
            return target.prefix[index]

        encoder = GlobalBatchAwareEncoder(sim.config)
        state = encoder.encode(sim, task, ROLLOUT_HORIZON)
        digest = hashlib.sha256(task.task_id.encode() + state.node_features.tobytes()
                                + state.critic_features.tobytes()
                                + state.action_mask.tobytes()).hexdigest()
        prefix_cost = (target.row.prefix_holding_cost, target.row.prefix_deadline_misses)
        if digest != target.row.state_digest or cost != prefix_cost:
            raise AssertionError("Replay diverged before intervention")
        if not state.action_mask[self.action] or sim.env.now != target.row.dispatch_time:
            raise AssertionError("Invalid replay action or dispatch time")
        self.initial_cost = cost
        trace = sim.centers[target.center].network_trace
        trace.points.append(TracePoint(sim.env.now, self.delay))
        trace.points.sort(key=lambda point: point.time)
        if trace.value_at(sim.env.now) != self.delay:
            raise AssertionError("Network intervention did not take effect")
        if self.model is not None:
            state = encoder.encode(sim, task, ROLLOUT_HORIZON)
            features = torch.as_tensor(state.node_features).unsqueeze(0)
            mask = torch.as_tensor(state.action_mask).unsqueeze(0)
            with torch.no_grad():
                self.probabilities = self.model.distribution(features, mask).probs[0].numpy()
        return int(self.action)


def replay(config, arrivals, network, compute, target, delay, action, model=None):
    policy = PairedReplay(target, delay, action, model)
    sim = SafeReorderGlobalSimulator(config, arrivals, policy, network, compute)
    sim.start()
    sim.env.run(until=target.row.dispatch_time + HORIZON)
    holding, misses = sim.reward_totals()
    initial_holding, initial_misses = policy.initial_cost
    return (holding - initial_holding, misses - initial_misses), policy.probabilities


def split_sign(paired):
    """A reproducible sign must exceed the same practical margin in both batches."""
    means = paired.mean(axis=-1)
    if (means > COST_MARGIN).all():
        return 1
    if (means < -COST_MARGIN).all():
        return -1
    return 0


def summarize_target(target, costs, probs, factual, normalized, state):
    a, b = np.searchsorted(target.valid, [target.affected, target.unaffected])
    action = int(np.searchsorted(target.valid, target.row.chosen_node_index))
    gaps = costs[..., a] - costs[..., b]
    pair_signs = [split_sign(gap) for gap in gaps]
    # Center on the frozen actor's expected cost, separately for each paired future.
    credit = costs[factual] @ probs[factual] - costs[factual, ..., action]
    credit_sign = split_sign(credit)
    sign = int(np.sign(normalized))
    aligned = credit_sign == sign if credit_sign and sign else None
    response = (probs[1, a] - probs[1, b]) - (probs[0, a] - probs[0, b])
    stable_flip = pair_signs[0] * pair_signs[1] == -1

    top_actions = []
    for condition in costs:
        by_batch = condition.mean(axis=1)
        best = np.argsort(by_batch, axis=1)[:, :2]
        margins = by_batch[np.arange(2), best[:, 1]] - by_batch[np.arange(2), best[:, 0]]
        top_actions.append(int(target.valid[best[0, 0]])
                           if best[0, 0] == best[1, 0] and min(margins) > COST_MARGIN else None)
    state.update({
        "dispatch_time": target.row.dispatch_time, "task_id": target.row.task_id,
        "decision_index": target.row.decision_index, "state_digest": target.row.state_digest,
        "affected_center": target.center, "affected_action": target.affected,
        "unaffected_action": target.unaffected, "selected_action": target.row.chosen_node_index,
        "predicted_low_gap_ms": 1000 * target.gap_low,
        "predicted_high_gap_ms": 1000 * target.gap_high,
        "predicted_flip": min(-target.gap_low, target.gap_high) > PREDICTION_MARGIN,
        "low_pair_sign": pair_signs[0], "high_pair_sign": pair_signs[1],
        "stable_pair_flip": stable_flip,
        "rank_flip_orientation": pair_signs[1] if stable_flip else 0,
        "low_stable_best": top_actions[0], "high_stable_best": top_actions[1],
        "stable_best_changes": None not in top_actions and top_actions[0] != top_actions[1],
        "selected_probability": target.row.selected_probability,
        "actor_relative_probability_change": response,
        "actor_matches_flip": bool(np.sign(response) == -pair_signs[1]) if stable_flip else None,
        "reference_credit_sign": credit_sign, "normalized_gae": normalized,
        "credit_aligned": aligned,
    })
    for c, label in enumerate(CONDITIONS):
        for batch in range(2):
            state[f"{label}_gap_batch_{batch + 1}"] = gaps[c, batch].mean()
            state[f"{label}_gap_se_batch_{batch + 1}"] = (
                gaps[c, batch].std(ddof=1) / np.sqrt(costs.shape[2]))
    for batch in range(2):
        state[f"credit_batch_{batch + 1}"] = credit[batch].mean()
        state[f"credit_se_batch_{batch + 1}"] = credit[batch].std(ddof=1) / np.sqrt(costs.shape[2])
    return state


def init_worker(config_path, checkpoint_dir):
    torch.set_num_threads(1)
    global CONFIG, MODELS, CHECKPOINTS
    CONFIG = _diagnostic_config(load_config(config_path))
    CHECKPOINTS = Path(checkpoint_dir)
    MODELS = {}


def checkpoint_path(directory, replica):
    return Path(directory) / f"network_replica_{replica}_horizon_72.pt"


def run_cell(job):
    replica, seed, repeats = job
    config = CONFIG
    if replica not in MODELS:
        MODELS[replica] = GlobalBatchAwarePPOPolicy(
            config, checkpoint=checkpoint_path(CHECKPOINTS, replica)).model
    model = MODELS[replica]
    run = run_timeline(config, model, "network", replica, seed)
    original = run.simulator.workload
    network, compute, _ = build_scenario(config, "network", seed + 200000, WINDOWS)
    disturbance = next(row for row in network if row["time"] == WINDOWS["network"][0])
    center, high = disturbance["center_id"], disturbance["network_delay_s"]
    low = next(row["network_delay_s"] for row in network
               if row["center_id"] == center and row["time"] == 0.0)
    advantages = torch.as_tensor(run.advantages, dtype=torch.float32)
    normalized = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    states, branches = [], []
    for phase_index, phase in enumerate(CONDITIONS):
        task_type = ("resnet", "bert")[(seed + replica + phase_index) % 2]
        target = select_target(run.decisions, phase, task_type, center, low, high)
        index = target.row.decision_index
        if original[index].task_id != target.row.task_id:
            raise AssertionError("Workload and frozen trajectory differ at target")
        history = original[:index + 1]
        shape = (2, 2, repeats, len(target.valid))
        costs, probs = np.empty(shape), np.empty((2, len(target.valid)))
        key = {"replica": replica, "seed": seed, "factual_phase": phase, "task_type": task_type}
        for batch in range(2):
            for repeat in range(repeats):
                future_seed = int(np.random.SeedSequence([seed, replica, phase_index, batch, repeat])
                                  .generate_state(1, dtype=np.uint64)[0])
                future = generate_workload_trace(RATE, HORIZON, config["workload"]["task_mix"],
                                                 config["workload"]["slo_s"], future_seed)
                arrivals = history + [replace(row, task_id=f"future_{row.task_id}",
                                              arrival_time=target.row.dispatch_time + row.arrival_time)
                                      for row in future]
                for condition, delay in enumerate((low, high)):
                    for k, action in enumerate(target.valid):
                        capture = batch == repeat == k == 0
                        result, probability = replay(config, arrivals, network, compute, target,
                                                     delay, action, model if capture else None)
                        if capture:
                            duplicate, _ = replay(config, arrivals, network, compute,
                                                  target, delay, action)
                            if result != duplicate:
                                raise AssertionError("Deterministic duplicate replay differs")
                            probs[condition] = probability[target.valid]
                        holding, misses = result
                        reward = config["reward"]
                        cost = float(reward["alpha"] * holding + reward["beta"] * misses)
                        costs[condition, batch, repeat, k] = cost
                        branches.append({**key, "condition": CONDITIONS[condition], "delay_s": delay,
                                         "batch": batch + 1, "future_seed": future_seed,
                                         "action": action, "holding_cost": holding,
                                         "deadline_misses": misses, "total_cost": cost})
        if not np.array_equal(probs[phase_index], np.asarray(json.loads(target.row.probabilities))[target.valid]):
            raise AssertionError("Factual network replay changed frozen actor probabilities")
        states.append(summarize_target(target, costs, probs, phase_index, float(normalized[index]),
                                       {**key, "raw_gae": float(advantages[index]),
                                        "low_network_s": low, "high_network_s": high}))
    return states, branches


def aggregate(states):
    rows = []
    for name, group in [("all", states), *states.groupby("replica"), *states.groupby("factual_phase")]:
        flips = group[group.stable_pair_flip]
        rows.append({
            "group": name, "states": len(group), "predicted_flips": int(group.predicted_flip.sum()),
            "stable_pair_flips": len(flips), "stable_best_changes": int(group.stable_best_changes.sum()),
            "actor_matches_flip": int(flips.actor_matches_flip.eq(True).sum()),
            "stable_credit_states": int(group.credit_aligned.notna().sum()),
            "credit_aligned": int(group.credit_aligned.eq(True).sum()),
            "flip_stable_credit_states": int(flips.credit_aligned.notna().sum()),
            "flip_credit_aligned": int(flips.credit_aligned.eq(True).sum()),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--checkpoint-dir", default=CHECKPOINT_DIR, type=Path)
    parser.add_argument("--output-dir", default=OUTPUT, type=Path)
    parser.add_argument("--seeds", nargs="+", default=SEEDS, type=int)
    parser.add_argument("--replicas", nargs="+", default=REPLICAS, choices=REPLICAS, type=int)
    parser.add_argument("--futures-per-batch", default=12, type=int)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    if args.futures_per_batch < 2:
        parser.error("--futures-per-batch must be at least two")
    jobs = [(r, s, args.futures_per_batch) for r in args.replicas for s in args.seeds]
    states, branches = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(args.config, args.checkpoint_dir)) as pool:
        for job, (cell_states, cell_branches) in zip(jobs, pool.map(run_cell, jobs)):
            states.extend(cell_states)
            branches.extend(cell_branches)
            print(f"completed replica={job[0]} seed={job[1]}", flush=True)
    states = pd.DataFrame(states)
    summary = aggregate(states)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    states.to_csv(args.output_dir / "state_summary.csv", index=False)
    summary.to_csv(args.output_dir / "diagnostic_summary.csv", index=False)
    pd.DataFrame(branches).to_csv(args.output_dir / "branch_costs.csv", index=False)
    pd.DataFrame([{"replica": r, "checkpoint": path.as_posix(), "sha256": file_sha256(path)}
                  for r in args.replicas for path in [checkpoint_path(args.checkpoint_dir, r)]]
                 ).to_csv(args.output_dir / "checkpoint_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
