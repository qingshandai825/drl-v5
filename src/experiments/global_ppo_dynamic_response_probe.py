"""Common-state counterfactuals for frozen global routing policies."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from src.core.network import TracePoint
from src.experiments import global_ppo_dynamic_response as experiment
from src.experiments.global_ppo_final_combined_load_benchmark import _baseline_policy
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import WorkloadRecord


WINDOWS = {"network": (2.0, 6.0), "compute": (2.0, 6.0)}
TARGETS = ((1.0, "resnet"), (1.5, "bert"), (2.5, "resnet"), (3.0, "bert"))
HORIZON = 0.6
COST_TOLERANCE = 0.05


class ReplayPolicy:
    """Use a shared greedy prefix and continuation, forcing one routing action."""

    def __init__(self, target, action=None, shift=None, capture=False, prefix=None):
        self.greedy = _baseline_policy("batch_aware_greedy")
        self.target = target
        self.action = action
        self.shift = shift
        self.capture = capture
        self.prefix = prefix
        self.encoder = GlobalBatchAwareEncoder(experiment._CONFIG)
        self.index = 0
        self.actions = []

    def reset(self):
        self.greedy.reset()

    def select_node(self, task, sim):
        ordinal = self.index
        self.index += 1
        if ordinal < self.target:
            if self.prefix is not None:
                return self.prefix[ordinal]
            action = self.greedy.select_node(task, sim)
            self.actions.append(action)
            return action
        if ordinal == self.target:
            state = self.encoder.encode(sim, task)
            self.digest = hashlib.sha256(task.task_id.encode() + state.node_features.tobytes()
                                         + state.action_mask.tobytes()).hexdigest()
            self.initial_cost = sim.reward_totals()
            self.valid = np.flatnonzero(state.action_mask)
            if self.shift is not None:
                kind, target, value = self.shift
                if kind == "network":
                    trace = sim.centers[target].network_trace
                else:
                    trace = next(node.slowdown_trace for node in sim.nodes if node.node_id == target)
                trace.points = sorted([*trace.points, TracePoint(sim.env.now, value)],
                                      key=lambda point: point.time)
                assert trace.value_at(sim.env.now) == value
                state = self.encoder.encode(sim, task)
            if self.capture:
                with torch.no_grad():
                    features = torch.as_tensor(state.node_features).unsqueeze(0)
                    mask = torch.as_tensor(state.action_mask).unsqueeze(0)
                    self.probabilities = {
                        key: model.distribution(features, mask).probs.squeeze(0).numpy().copy()
                        for key, model in experiment._MODELS.items()
                    }
            if self.action is not None:
                assert self.action in self.valid
                return self.action
        return self.greedy.select_node(task, sim)


def run_branch(arrivals, network, compute, ordinal, end, **policy_args):
    experiment_config = {**experiment._CONFIG["experiment"], "warmup_s": 0, "measurement_s": end}
    config = {**experiment._CONFIG, "experiment": experiment_config}
    policy = ReplayPolicy(ordinal, **policy_args)
    sim = SafeReorderGlobalSimulator(config, arrivals, policy, network, compute)
    sim.start()
    sim.env.run(until=end)
    holding, misses = sim.reward_totals()
    initial_holding, initial_misses = policy.initial_cost
    reward = config["reward"]
    cost = reward["alpha"] * (holding - initial_holding) + reward["beta"] * (misses - initial_misses)
    return policy, float(cost)


def probe_cell(job):
    seed, phase_start, task_type, futures = job
    config = experiment._CONFIG
    arrivals = experiment.workload(seed, 8.0)
    ordinal = next(i for i, task in enumerate(arrivals)
                   if task.arrival_time >= phase_start and task.task_type == task_type)
    task = arrivals[ordinal]
    now = task.arrival_time
    network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
    source_network = next(row for row in network if row["time"] == 2.0)
    targets = [row for row in compute if row["time"] == 2.0]
    source_compute = targets[seed % len(targets)]
    base_network = next(row["network_delay_s"] for row in network
                        if row["time"] == 0 and row["center_id"] == source_network["center_id"])
    normal = config["compute_dynamics"]["normal_factor"]
    disturbed = now >= 2.0
    shifts = {
        "base": None,
        "network": ("network", source_network["center_id"],
                    base_network if disturbed else source_network["network_delay_s"]),
        "compute": ("compute", source_compute["node_id"],
                    normal if disturbed else source_compute["slowdown_factor"]),
    }
    end = now + HORIZON
    history = arrivals[:ordinal + 1]
    reference, _ = run_branch(history, network, compute, ordinal, end)
    branch_rows, prediction_rows = [], []
    for future in range(futures):
        suffix = experiment.workload(100000000 + seed * 100 + future, HORIZON)
        future_arrivals = history + [
            WorkloadRecord(f"future_{row.task_id}", now + row.arrival_time, row.task_type, row.slo_s)
            for row in suffix
        ]
        for condition, shift in shifts.items():
            for i, action in enumerate(reference.valid):
                branch, cost = run_branch(
                    future_arrivals, network, compute, ordinal, end, action=int(action),
                    shift=shift, capture=future == 0 and i == 0, prefix=reference.actions)
                assert branch.digest == reference.digest and branch.initial_cost == reference.initial_cost
                assert np.array_equal(branch.valid, reference.valid)
                row = {"state": f"{seed}:{ordinal}", "seed": seed, "time": now,
                       "task_type": task_type, "source_regime": "disturbed" if disturbed else "normal",
                       "condition": condition, "action": int(action), "state_digest": reference.digest}
                if shift is not None:
                    row.update(target=shift[1], intervention_value=shift[2])
                branch_rows.append({**row, "future": future, "cost": cost})
                if future == 0 and i == 0:
                    for (group, replica), probs in branch.probabilities.items():
                        prediction_rows.extend({**row, "action": int(a), "train": group,
                                                "replica": replica, "probability": probs[a]}
                                               for a in reference.valid)
                if future == 0 and i == 0:
                    _, repeated_cost = run_branch(future_arrivals, network, compute, ordinal, end,
                                                  action=int(action), shift=shift,
                                                  prefix=reference.actions)
                    assert cost == repeated_cost
    return branch_rows, prediction_rows


def score_state(costs, probabilities, shift):
    base = costs["base"].to_numpy()
    after = costs[shift].to_numpy()
    base_probability = probabilities["base"].to_numpy()
    after_probability = probabilities[shift].to_numpy()
    delta_probability = after_probability - base_probability
    ranks = np.triu_indices(base.shape[1], k=1)
    before_pairs = (base[:, :, None] - base[:, None, :])[:, ranks[0], ranks[1]]
    after_pairs = (after[:, :, None] - after[:, None, :])[:, ranks[0], ranks[1]]
    mid = len(base) // 2
    before_halves = np.array([before_pairs[:mid].mean(axis=0), before_pairs[mid:].mean(axis=0)])
    after_halves = np.array([after_pairs[:mid].mean(axis=0), after_pairs[mid:].mean(axis=0)])
    stable_flip = ((before_halves > COST_TOLERANCE).all(axis=0)
                   & (after_halves < -COST_TOLERANCE).all(axis=0)) | (
                   (before_halves < -COST_TOLERANCE).all(axis=0)
                   & (after_halves > COST_TOLERANCE).all(axis=0))
    mean_after = after.mean(axis=0)
    raw_gain = (base - after) @ delta_probability
    normalized_gain = raw_gain.mean() / max(np.ptp((base - after).mean(axis=0)), COST_TOLERANCE)
    new_best = mean_after <= mean_after.min() + COST_TOLERANCE
    preference_move = delta_probability[ranks[0]] - delta_probability[ranks[1]]
    return {
        "interaction_cost_gain": raw_gain.mean(),
        "normalized_interaction_gain": normalized_gain,
        "post_shift_cost_gain": -mean_after @ delta_probability,
        "total_probability_shift": np.abs(delta_probability).sum() / 2,
        "new_best_probability_change": delta_probability[new_best].sum(),
        "stable_flip_pairs": int(stable_flip.sum()),
        "stable_flip_alignment": float(np.mean(-np.sign(after_halves[0, stable_flip])
                                               * preference_move[stable_flip])) if stable_flip.any() else np.nan,
        "both_future_halves_positive": bool(raw_gain[:mid].mean() > 0 and raw_gain[mid:].mean() > 0),
    }


def probe_summaries(branches, predictions, output, suffix=""):
    by_state = {key: frame.pivot(index=["future", "action"], columns="condition",
                                values="cost").unstack("action")
                for key, frame in branches.groupby("state")}
    rows = []
    for (state, group, replica), frame in predictions.groupby(["state", "train", "replica"]):
        probabilities = frame.pivot(index="action", columns="condition", values="probability")
        costs = by_state[state]
        assert list(costs["base"].columns) == list(probabilities.index)
        assert np.allclose(probabilities.sum(), 1)
        for shift in ("network", "compute"):
            rows.append({"state": state, "seed": int(frame.seed.iloc[0]), "train": group,
                         "replica": replica, "shift": shift, "source_regime": frame.source_regime.iloc[0],
                         **score_state(costs, probabilities, shift)})
    scores = pd.DataFrame(rows)
    scores.to_csv(output / f"probe_state_scores{suffix}.csv", index=False)
    metrics = ["interaction_cost_gain", "normalized_interaction_gain", "post_shift_cost_gain",
               "total_probability_shift", "new_best_probability_change", "stable_flip_alignment"]
    records = []
    for shift, group_scores in scores.groupby("shift"):
        for subset, selected in (("all", group_scores),
                                 ("stable_flip", group_scores[group_scores.stable_flip_pairs > 0])):
            if selected.empty:
                continue
            for metric in metrics:
                if subset == "all" and metric == "stable_flip_alignment":
                    continue
                cells = selected.groupby(["replica", "seed", "train"])[metric].mean().unstack("train")
                cells["combined_minus_static_train"] = cells.combined_train - cells.static_train
                for group, values in cells.items():
                    by_replica = values.groupby(level="replica").mean()
                    records.append({"shift": shift, "subset": subset, "train": group, "metric": metric,
                                    "states": selected.state.nunique(), "seeds": selected.seed.nunique(),
                                    **experiment.paired_interval(values.unstack("seed").to_numpy()),
                                    **{f"replica_{rep}": value for rep, value in by_replica.items()}})
    pd.DataFrame(records).to_csv(output / f"probe_paired{suffix}_summary.csv", index=False)


def run_probe(args):
    seeds = experiment.PROBE_SEEDS[:1] if args.smoke else experiment.PROBE_SEEDS
    targets = TARGETS[:1] if args.smoke else TARGETS
    futures = 2 if args.smoke else args.futures
    jobs = [(seed, start, task_type, futures) for seed in seeds for start, task_type in targets]
    branch_rows, prediction_rows = [], []
    with ProcessPoolExecutor(args.workers, initializer=experiment.initialize,
                             initargs=(args.config,)) as pool:
        for index, (branches, predictions) in enumerate(pool.map(probe_cell, jobs), start=1):
            branch_rows.extend(branches)
            prediction_rows.extend(predictions)
            print(f"Paired probe: {index}/{len(jobs)} states", flush=True)
    branches, predictions = pd.DataFrame(branch_rows), pd.DataFrame(prediction_rows)
    assert branches.state.nunique() == len(jobs)
    assert branches.groupby("state").state_digest.nunique().eq(1).all()
    assert branches.groupby(["state", "condition", "action"]).future.nunique().eq(futures).all()
    assert predictions.groupby(["state", "condition", "action"]).size().eq(6).all()
    branches.to_csv(args.output / "probe_branches.csv", index=False)
    predictions.to_csv(args.output / "probe_predictions.csv", index=False)
    probe_summaries(branches, predictions, args.output)
    if futures > 4:
        probe_summaries(branches[branches.future < 4], predictions, args.output, "_k4")
