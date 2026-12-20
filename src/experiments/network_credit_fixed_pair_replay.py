"""Re-estimate the 36 preselected network-credit pairs on fresh paired arrivals."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.experiments import network_credit_diagnostic as pilot
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = pilot.OUTPUT / "fixed_pair_replay"
FUTURES_PER_BATCH = 64
# Two-sided 95% Student t critical values at 63 and 127 degrees of freedom.
T_BATCH = 1.9983405425
T_POOLED = 1.9788195347
SEED_NAMESPACE = 20418211
KEY = ["replica", "seed", "factual_phase"]


def verify_target(run, saved):
    row = next(run.decisions.iloc[saved.decision_index:saved.decision_index + 1]
               .itertuples(index=False))
    if (row.task_id != saved.task_id or row.state_digest != saved.state_digest
            or row.dispatch_time != saved.dispatch_time or row.task_type != saved.task_type
            or row.chosen_node_index != saved.selected_action):
        raise AssertionError(f"Frozen state differs at replica {saved.replica}, seed {saved.seed}")
    valid = np.flatnonzero(json.loads(row.action_mask))
    nodes = json.loads(row.raw_nodes)
    a, b = saved.affected_action, saved.unaffected_action
    if (a not in valid or b not in valid or nodes[a]["center_id"] != saved.affected_center
            or nodes[b]["center_id"] == saved.affected_center):
        raise AssertionError("Frozen action pair no longer matches the saved intervention")
    factual_delay = saved.low_network_s if saved.factual_phase == "low" else saved.high_network_s
    if nodes[a]["network_delay"] != factual_delay:
        raise AssertionError("Frozen state no longer has the saved factual network delay")
    prefix = run.decisions.chosen_node_index.iloc[:row.decision_index].tolist()
    return pilot.Target(row, valid, prefix, saved.affected_center, a, b,
                        saved.predicted_low_gap_ms / 1000, saved.predicted_high_gap_ms / 1000)


def collect_state(run, saved, network, compute):
    config = pilot.CONFIG
    target = verify_target(run, saved)
    history = run.simulator.workload[:saved.decision_index + 1]
    if history[-1].task_id != saved.task_id:
        raise AssertionError("Frozen workload differs at target")
    delays = (saved.low_network_s, saved.high_network_s)
    reward = config["reward"]
    records = []
    for batch in range(2):
        for repeat in range(FUTURES_PER_BATCH):
            future_seed = int(np.random.SeedSequence([
                SEED_NAMESPACE, saved.seed, saved.replica,
                pilot.CONDITIONS.index(saved.factual_phase), batch, repeat,
            ]).generate_state(1, dtype=np.uint64)[0])
            future = generate_workload_trace(pilot.RATE, pilot.HORIZON,
                                             config["workload"]["task_mix"],
                                             config["workload"]["slo_s"], future_seed)
            arrivals = history + [replace(task, task_id=f"future_{task.task_id}",
                                          arrival_time=saved.dispatch_time + task.arrival_time)
                                  for task in future]
            record = {key: getattr(saved, key) for key in KEY}
            record.update(batch=batch + 1, future_seed=future_seed)
            for condition, delay in zip(pilot.CONDITIONS, delays):
                for label, action in (("affected", target.affected), ("other", target.unaffected)):
                    (holding, misses), _ = pilot.replay(
                        config, arrivals, network, compute, target, delay, action)
                    record[f"{condition}_{label}_holding"] = holding
                    record[f"{condition}_{label}_misses"] = misses
                    record[f"{condition}_{label}_cost"] = reward["alpha"] * holding + reward["beta"] * misses
                record[f"{condition}_gap"] = record[f"{condition}_affected_cost"] - record[f"{condition}_other_cost"]
            record["network_shift"] = record["high_gap"] - record["low_gap"]
            records.append(record)
    return records


def run_cell(saved_rows):
    replica, seed = saved_rows[0].replica, saved_rows[0].seed
    config = pilot.CONFIG
    if replica not in pilot.MODELS:
        path = pilot.checkpoint_path(pilot.CHECKPOINTS, replica)
        pilot.MODELS[replica] = pilot.GlobalBatchAwarePPOPolicy(config, checkpoint=path).model
    run = pilot.run_timeline(config, pilot.MODELS[replica], "network", replica, seed)
    network, compute, _ = pilot.build_scenario(config, "network", seed + 200000, pilot.WINDOWS)
    return [row for saved in saved_rows for row in collect_state(run, saved, network, compute)]


def interval_sign(lower, upper):
    if lower > pilot.COST_MARGIN:
        return 1
    if upper < -pilot.COST_MARGIN:
        return -1
    return 0


def summarize(frame):
    record = {}
    for name in ("low_gap", "high_gap", "network_shift"):
        data = frame[name].to_numpy().reshape(2, FUTURES_PER_BATCH)
        for label, samples, critical in (("batch_1", data[0], T_BATCH),
                                         ("batch_2", data[1], T_BATCH),
                                         ("pooled", data.ravel(), T_POOLED)):
            mean = samples.mean()
            half_width = critical * samples.std(ddof=1) / np.sqrt(len(samples))
            prefix = f"{name}_{label}"
            record.update({prefix: mean, f"{prefix}_lower95": mean - half_width,
                           f"{prefix}_upper95": mean + half_width,
                           f"{prefix}_sign": interval_sign(mean - half_width, mean + half_width)})
        first, second = (record[f"{name}_{label}_sign"] for label in ("batch_1", "batch_2"))
        record[f"{name}_replicated_sign"] = first if first == second else 0
    low, high = (record[f"{condition}_gap_replicated_sign"] for condition in pilot.CONDITIONS)
    record["replicated_flip"] = low * high == -1
    record["replicated_same_order"] = low * high == 1
    record["split_mean_flip"] = (
        pilot.split_sign(frame.low_gap.to_numpy().reshape(2, FUTURES_PER_BATCH))
        * pilot.split_sign(frame.high_gap.to_numpy().reshape(2, FUTURES_PER_BATCH)) == -1)
    record["pooled_flip"] = record["low_gap_pooled_sign"] * record["high_gap_pooled_sign"] == -1
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--checkpoint-dir", type=Path, default=pilot.CHECKPOINT_DIR)
    parser.add_argument("--pilot-dir", type=Path, default=pilot.OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    saved = pd.read_csv(args.pilot_dir / "state_summary.csv", float_precision="round_trip")
    checkpoints = pd.read_csv(args.pilot_dir / "checkpoint_summary.csv").set_index("replica")
    expected = pd.MultiIndex.from_product([pilot.REPLICAS, pilot.SEEDS, pilot.CONDITIONS], names=KEY)
    actual = saved.set_index(KEY).index
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one saved state per original replica, seed and phase")
    for replica in pilot.REPLICAS:
        path = pilot.checkpoint_path(args.checkpoint_dir, replica)
        if file_sha256(path) != checkpoints.loc[replica, "sha256"]:
            raise ValueError(f"Checkpoint hash differs from pilot: {path}")

    groups = list(saved.groupby(KEY[:2], sort=True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=pilot.init_worker,
                             initargs=(args.config, args.checkpoint_dir)) as pool:
        jobs = [[SimpleNamespace(**row) for row in group.to_dict("records")] for _, group in groups]
        for (key, _), rows in zip(groups, pool.map(run_cell, jobs)):
            records.extend(rows)
            print(f"verified and replayed replica={key[0]} seed={key[1]}", flush=True)

    costs = pd.DataFrame(records).sort_values(KEY + ["batch", "future_seed"])
    sizes = costs.groupby(KEY + ["batch"]).size()
    if (len(sizes) != 2 * len(saved) or not sizes.eq(FUTURES_PER_BATCH).all()
            or not costs.future_seed.is_unique):
        raise AssertionError("Incomplete paired samples or duplicate future seeds")
    pilot_costs = args.pilot_dir / "branch_costs.csv"
    if pilot_costs.exists():
        used = pd.read_csv(pilot_costs, usecols=["future_seed"])
        if costs.future_seed.isin(used.future_seed).any():
            raise AssertionError("A repeat reused a pilot future seed")

    rows = [{**dict(zip(KEY, key)), **summarize(group)} for key, group in costs.groupby(KEY)]
    columns = KEY + ["task_type", "task_id", "decision_index", "dispatch_time", "state_digest",
                     "affected_center", "affected_action", "unaffected_action", "low_network_s",
                     "high_network_s", "stable_pair_flip", "rank_flip_orientation"]
    states = saved[columns].rename(columns={"stable_pair_flip": "pilot_split_mean_flip",
                                           "rank_flip_orientation": "pilot_flip_orientation"})
    states = states.merge(pd.DataFrame(rows), on=KEY, validate="one_to_one")
    states.to_csv(args.output_dir / "state_summary.csv", index=False)
    costs.to_csv(args.output_dir / "paired_costs.csv", index=False)
    cols = ["pilot_split_mean_flip", "split_mean_flip", "pooled_flip", "replicated_flip",
            "replicated_same_order"]
    states = states.assign(shift_positive=states.network_shift_replicated_sign.eq(1),
                           shift_negative=states.network_shift_replicated_sign.eq(-1))
    cols += ["shift_positive", "shift_negative"]
    counts = states.groupby("replica")[cols].sum()
    counts.loc["all"] = counts.sum()
    counts.to_csv(args.output_dir / "diagnostic_summary.csv")
    print(counts.to_string())


if __name__ == "__main__":
    main()
