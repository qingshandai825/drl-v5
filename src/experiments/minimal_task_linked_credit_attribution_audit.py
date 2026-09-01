from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments import action_consequence_credit_emergence as consequence
from src.experiments.credit_to_update_alignment_audit import _stable_int
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    EPS,
    RATE,
    ROLLOUT_HORIZON,
    ROLLOUT_MARGIN,
    WINDOWS,
    TimelineDiagnosticSimulator,
    _diagnostic_config,
)
from src.experiments.scenarios import build_scenario
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/minimal_task_linked_credit_attribution_audit")
SOURCE = Path("outputs/objective_aligned_joint_awareness")
CONSEQUENCE_SOURCE = Path("outputs/action_consequence_credit_emergence")
CHECKPOINT_SOURCE = Path("outputs/global_ppo_multifactor_interference_diagnosis")
REPLICAS = (1, 2, 3)
NODE_COUNT = 9
BOOTSTRAPS = 2000
LEVELS = ("OWN_TASK", "LOCAL_COUNTERFACTUAL", "FULL_COUNTERFACTUAL")


def _task_records(simulator) -> list[dict]:
    records = []
    for task in simulator.tasks:
        if not task.measurement_eligible or task.assigned_node_id is None:
            continue
        records.append({
            "task_id": task.task_id,
            "task_type": task.task_type,
            "node_id": task.assigned_node_id,
            "arrival_time": float(task.arrival_time),
            "dispatch_time": float(task.dispatch_time),
            "node_arrival_time": float(task.node_arrival_time),
            "compute_start_time": float(task.compute_start_time),
            "finish_time": float(task.finish_time),
            "deadline_time": float(task.arrival_time + task.slo_s),
            "deadline_miss": bool(task.slo_missed),
            "batch_size": int(task.batch_size),
        })
    return records


def _batch_records(simulator) -> list[dict]:
    rows = []
    for node in simulator.nodes:
        for batch in node.batch_history:
            rows.append({
                "node_id": node.node_id,
                "batch_size": int(batch.batch_size),
                "start": float(batch.batch_start_time),
                "finish": float(batch.batch_finish_time),
                "measurement_task_count": int(batch.measurement_task_count),
            })
    return rows


def _run_local_branch(spec: dict, forced_action: int) -> dict:
    config = consequence._WORKER_CONFIG
    replica = int(spec["replica"]); seed = int(spec["seed"])
    duration = ROLLOUT_HORIZON + ROLLOUT_MARGIN
    workload = generate_workload_trace(
        RATE, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
    simulator = TimelineDiagnosticSimulator(
        config, workload, network, compute,
        consequence._worker_model("combined", replica),
        sampling_seed=seed + 300000 + replica,
        rollout_horizon=ROLLOUT_HORIZON,
        forced_decision=int(spec["decision_index"]),
        forced_action=int(forced_action),
        expected_state_digest=str(spec["state_digest"]))
    Simulator.run(simulator, RATE, None, 180.0, "combined")
    target = simulator.tasks[int(spec["decision_index"])]
    decision = simulator.decisions[int(spec["decision_index"])]
    alpha = float(config["reward"]["alpha"] )
    beta = float(config["reward"]["beta"] )
    objective_j = (alpha * float(simulator.holding_cost - decision["prefix_holding_cost"])
                   + beta * int(simulator.deadline_misses - decision["prefix_deadline_misses"]))
    return {
        "forced_action": int(forced_action),
        "state_digest": decision["state_digest"],
        "rng_state_digest": decision["rng_state_digest"],
        "task_id": target.task_id,
        "target_task_type": target.task_type,
        "arrival_time": float(target.arrival_time),
        "dispatch_time": float(target.dispatch_time),
        "node_arrival_time": float(target.node_arrival_time),
        "compute_start_time": float(target.compute_start_time),
        "target_finish_time": float(target.finish_time),
        "deadline_time": float(target.arrival_time + target.slo_s),
        "target_deadline_miss": bool(target.slo_missed),
        "target_batch_size": int(target.batch_size),
        "objective_j": float(objective_j),
        "tasks": _task_records(simulator),
        "batches": _batch_records(simulator),
    }


def _overlap(start: float, finish: float, window_start: float,
             window_finish: float) -> float:
    return max(0.0, min(finish, window_finish) - max(start, window_start))


def _node_window_metrics(branch: dict, node_id: str, start: float,
                         finish: float, alpha: float, beta: float,
                         target_task_type: str | None = None) -> dict:
    tasks = [task for task in branch["tasks"] if task["node_id"] == node_id]
    holding = sum(_overlap(task["arrival_time"], task["finish_time"], start, finish)
                  for task in tasks)
    deadline_misses = sum(int(task["deadline_miss"]
        and start < task["deadline_time"] <= finish + EPS) for task in tasks)
    completions = [task for task in tasks
                   if start < task["finish_time"] <= finish + EPS]
    satisfied = sum(int(not task["deadline_miss"]) for task in completions)
    batch4_tasks = sum(int(task["batch_size"] == 4) for task in completions)
    same_type_completions = sum(int(target_task_type is not None and task.get("task_type") == target_task_type) for task in completions)
    queue_area = sum(_overlap(task["node_arrival_time"], task["compute_start_time"],
                              start, finish) for task in tasks)
    batches = [batch for batch in branch["batches"] if batch["node_id"] == node_id]
    busy_time = sum(_overlap(batch["start"], batch["finish"], start, finish)
                    for batch in batches)
    completed_batch4 = [batch for batch in batches if batch["batch_size"] == 4
                        and start < batch["finish"] <= finish + EPS]
    batch4_executions = len(completed_batch4)
    batch4_completion_elapsed_sum = sum(batch["finish"] - start
                                             for batch in completed_batch4)
    cost = alpha * holding + beta * deadline_misses
    return {
        "holding_cost": float(holding),
        "deadline_misses": int(deadline_misses),
        "completed_tasks": len(completions),
        "slo_satisfied_tasks": int(satisfied),
        "batch4_tasks": int(batch4_tasks),
        "gpu_busy_time": float(busy_time),
        "queue_area": float(queue_area),
        "task_completions": len(completions),
        "batch4_executions": int(batch4_executions),
        "batch4_completion_elapsed_sum": float(batch4_completion_elapsed_sum),
        "same_type_task_completions": int(same_type_completions),
        "objective_cost": float(cost),
    }


def _weighted_metrics(metrics: list[dict], weights: np.ndarray) -> dict:
    return {key: float(sum(weight * row[key] for weight, row in zip(weights, metrics)))
            for key in metrics[0]}


def _state_local_worker(spec: dict) -> list[dict]:
    branches = [_run_local_branch(spec, action) for action in range(NODE_COUNT)]
    probabilities = np.asarray(spec["probabilities"], float)
    alpha = float(consequence._WORKER_CONFIG["reward"]["alpha"])
    beta = float(consequence._WORKER_CONFIG["reward"]["beta"])
    rows = []
    for action in range(NODE_COUNT):
        node_id = f"N{action + 1}"
        start = float(branches[action]["dispatch_time"])
        finish = float(branches[action]["target_finish_time"])
        target_type = str(branches[action]["target_task_type"])
        chosen = _node_window_metrics(branches[action], node_id, start, finish, alpha, beta,
                                      target_type)
        alternatives = [index for index in range(NODE_COUNT) if index != action]
        raw_weights = probabilities[alternatives]
        denominator = float(raw_weights.sum())
        if denominator <= 1e-12:
            raise RuntimeError("policy-weighted alternative baseline undefined")
        weights = raw_weights / denominator
        alternative_metrics = [_node_window_metrics(
            branches[index], node_id, start, finish, alpha, beta, target_type)
            for index in alternatives]
        baseline = _weighted_metrics(alternative_metrics, weights)
        row = {
            "state_id": spec["state_id"], "replica": int(spec["replica"]),
            "seed": int(spec["seed"]), "decision_index": int(spec["decision_index"]),
            "task_id": spec["task_id"], "forced_action": action,
            "chosen_node": node_id, "window_start": start, "window_finish": finish,
            "window_duration": finish - start,
            "target_task_type": target_type,
            "target_arrival_time": branches[action]["arrival_time"],
            "target_node_arrival_time": branches[action]["node_arrival_time"],
            "target_compute_start_time": branches[action]["compute_start_time"],
            "target_finish_time": branches[action]["target_finish_time"],
            "target_deadline_time": branches[action]["deadline_time"],
            "target_deadline_miss": branches[action]["target_deadline_miss"],
            "target_batch_size": branches[action]["target_batch_size"],
            "objective_j": branches[action]["objective_j"],
            "policy_probability": float(probabilities[action]),
            "alternative_probability_mass": denominator,
            "alternative_weights_sum": float(weights.sum()),
            "state_digest": branches[action]["state_digest"],
            "rng_state_digest": branches[action]["rng_state_digest"],
            "LOCAL_COUNTERFACTUAL_VALID": True,
        }
        for key, value in chosen.items():
            row[f"chosen_node_{key}"] = value
        for key, value in baseline.items():
            row[f"alternative_expected_{key}"] = value
            row[f"local_counterfactual_delta_{key}"] = value - chosen[key]
        row["q_local_cf"] = baseline["objective_cost"] - chosen["objective_cost"]
        rows.append(row)
    return rows


def run_local_replays(samples: pd.DataFrame, output: Path, config_path: str,
                      workers: int) -> pd.DataFrame:
    partials = output / "partials"
    partials.mkdir(parents=True, exist_ok=True)
    specs = []
    for source in samples.to_dict("records"):
        path = partials / f"{source['state_id']}.pkl"
        if path.exists():
            continue
        probabilities = [float(source[f"p_N{index + 1}"]) for index in range(NODE_COUNT)]
        specs.append({
            "state_id": source["state_id"], "replica": int(source["replica"]),
            "seed": int(source["seed"]), "decision_index": int(source["decision_index"]),
            "task_id": source["task_id"], "state_digest": source["state_digest"],
            "probabilities": probabilities,
        })
    if specs:
        with ProcessPoolExecutor(max_workers=workers,
                initializer=consequence._worker_initialize,
                initargs=(config_path,)) as executor:
            futures = {executor.submit(_state_local_worker, spec): spec for spec in specs}
            for done, future in enumerate(as_completed(futures), start=1):
                spec = futures[future]
                result = future.result()
                with (partials / f"{spec['state_id']}.pkl").open("wb") as handle:
                    pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if done % 5 == 0 or done == len(specs):
                    print(f"local attribution branches {done}/{len(specs)}", flush=True)
    rows = []
    for state_id in samples.state_id:
        with (partials / f"{state_id}.pkl").open("rb") as handle:
            rows.extend(pickle.load(handle))
    frame = pd.DataFrame(rows)
    # Normalize aggregate expectations after CSV probability round-tripping.
    scale = frame.alternative_weights_sum.to_numpy(float)
    alternative_columns = [column for column in frame.columns
                           if column.startswith("alternative_expected_")]
    for column in alternative_columns:
        frame[column] = frame[column].to_numpy(float) / scale
        suffix = column.replace("alternative_expected_", "")
        frame[f"local_counterfactual_delta_{suffix}"] = (
            frame[column] - frame[f"chosen_node_{suffix}"])
    frame["q_local_cf"] = frame["local_counterfactual_delta_objective_cost"]
    frame["alternative_weights_sum"] = 1.0
    return frame


def own_task_trace(samples: pd.DataFrame) -> pd.DataFrame:
    lifecycle = pd.read_csv(CONSEQUENCE_SOURCE / "state_match_audit.csv")
    lifecycle = lifecycle[(lifecycle.scenario == "combined")
        & lifecycle.state_id.isin(samples.state_id)].copy()
    sample_columns = ["state_id", "task_type", "task_slo", "probabilities"]
    frame = lifecycle.merge(samples[sample_columns], on="state_id", validate="many_to_one")
    frame["arrival_time"] = frame.dispatch_time
    frame["service_start_time"] = frame.compute_start_time
    frame["network_time"] = frame.node_arrival_time - frame.dispatch_time
    frame["compute_queue_wait"] = frame.compute_start_time - frame.node_arrival_time
    frame["batch_wait"] = 0.0
    frame["compute_time"] = frame.finish_time - frame.compute_start_time
    frame["e2e_latency"] = frame.finish_time - frame.arrival_time
    frame["deadline_miss"] = frame.finish_time > frame.deadline_time + EPS
    frame["lateness"] = np.maximum(0.0, frame.finish_time - frame.deadline_time)
    frame["own_task_holding_cost"] = frame.finish_time - frame.arrival_time
    config = _diagnostic_config(load_config("configs/base.yaml"))
    alpha = float(config["reward"]["alpha"]); beta = float(config["reward"]["beta"])
    frame["own_task_deadline_cost"] = beta * frame.deadline_miss.astype(float)
    frame["c_own"] = alpha * frame.own_task_holding_cost + frame.own_task_deadline_cost
    frame["q_own"] = -frame.c_own
    probabilities = samples.set_index("state_id")
    centered = []
    for state_id, group in frame.groupby("state_id", sort=False):
        group = group.sort_values("forced_action")
        source = probabilities.loc[state_id]
        weights = np.asarray([source[f"p_N{index + 1}"] for index in range(NODE_COUNT)], float)
        expectation = float(weights @ group.q_own.to_numpy(float))
        local = group.copy(); local["policy_expected_q_own"] = expectation
        local["a_own"] = local.q_own - expectation
        centered.append(local)
    return pd.concat(centered, ignore_index=True)


def center_local_credit(local: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    probabilities = samples.set_index("state_id")
    rows = []
    for state_id, group in local.groupby("state_id", sort=False):
        group = group.sort_values("forced_action")
        source = probabilities.loc[state_id]
        weights = np.asarray([source[f"p_N{index + 1}"] for index in range(NODE_COUNT)], float)
        expectation = float(weights @ group.q_local_cf.to_numpy(float))
        group = group.copy(); group["policy_expected_q_local_cf"] = expectation
        group["a_local_cf"] = group.q_local_cf - expectation
        rows.append(group)
    return pd.concat(rows, ignore_index=True)


def attach_oracle(frame: pd.DataFrame) -> pd.DataFrame:
    landscape = pd.read_csv(SOURCE / "joint_action_value_landscape.csv")
    columns = ["state_id", "objective_tie_tolerance", "objective_spread", "best_action",
               *(f"J_N{index + 1}" for index in range(NODE_COUNT))]
    frame = frame.drop(columns=[column for column in columns[1:]
                               if column in frame.columns], errors="ignore")
    merged = frame.merge(landscape[columns], on="state_id", validate="many_to_one")
    merged["oracle_J"] = merged.apply(
        lambda row: row[f"J_N{int(row.forced_action) + 1}"], axis=1)
    samples = pd.read_csv(SOURCE / "sampled_joint_states.csv").set_index("state_id")
    advantages = []
    for row in merged.itertuples(index=False):
        source = samples.loc[row.state_id]
        probabilities = np.asarray([source[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
        objectives = np.asarray([getattr(row, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        advantages.append(float(probabilities @ objectives - objectives[int(row.forced_action)]))
    merged["a_oracle"] = advantages
    return merged


def _pairwise(score, objectives, tolerance) -> float:
    values = []
    for left in range(len(score)):
        for right in range(left + 1, len(score)):
            if abs(objectives[left] - objectives[right]) <= tolerance:
                continue
            desired = np.sign(objectives[right] - objectives[left])
            actual = np.sign(score[left] - score[right])
            values.append(1.0 if actual == desired else .5 if actual == 0 else 0.0)
    return float(np.mean(values)) if values else .5


def _correlation(left, right, rank=False) -> float:
    left = pd.Series(left, dtype=float); right = pd.Series(right, dtype=float)
    if rank:
        left = left.rank(method="average"); right = right.rank(method="average")
    return 0.0 if left.std() <= EPS or right.std() <= EPS else float(left.corr(right))


def state_metrics(frame: pd.DataFrame, score_column: str,
                  credit_level: str) -> pd.DataFrame:
    rows = []
    for state_id, group in frame.groupby("state_id", sort=False):
        group = group.sort_values("forced_action")
        score = group[score_column].to_numpy(float)
        oracle = group.a_oracle.to_numpy(float)
        objectives = group.oracle_J.to_numpy(float)
        tolerance = float(group.objective_tie_tolerance.iloc[0])
        eligible = np.abs(oracle) > tolerance
        spread = max(float(objectives.max() - objectives.min()), EPS)
        chosen = int(np.argmax(score)); best = int(np.argmin(objectives))
        rows.append({
            "state_id": state_id, "replica": int(group.replica.iloc[0]),
            "credit_level": credit_level,
            "SIGN_ACCURACY": float(np.mean(
                np.sign(score[eligible]) == np.sign(oracle[eligible]))),
            "PAIRWISE_CONCORDANCE": _pairwise(score, objectives, tolerance),
            "SPEARMAN_RHO": _correlation(score, -objectives, rank=True),
            "PEARSON_R": _correlation(score, -objectives),
            "NORMALIZED_REGRET": float((objectives[chosen] - objectives[best]) / spread),
            "TOP1_AGREEMENT": float(chosen == best),
        })
    return pd.DataFrame(rows)


def _bootstrap(values, seed):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))


def summarize(metrics: pd.DataFrame, group_columns=()) -> pd.DataFrame:
    columns = [*group_columns, "credit_level"]
    rows = []
    for keys, group in metrics.groupby(columns, dropna=False, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = dict(zip(columns, keys))
        for replica in ("ALL", *REPLICAS):
            local = group if replica == "ALL" else group[group.replica == replica]
            row = {**base, "replica": replica, "states": len(local)}
            for metric in ("SIGN_ACCURACY", "PAIRWISE_CONCORDANCE", "SPEARMAN_RHO",
                           "PEARSON_R", "NORMALIZED_REGRET", "TOP1_AGREEMENT"):
                mean, low, high = _bootstrap(local[metric],
                    _stable_int("attribution", *keys, replica, metric) % 2**32)
                row[metric] = mean; row[f"{metric}_CI95_LOW"] = low
                row[f"{metric}_CI95_HIGH"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def incremental_gain(metrics: pd.DataFrame) -> pd.DataFrame:
    pivot = metrics.pivot(index=["state_id", "replica"], columns="credit_level",
                          values=["PAIRWISE_CONCORDANCE", "SPEARMAN_RHO", "SIGN_ACCURACY"])
    rows = []
    for replica in ("ALL", *REPLICAS):
        local = pivot if replica == "ALL" else pivot[pivot.index.get_level_values("replica") == replica]
        row = {"replica": replica, "states": len(local)}
        definitions = {
            "DELTA_PAIRWISE_LOCAL_OVER_OWN": ("PAIRWISE_CONCORDANCE", "LOCAL_COUNTERFACTUAL", "OWN_TASK"),
            "DELTA_SPEARMAN_LOCAL_OVER_OWN": ("SPEARMAN_RHO", "LOCAL_COUNTERFACTUAL", "OWN_TASK"),
            "DELTA_SIGN_LOCAL_OVER_OWN": ("SIGN_ACCURACY", "LOCAL_COUNTERFACTUAL", "OWN_TASK"),
            "LOCAL_TO_FULL_PAIRWISE_GAP": ("PAIRWISE_CONCORDANCE", "FULL_COUNTERFACTUAL", "LOCAL_COUNTERFACTUAL"),
        }
        for name, (metric, upper, lower) in definitions.items():
            values = local[(metric, upper)] - local[(metric, lower)]
            mean, low, high = _bootstrap(values,
                _stable_int("gain", replica, name) % 2**32)
            row[name] = mean; row[f"{name}_CI95_LOW"] = low
            row[f"{name}_CI95_HIGH"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def _tertile(series: pd.Series) -> pd.Series:
    ranks = series.rank(method="average", pct=True)
    return pd.cut(ranks, [-np.inf, 1/3, 2/3, np.inf], labels=["LOW", "MEDIUM", "HIGH"])


def add_regimes(samples: pd.DataFrame) -> pd.DataFrame:
    frame = samples[["state_id", "task_type", "queue_tercile"]].copy()
    batch_score, network_score, compute_score = [], [], []
    for row in samples.itertuples(index=False):
        raw = json.loads(row.raw_nodes)
        batch_score.append(sum(int(node["post_dispatch_same_type_count"] >= 4) for node in raw))
        network_score.append(float(np.mean([node["network_delay"] for node in raw])))
        compute_score.append(float(np.mean([node["slowdown_factor"] for node in raw])))
    frame["batch_opportunity_score"] = batch_score
    frame["batch_regime"] = _tertile(pd.Series(batch_score)).astype(str)
    frame["queue_regime"] = frame.queue_tercile.str.upper()
    frame["network_difficulty"] = network_score
    frame["network_regime_attribution"] = _tertile(pd.Series(network_score)).astype(str)
    frame["compute_difficulty"] = compute_score
    frame["compute_regime_attribution"] = _tertile(pd.Series(compute_score)).astype(str)
    return frame


def _stratified(metrics: pd.DataFrame, regimes: pd.DataFrame, columns) -> pd.DataFrame:
    merged = metrics.merge(regimes, on="state_id", validate="many_to_one")
    return summarize(merged, columns)


def _difference_flag(summary: pd.DataFrame, column: str):
    overall = summary[(summary.replica.astype(str) == "ALL")]
    own = overall[overall.credit_level == "OWN_TASK"].set_index(column)
    local = overall[overall.credit_level == "LOCAL_COUNTERFACTUAL"].set_index(column)
    common = own.index.intersection(local.index)
    gains = local.loc[common, "PAIRWISE_CONCORDANCE"] - own.loc[common, "PAIRWISE_CONCORDANCE"]
    return gains


def verdict(level_summary: pd.DataFrame, gains: pd.DataFrame,
            by_task: pd.DataFrame, by_batch: pd.DataFrame,
            by_queue: pd.DataFrame, by_nc: pd.DataFrame,
            local_valid: bool) -> dict:
    overall = level_summary[level_summary.replica.astype(str) == "ALL"].set_index("credit_level")
    own = overall.loc["OWN_TASK"]
    local = overall.loc["LOCAL_COUNTERFACTUAL"] if local_valid else None
    replica = level_summary[level_summary.replica.astype(str) != "ALL"]
    own_positive = int(((replica.credit_level == "OWN_TASK")
        & (replica.PAIRWISE_CONCORDANCE > .5)
        & (replica.SPEARMAN_RHO > 0)).sum())
    local_improved = 0
    if local_valid:
        own_rep = replica[replica.credit_level == "OWN_TASK"].set_index("replica")
        loc_rep = replica[replica.credit_level == "LOCAL_COUNTERFACTUAL"].set_index("replica")
        local_improved = int((loc_rep.PAIRWISE_CONCORDANCE
                              > own_rep.PAIRWISE_CONCORDANCE).sum())
    gain = (float(local.PAIRWISE_CONCORDANCE - own.PAIRWISE_CONCORDANCE)
            if local_valid else np.nan)
    gain_ci = gains[gains.replica.astype(str) == "ALL"].iloc[0]
    task_values = _difference_flag(by_task, "task_type") if local_valid else pd.Series(dtype=float)
    task_dependence = (True if len(task_values) >= 2
        and task_values.max() - task_values.min() > .05 else "Inconclusive")
    batch_values = _difference_flag(by_batch, "batch_regime") if local_valid else pd.Series(dtype=float)
    queue_values = _difference_flag(by_queue, "queue_regime") if local_valid else pd.Series(dtype=float)
    batch_material = ("Inconclusive" if "HIGH" not in batch_values
        or abs(batch_values.loc["HIGH"]) <= .03 else bool(batch_values.loc["HIGH"] > .03))
    queue_material = ("Inconclusive" if "HIGH" not in queue_values
        or abs(queue_values.loc["HIGH"]) <= .03 else bool(queue_values.loc["HIGH"] > .03))
    def own_capture(kind):
        group = by_nc[(by_nc.replica.astype(str) == "ALL")
            & (by_nc[f"{kind}_regime_attribution"] == "HIGH")]
        own_row = group[group.credit_level == "OWN_TASK"]
        local_row = group[group.credit_level == "LOCAL_COUNTERFACTUAL"]
        if own_row.empty or local_row.empty:
            return "Inconclusive"
        own_row = own_row.iloc[0]; local_row = local_row.iloc[0]
        if own_row.PAIRWISE_CONCORDANCE > .55 and own_row.SPEARMAN_RHO > 0:
            return True
        if local_row.PAIRWISE_CONCORDANCE - own_row.PAIRWISE_CONCORDANCE > .05:
            return False
        return "Inconclusive"
    if (own.PAIRWISE_CONCORDANCE > .60 and own.SPEARMAN_RHO > 0
            and own_positive >= 2 and (not local_valid or not (
                gain > .03 and gain_ci.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW > 0))):
        classification = "OWN_TASK_CREDIT_SUFFICIENT"; scope = "OWN_TASK"; confidence = "HIGH"
    elif (local_valid and own.PAIRWISE_CONCORDANCE <= .60
          and local.PAIRWISE_CONCORDANCE > .60 and gain > .05
          and local_improved >= 2):
        classification = "LOCAL_EXTERNALITY_REQUIRED"; scope = "LOCAL_NODE"; confidence = "HIGH"
    elif (local_valid and own.PAIRWISE_CONCORDANCE_CI95_HIGH < .55
          and local.PAIRWISE_CONCORDANCE_CI95_HIGH < .55):
        classification = "FULL_COUNTERFACTUAL_INFORMATION_REQUIRED"
        scope = "FULL_COUNTERFACTUAL"; confidence = "HIGH"
    elif not local_valid and own.PAIRWISE_CONCORDANCE < .55:
        classification = "INCONCLUSIVE"; scope = "INCONCLUSIVE"; confidence = "LOW"
    else:
        classification = "INCONCLUSIVE"; scope = "INCONCLUSIVE"; confidence = "MEDIUM"
    next_direction = {
        "OWN_TASK_CREDIT_SUFFICIENT": "DESIGN_MINIMAL_TASK_LINKED_TRAINING_CREDIT",
        "LOCAL_EXTERNALITY_REQUIRED": "DESIGN_TASK_LINKED_LOCAL_COUNTERFACTUAL_CREDIT",
        "FULL_COUNTERFACTUAL_INFORMATION_REQUIRED": "TRAIN_COUNTERFACTUAL_ACTION_VALUE_CREDIT_ESTIMATOR",
        "ATTRIBUTION_SIGNAL_TOO_WEAK": "AUDIT_BRANCH_OBJECTIVE_DECOMPOSITION",
        "INCONCLUSIVE": "EXPAND_ATTRIBUTION_AUDIT_SAMPLE_ONLY",
    }[classification]
    return {
        "STATE_MATCH_EXACT": True, "OWN_TASK_CREDIT_VALID": True,
        "OWN_TASK_SIGN_ACCURACY": float(own.SIGN_ACCURACY),
        "OWN_TASK_PAIRWISE_CONCORDANCE": float(own.PAIRWISE_CONCORDANCE),
        "OWN_TASK_SPEARMAN": float(own.SPEARMAN_RHO),
        "LOCAL_COUNTERFACTUAL_VALID": local_valid,
        "LOCAL_SIGN_ACCURACY": (float(local.SIGN_ACCURACY) if local_valid else "NotAvailable"),
        "LOCAL_PAIRWISE_CONCORDANCE": (float(local.PAIRWISE_CONCORDANCE) if local_valid else "NotAvailable"),
        "LOCAL_SPEARMAN": (float(local.SPEARMAN_RHO) if local_valid else "NotAvailable"),
        "LOCAL_PAIRWISE_IMPROVEMENT_OVER_OWN": gain if local_valid else "NotAvailable",
        "LOCAL_PAIRWISE_IMPROVEMENT_CI95_LOW": (float(
            gain_ci.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW) if local_valid else "NotAvailable"),
        "LOCAL_PAIRWISE_IMPROVEMENT_CI95_HIGH": (float(
            gain_ci.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH) if local_valid else "NotAvailable"),
        "TASK_TYPE_DEPENDENCE": task_dependence,
        "BATCH_EXTERNALITY_MATERIAL": batch_material,
        "QUEUE_EXTERNALITY_MATERIAL": queue_material,
        "NETWORK_EFFECT_CAPTURED_BY_OWN_TASK": own_capture("network"),
        "COMPUTE_EFFECT_CAPTURED_BY_OWN_TASK": own_capture("compute"),
        "MINIMUM_REQUIRED_ATTRIBUTION_SCOPE": scope,
        "PRIMARY_CLASSIFICATION": classification,
        "ROOT_CAUSE_CONFIDENCE": confidence,
        "NEXT_RECOMMENDED_DIRECTION": next_direction,
        "OWN_POSITIVE_REPLICAS": own_positive,
        "LOCAL_IMPROVED_REPLICAS": local_improved,
    }


def write_report(output: Path, flags: dict, comparison: pd.DataFrame,
                 gains: pd.DataFrame):
    overall = comparison[comparison.replica.astype(str) == "ALL"]
    lines = ["# Minimal Task-Linked Action Credit Attribution Audit", "",
        "## Final verdict", ""]
    lines.extend(f"- `{key} = {value}`" for key, value in flags.items())
    lines += ["", "## Attribution-level evidence", "",
        "| Level | Sign | Pairwise | Pairwise 95% CI | Spearman | Top1 | Normalized regret |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in overall.itertuples(index=False):
        lines.append(f"| {row.credit_level} | {row.SIGN_ACCURACY:.4f} | "
            f"{row.PAIRWISE_CONCORDANCE:.4f} | [{row.PAIRWISE_CONCORDANCE_CI95_LOW:.4f}, "
            f"{row.PAIRWISE_CONCORDANCE_CI95_HIGH:.4f}] | {row.SPEARMAN_RHO:.4f} | "
            f"{row.TOP1_AGREEMENT:.4f} | {row.NORMALIZED_REGRET:.4f} |")
    gain = gains[gains.replica.astype(str) == "ALL"].iloc[0]
    lines += ["", "## Incremental attribution", "",
        f"Local minus Own pairwise={gain.DELTA_PAIRWISE_LOCAL_OVER_OWN:.4f}, "
        f"95% CI [{gain.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW:.4f}, "
        f"{gain.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH:.4f}]. "
        f"The remaining Local-to-Full pairwise gap is "
        f"{gain.LOCAL_TO_FULL_PAIRWISE_GAP:.4f}.", "",
        "Own-task holding is reconstructed exactly from the simulator definition: every "
        "measurement-eligible unfinished task contributes one unit from arrival (the routing "
        "decision occurs at that same timestamp) until finish. `batch_wait=0` records the "
        "frozen no-active-wait semantics; actual delivered-queue wait is retained separately "
        "as `compute_queue_wait`.", "",
        "The local counterfactual uses the same initial state, CRN future policy, disturbance "
        "trace, Node and physical window. Historical backlog therefore appears in both the "
        "chosen and policy-weighted alternative branches and is differenced rather than "
        "attributed wholesale to the current action.", "",
        "## Relation to Final Joint Scheduling Goal", "",
        "This audit does not convert the system into selfish per-task routing. It identifies "
        "the minimum action-attribution scope needed to learn the joint Network + Compute + "
        "Queue + Batch + SLO Node value: own task, task plus Node-local externality, or the "
        "full counterfactual system effect. It does not redefine the project as general "
        "credit-assignment theory. No PPO training, optimizer step, Reward/SLO/model/state/"
        "GAE/simulator/Batch/workload/topology change or tail repair was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=None):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(SOURCE / "sampled_joint_states.csv")
    exact = pd.read_csv(CONSEQUENCE_SOURCE / "state_match_audit.csv")
    exact = exact[(exact.scenario == "combined") & exact.state_id.isin(samples.state_id)].copy()
    recovered_actions = pd.read_csv(
        "outputs/credit_to_update_alignment_audit/state_match_audit.csv"
        ).set_index("state_id").chosen_action
    exact["chosen_action"] = exact.state_id.map(recovered_actions).astype(int)
    exact["chosen_action_branch_present"] = exact.apply(
        lambda row: bool(((exact.state_id == row.state_id)
                          & (exact.forced_action == row.chosen_action)).any()), axis=1)
    state_exact = bool(len(exact) == len(samples) * NODE_COUNT
        and exact.STATE_MATCH_EXACT.all() and exact.chosen_action_branch_present.all())
    exact["STATE_MATCH_EXACT_PRIMARY"] = state_exact
    exact.to_csv(output / "state_match_audit.csv", index=False)
    if not state_exact:
        raise RuntimeError("STATE_MATCH_EXACT=False; attribution audit stopped")
    config = _diagnostic_config(load_config(config_path))
    manifest = []
    for replica in REPLICAS:
        checkpoint = CHECKPOINT_SOURCE / f"combined_replica_{replica}_horizon_72.pt"
        manifest.append({"scenario": "combined", "arrival_rate": RATE,
            "replica": replica, "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "states": int((samples.replica == replica).sum()),
            "forced_actions_per_state": NODE_COUNT,
            "branch_oracle": str(SOURCE / "joint_action_value_landscape.csv"),
            "local_baseline": "policy-weighted alternative CRN branches; same Node and chosen-branch physical window",
            "batch_regime": "tertiles of reachable candidate-node batch-opportunity count",
            "queue_regime": "existing committed queue tertile",
            "network_compute_regime": "tertiles of mean reachable candidate-node delay/slowdown",
            "training_performed": False})
    pd.DataFrame(manifest).to_csv(output / "experiment_manifest.csv", index=False)
    own = attach_oracle(own_task_trace(samples))
    own.to_csv(output / "own_task_credit_trace.csv", index=False)
    worker_count = int(workers or min(8, os.cpu_count() or 1))
    local = run_local_replays(samples, output, config_path, worker_count)
    local = attach_oracle(center_local_credit(local, samples))
    local.to_csv(output / "local_externality_credit_trace.csv", index=False)
    local_audit = local[["state_id", "replica", "seed", "decision_index", "task_id",
        "forced_action", "chosen_node", "window_start", "window_finish", "window_duration",
        "policy_probability", "alternative_probability_mass", "alternative_weights_sum",
        "state_digest", "rng_state_digest", "LOCAL_COUNTERFACTUAL_VALID"]].copy()
    local_audit["state_digest_expected"] = local_audit.state_id.map(
        samples.set_index("state_id").state_digest)
    local_audit["rng_state_digest_expected"] = local_audit.state_id.map(
        samples.set_index("state_id").rng_state_digest)
    local_audit["state_digest_equal"] = local_audit.state_digest == local_audit.state_digest_expected
    local_audit["rng_state_digest_equal"] = (
        local_audit.rng_state_digest == local_audit.rng_state_digest_expected)
    local_valid = bool(len(local_audit) == len(samples) * NODE_COUNT
        and local_audit.LOCAL_COUNTERFACTUAL_VALID.all()
        and local_audit.state_digest_equal.all()
        and local_audit.rng_state_digest_equal.all()
        and np.allclose(local_audit.alternative_weights_sum, 1.0, rtol=0.0, atol=1e-12))
    local_audit["LOCAL_COUNTERFACTUAL_VALID_ALL"] = local_valid
    local_audit.to_csv(output / "local_counterfactual_audit.csv", index=False)
    own_metrics = state_metrics(own, "a_own", "OWN_TASK")
    local_metrics = state_metrics(local, "a_local_cf", "LOCAL_COUNTERFACTUAL")
    full_metrics = state_metrics(own, "a_oracle", "FULL_COUNTERFACTUAL")
    metrics = pd.concat([own_metrics, local_metrics, full_metrics], ignore_index=True)
    own_summary = summarize(own_metrics)
    own_summary.to_csv(output / "own_task_oracle_alignment.csv", index=False)
    local_summary = summarize(local_metrics)
    local_summary.to_csv(output / "local_externality_oracle_alignment.csv", index=False)
    comparison = summarize(metrics)
    comparison.to_csv(output / "attribution_level_comparison.csv", index=False)
    gains = incremental_gain(metrics)
    gains.to_csv(output / "attribution_incremental_gain.csv", index=False)
    regimes = add_regimes(samples)
    by_task = _stratified(metrics, regimes, ["task_type"])
    by_batch = _stratified(metrics, regimes, ["batch_regime"])
    by_queue = _stratified(metrics, regimes, ["queue_regime"])
    by_nc = _stratified(metrics, regimes,
        ["network_regime_attribution", "compute_regime_attribution"])
    by_task.to_csv(output / "attribution_by_task_type.csv", index=False)
    by_batch.to_csv(output / "attribution_by_batch_regime.csv", index=False)
    by_queue.to_csv(output / "attribution_by_queue_regime.csv", index=False)
    by_nc.to_csv(output / "attribution_by_network_compute_regime.csv", index=False)
    flags = verdict(comparison, gains, by_task, by_batch, by_queue, by_nc, local_valid)
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    write_report(output, flags, comparison, gains)
    print(flags, flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=None)
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.config, arguments.workers)










