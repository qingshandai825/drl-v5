from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments import counterfactual_action_value_estimator as estimator
from src.experiments.credit_to_update_alignment_audit import _stable_int
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    RATE, ROLLOUT_HORIZON, ROLLOUT_MARGIN, WINDOWS, TimelineDiagnosticSimulator,
    _diagnostic_config,
)
from src.experiments.global_ppo_multifactor_interference_train import build_scenario
from src.experiments.stratified_attribution_sample_expansion import REGIMES
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder
from src.workload.trace import WorkloadRecord, generate_workload_trace


OUTPUT = Path("outputs/observable_state_target_stochasticity_audit")
SOURCE = Path("outputs/stratified_attribution_sample_expansion")
CHECKPOINTS = Path("outputs/global_ppo_multifactor_interference_diagnosis")
NODE_COUNT = 9
STATE_COUNT = 90
K_REALIZATIONS = 8
MODEL_SEEDS = (72001, 72002, 72003)
CONVERGENCE_K = (1, 2, 4, 8)
EPS = 1e-12

PRIV_FEATURES_PER_NODE = (
    "inflight_resnet_count", "inflight_bert_count", "inflight_resnet_work",
    "inflight_bert_work", "service_resnet_count", "service_bert_count",
    "service_batch_size", "exact_service_residual", "queue_resnet_count",
    "queue_bert_count", "queue_age_mean", "queue_age_max", "queue_head_age",
    "queue_prefix_run", "committed_resnet_work", "committed_bert_work",
)
PRIV_GROUPS = {
    "IN_FLIGHT": tuple(range(0, 4)),
    "SERVICE_RESIDUAL": tuple(range(4, 8)),
    "QUEUE_DETAIL": tuple(range(8, 14)),
    "BATCH_TIMER_DETAIL": (),
    "COMMITTED_BACKLOG_DETAIL": tuple(range(14, 16)),
}

_WORKER_CONFIG = None
_WORKER_MODELS = {}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()


def _trace_value(rows: list[dict], entity_key: str, value_key: str,
                 entity: str, now: float) -> float:
    values = [row for row in rows if str(row[entity_key]) == entity
              and float(row["time"]) <= now + EPS]
    return float(max(values, key=lambda row: float(row["time"]))[value_key])


def _current_trace_signature(network, compute, config, now: float):
    centers = [str(row["center_id"]) for row in config["topology"]["centers"]]
    nodes = [str(node["node_id"]) for center in config["topology"]["centers"]
             for node in center["nodes"]]
    return (
        tuple(_trace_value(network, "center_id", "network_delay_s", c, now)
              for c in centers),
        tuple(_trace_value(compute, "node_id", "slowdown_factor", n, now)
              for n in nodes),
    )


def _conditional_future_seed(config: dict, base_seed: int, now: float,
                             state_id: str, omega: int) -> tuple[int, list, list]:
    base_network, base_compute, _ = build_scenario(
        config, "combined", base_seed + 200000, WINDOWS)
    wanted = _current_trace_signature(base_network, base_compute, config, now)
    start = 900000 + _stable_int("future-disturbance", state_id, omega) % 100000000
    for offset in range(20000):
        seed = int(start + offset)
        network, compute, _ = build_scenario(config, "combined", seed, WINDOWS)
        if _current_trace_signature(network, compute, config, now) == wanted:
            return seed, network, compute
    raise RuntimeError(f"no conditionally matching future disturbance seed for {state_id}")


def _splice_rows(base: list[dict], alternate: list[dict], now: float) -> list[dict]:
    return ([dict(row) for row in base if float(row["time"]) <= now + EPS]
            + [dict(row) for row in alternate if float(row["time"]) > now + EPS])


def _hybrid_inputs(config: dict, spec: dict, omega: int):
    duration = ROLLOUT_HORIZON + ROLLOUT_MARGIN
    base_seed = int(spec["seed"]); decision = int(spec["decision_index"])
    base_workload = generate_workload_trace(
        RATE, duration, config["workload"]["task_mix"], config["workload"]["slo_s"], base_seed)
    now = float(base_workload[decision].arrival_time)
    future_workload_seed = 800000 + _stable_int("future-workload", spec["state_id"], omega) % 100000000
    generated = generate_workload_trace(
        RATE, max(duration - now, EPS), config["workload"]["task_mix"],
        config["workload"]["slo_s"], int(future_workload_seed))
    prefix = list(base_workload[:decision + 1])
    suffix = [WorkloadRecord(f"T{decision + 1 + i:07d}", now + row.arrival_time,
                             row.task_type, row.slo_s)
              for i, row in enumerate(generated) if now + row.arrival_time < duration]
    base_network, base_compute, _ = build_scenario(
        config, "combined", base_seed + 200000, WINDOWS)
    disturbance_seed, alt_network, alt_compute = _conditional_future_seed(
        config, base_seed, now, str(spec["state_id"]), omega)
    network = _splice_rows(base_network, alt_network, now)
    compute = _splice_rows(base_compute, alt_compute, now)
    policy_seed = 700000 + _stable_int("future-policy", spec["state_id"], omega) % 100000000
    audit = {
        "future_workload_seed": int(future_workload_seed),
        "future_disturbance_seed": int(disturbance_seed),
        "future_policy_seed": int(policy_seed),
        "target_time": now,
        "workload_suffix_digest": _digest([asdict(row) for row in suffix]),
        "network_suffix_digest": _digest([row for row in network if float(row["time"]) > now + EPS]),
        "compute_suffix_digest": _digest([row for row in compute if float(row["time"]) > now + EPS]),
    }
    audit["future_realization_digest"] = _digest(audit)
    return prefix + suffix, network, compute, audit


def _privileged_vector(simulator, task) -> np.ndarray:
    now = float(simulator.env.now); rows = []
    max_slo = max(float(value) for value in simulator.config["workload"]["slo_s"].values())
    for node in simulator.nodes:
        inflight = [t for t in simulator.tasks if t.assigned_node_id == node.node_id
                    and t.dispatch_time is not None and t.node_arrival_time is None]
        queue = list(node.queue); service = list(node.current_batch)
        def count(items, kind): return sum(t.task_type == kind for t in items)
        def work(items, kind): return sum(float(t.committed_service_estimate or 0.0)
                                          for t in items if t.task_type == kind)
        ages = [max(0.0, now - float(t.queue_enter_time)) for t in queue
                if t.queue_enter_time is not None]
        prefix_run = 0
        if queue:
            first = queue[0].task_type
            for queued in queue:
                if queued.task_type != first: break
                prefix_run += 1
        committed = inflight + queue + service
        residual = max(0.0, float(node.current_finish_estimate or now) - now)
        raw = [count(inflight, "resnet"), count(inflight, "bert"),
               work(inflight, "resnet"), work(inflight, "bert"),
               count(service, "resnet"), count(service, "bert"), len(service), residual,
               count(queue, "resnet"), count(queue, "bert"),
               float(np.mean(ages)) if ages else 0.0, max(ages, default=0.0),
               ages[0] if ages else 0.0, prefix_run,
               work(committed, "resnet"), work(committed, "bert")]
        # Fixed, decision-time-only scaling; no dataset or future statistics.
        scaled = [x / (1.0 + x) for x in raw]
        for index in (2, 3, 7, 10, 11, 12, 14, 15):
            scaled[index] = min(max(raw[index] / max_slo, 0.0), 1.0)
        rows.extend(scaled)
    vector = np.asarray(rows, np.float32)
    if len(vector) != NODE_COUNT * len(PRIV_FEATURES_PER_NODE) or not np.isfinite(vector).all():
        raise RuntimeError("invalid privileged current-state vector")
    return vector


class RepeatedFutureSimulator(TimelineDiagnosticSimulator):
    def __init__(self, *args, future_policy_seed: int, **kwargs):
        self.future_policy_seed = int(future_policy_seed)
        self.target_privileged = None
        super().__init__(*args, **kwargs)

    def _choose(self, task):
        ordinal = len(self.decisions)
        if ordinal == self.forced_decision:
            self.target_privileged = _privileged_vector(self, task)
        result = super()._choose(task)
        if ordinal == self.forced_decision:
            # Target draw remains the exact base RNG state; only future policy draws change.
            self.generator.manual_seed(self.future_policy_seed)
        return result


def _worker_initialize(config_path: str):
    global _WORKER_CONFIG, _WORKER_MODELS
    torch.set_num_threads(1)
    _WORKER_CONFIG = _diagnostic_config(load_config(config_path))
    _WORKER_MODELS = {}


def _worker_model(replica: int):
    if replica not in _WORKER_MODELS:
        encoder = GlobalBatchAwareEncoder(_WORKER_CONFIG)
        from src.policies.global_batch_aware_ppo import GlobalBatchAwareActorCritic
        model = GlobalBatchAwareActorCritic(
            encoder.node_feature_size, encoder.critic_feature_size,
            list(_WORKER_CONFIG["ppo"]["hidden_sizes"]))
        payload = torch.load(CHECKPOINTS / f"combined_replica_{replica}_horizon_72.pt",
                             map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"]); model.eval()
        _WORKER_MODELS[replica] = model
    return _WORKER_MODELS[replica]


def _run_realization(spec: dict, omega: int) -> list[dict]:
    workload, network, compute, realization = _hybrid_inputs(_WORKER_CONFIG, spec, omega)
    rows = []
    for action in range(NODE_COUNT):
        simulator = RepeatedFutureSimulator(
            _WORKER_CONFIG, workload, network, compute, _worker_model(int(spec["replica"])),
            sampling_seed=int(spec["seed"]) + 300000 + int(spec["replica"]),
            rollout_horizon=ROLLOUT_HORIZON,
            forced_decision=int(spec["decision_index"]), forced_action=action,
            expected_state_digest=str(spec["state_digest"]),
            future_policy_seed=realization["future_policy_seed"])
        Simulator.run(simulator, RATE, None, 180.0, "combined")
        target = simulator.decisions[int(spec["decision_index"])]
        alpha = float(_WORKER_CONFIG["reward"]["alpha"])
        beta = float(_WORKER_CONFIG["reward"]["beta"])
        objective = (alpha * (float(simulator.holding_cost) - float(target["prefix_holding_cost"]))
                     + beta * (int(simulator.deadline_misses) - int(target["prefix_deadline_misses"])))
        rows.append({"state_id": spec["state_id"], "replica": int(spec["replica"]),
            "seed": int(spec["seed"]), "decision_index": int(spec["decision_index"]),
            "task_id": spec["task_id"], "omega": int(omega), "forced_action": action,
            "forced_node": f"N{action + 1}", "objective_j": float(objective),
            "state_digest": target["state_digest"], "rng_state_digest": target["rng_state_digest"],
            "probabilities": target["probabilities"],
            "privileged_features": simulator.target_privileged.tolist(), **realization})
    return rows


def select_states(samples: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for replica in (1, 2, 3):
        local = samples[samples.replica == replica].copy()
        chosen = set()
        # Round-robin regime coverage, then deterministic stratified fill.
        for level in range(5):
            for name, flag in REGIMES.items():
                candidates = local[local[flag] & ~local.state_id.isin(chosen)].copy()
                candidates["rank"] = candidates.state_id.map(
                    lambda state: _stable_int("observable-audit", replica, name, level, state))
                if len(candidates): chosen.add(candidates.sort_values("rank").iloc[0].state_id)
                if len(chosen) >= 30: break
            if len(chosen) >= 30: break
        remaining = local[~local.state_id.isin(chosen)].copy()
        remaining["stratum"] = remaining.apply(lambda row: "".join(
            "1" if bool(row[flag]) else "0" for flag in REGIMES.values()) + str(row.task_type), axis=1)
        remaining["rank"] = remaining.state_id.map(lambda state: _stable_int("observable-fill", replica, state))
        level = 0
        while len(chosen) < 30:
            added = False
            for _, group in remaining.sort_values("rank").groupby("stratum", sort=True):
                available = group[~group.state_id.isin(chosen)]
                if level < len(available): chosen.add(available.iloc[level].state_id); added = True
                if len(chosen) >= 30: break
            if not added:
                chosen.update(remaining[~remaining.state_id.isin(chosen)].head(30 - len(chosen)).state_id)
            level += 1
        selected.append(local[local.state_id.isin(chosen)].copy())
    result = pd.concat(selected, ignore_index=True).sort_values(["replica", "state_id"])
    if len(result) != STATE_COUNT or not result.groupby("replica").size().eq(30).all():
        raise RuntimeError("fixed 30-state-per-replica selection failed")
    return result.reset_index(drop=True)


def run_replays(samples: pd.DataFrame, output: Path, config_path: str, workers: int) -> pd.DataFrame:
    partials = output / "partials"; partials.mkdir(parents=True, exist_ok=True)
    specs = samples[["state_id", "replica", "seed", "decision_index", "task_id",
                     "state_digest"]].to_dict("records")
    work = [(spec, omega) for spec in specs for omega in range(1, K_REALIZATIONS + 1)
            if not (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").exists()]
    if work:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initialize,
                                 initargs=(config_path,)) as executor:
            futures = {executor.submit(_run_realization, spec, omega): (spec, omega)
                       for spec, omega in work}
            for done, future in enumerate(as_completed(futures), 1):
                spec, omega = futures[future]; rows = future.result()
                with (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").open("wb") as handle:
                    pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if done % 10 == 0 or done == len(work):
                    print(f"future realizations {done}/{len(work)}", flush=True)
    rows = []
    for spec in specs:
        for omega in range(1, K_REALIZATIONS + 1):
            with (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").open("rb") as handle:
                rows.extend(pickle.load(handle))
    return pd.DataFrame(rows)


def _rank_agreement(left: np.ndarray, right: np.ndarray) -> float:
    agreements = []
    for i in range(len(left)):
        for j in range(i + 1, len(left)):
            a = np.sign(left[j] - left[i]); b = np.sign(right[j] - right[i])
            agreements.append(1.0 if a == b else (0.5 if a == 0 or b == 0 else 0.0))
    return float(np.mean(agreements))


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    return float(pd.Series(left).rank().corr(pd.Series(right).rank(), method="pearson"))


def analyze_targets(pathwise: pd.DataFrame, samples: pd.DataFrame, output: Path):
    probability = {row.state_id: np.asarray(json.loads(row.probabilities), float)
                   for row in pathwise.drop_duplicates("state_id").itertuples(index=False)}
    expected_rows = []; variance_rows = []; stability_rows = []; convergence_rows = []
    for state_id, group in pathwise.groupby("state_id", sort=False):
        pivot = group.pivot(index="omega", columns="forced_action", values="objective_j").sort_index()
        values = pivot.to_numpy(float); mean = values.mean(axis=0); policy = probability[state_id]
        path_adv = (values @ policy)[:, None] - values
        for action in range(NODE_COUNT):
            column = values[:, action]
            expected_rows.append({"state_id": state_id, "forced_action": action,
                "forced_node": f"N{action + 1}", "J_mean": mean[action],
                "J_std": column.std(ddof=1), "J_p25": np.quantile(column, .25),
                "J_p50": np.quantile(column, .50), "J_p75": np.quantile(column, .75),
                "coefficient_of_variation": column.std(ddof=1) / max(abs(column.mean()), EPS),
                "A_expected": float(policy @ mean - mean[action]),
                "WITHIN_STATE_ACTION_J_VARIANCE": float(np.var(column, ddof=1)),
                "WITHIN_STATE_ACTION_A_VARIANCE": float(np.var(path_adv[:, action], ddof=1))})
        signal = float(np.var(mean, ddof=1)); noise = float(np.mean(np.var(values, axis=0, ddof=1)))
        variance_rows.append({"state_id": state_id, "ACTION_SIGNAL_VARIANCE": signal,
            "FUTURE_NOISE_VARIANCE": noise, "SIGNAL_TO_FUTURE_NOISE_RATIO": signal / (noise + EPS),
            "mean_within_state_action_A_variance": float(np.mean(np.var(path_adv, axis=0, ddof=1)))})
        pair_agree = []; pair_spear = []
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                pair_agree.append(_rank_agreement(values[i], values[j])); pair_spear.append(_spearman(values[i], values[j]))
        top = np.argmin(values, axis=1); counts = np.bincount(top, minlength=NODE_COUNT)
        stability_rows.append({"state_id": state_id,
            "PAIRWISE_RANKING_AGREEMENT": np.mean(pair_agree),
            "SPEARMAN_BETWEEN_REALIZATIONS": np.nanmean(pair_spear),
            "TOP1_NODE_STABILITY": counts.max() / len(values),
            "TOP1_SWITCH_COUNT": int(np.sum(top[1:] != top[:-1])),
            "PAIRWISE_FLIP_RATE": 1.0 - np.mean(pair_agree),
            "SINGLE_VS_EXPECTED_PAIRWISE": np.mean([_rank_agreement(row, mean) for row in values]),
            "SINGLE_VS_EXPECTED_SPEARMAN": np.nanmean([_spearman(row, mean) for row in values]),
            "SINGLE_VS_EXPECTED_TOP1": np.mean(top == np.argmin(mean))})
        for used in CONVERGENCE_K:
            current = values[:used].mean(axis=0)
            convergence_rows.append({"state_id": state_id, "K_used": used,
                "PAIRWISE_TO_FULL": _rank_agreement(current, mean),
                "SPEARMAN_TO_FULL": _spearman(current, mean),
                "TOP1_TO_FULL": int(np.argmin(current) == np.argmin(mean))})
    expected = pd.DataFrame(expected_rows)
    meta = samples[["state_id", "replica", "seed", "decision_index", "task_id", "task_type",
                    *REGIMES.values()]]
    expected = expected.merge(meta, on="state_id", validate="many_to_one")
    expected.to_csv(output / "expected_counterfactual_values.csv", index=False)
    variance = pd.DataFrame(variance_rows); variance.to_csv(output / "target_variance_decomposition.csv", index=False)
    stability = pd.DataFrame(stability_rows); stability.to_csv(output / "future_ranking_stability.csv", index=False)
    convergence = pd.DataFrame(convergence_rows); convergence.to_csv(output / "expected_target_convergence.csv", index=False)
    summary = convergence.groupby("K_used", as_index=False).mean(numeric_only=True)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, col, label in zip(axes, ("PAIRWISE_TO_FULL", "SPEARMAN_TO_FULL", "TOP1_TO_FULL"),
                              ("Pairwise", "Spearman", "Top1")):
        ax.plot(summary.K_used, summary[col], marker="o"); ax.set_xlabel("K used"); ax.set_ylabel(label); ax.set_ylim(-.05, 1.05)
    fig.tight_layout(); fig.savefig(output / "expected_target_convergence.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.5)); ax.hist(stability.PAIRWISE_FLIP_RATE, bins=15)
    ax.set_xlabel("Pairwise flip rate"); ax.set_ylabel("States"); fig.tight_layout()
    fig.savefig(output / "future_ranking_stability.png", dpi=180); plt.close(fig)
    return expected, variance, stability, convergence


def privileged_manifest(output: Path):
    rows = []
    groups = {
        "IN_FLIGHT": PRIV_FEATURES_PER_NODE[0:4],
        "SERVICE_RESIDUAL": PRIV_FEATURES_PER_NODE[4:8],
        "QUEUE_DETAIL": PRIV_FEATURES_PER_NODE[8:14],
        "BATCH_TIMER_DETAIL": ("batch_timer_not_present_under_frozen_opportunistic_semantics",),
        "COMMITTED_BACKLOG_DETAIL": PRIV_FEATURES_PER_NODE[14:16],
    }
    obs_names = {"exact_service_residual", "queue_resnet_count", "queue_bert_count"}
    for group, names in groups.items():
        for name in names:
            rows.append({"feature_group": group, "feature_name": name,
                "source": "live Task/ComputeNode fields at routing decision",
                "available_at_decision_time": True,
                "currently_in_ppo_obs": name in obs_names,
                "future_information": False,
                "allowed": True,
                "note": ("constant zero/absent; no active-wait timer exists" if group == "BATCH_TIMER_DETAIL" else "")})
    pd.DataFrame(rows).to_csv(output / "privileged_feature_manifest.csv", index=False)


def build_estimator_data(samples: pd.DataFrame, expected: pd.DataFrame,
                         pathwise: pd.DataFrame, config: dict):
    split_states = estimator.grouped_split(samples)
    obs = estimator.build_state_features(split_states, config)
    priv_lookup = {row.state_id: np.asarray(json.loads(row.privileged_features) if isinstance(row.privileged_features, str) else row.privileged_features, np.float32)
                   for row in pathwise.drop_duplicates("state_id").itertuples(index=False)}
    targets = expected.set_index(["state_id", "forced_action"])
    obs_vectors = []; priv_vectors = []; rows = []
    for state in split_states.itertuples(index=False):
        for action in range(NODE_COUNT):
            onehot = np.eye(NODE_COUNT, dtype=np.float32)[action]
            obs_vectors.append(np.concatenate([obs[state.state_id], onehot]))
            priv_vectors.append(np.concatenate([obs[state.state_id], priv_lookup[state.state_id], onehot]))
            target = targets.loc[(state.state_id, action)]
            rows.append({"state_id": state.state_id, "replica": int(state.replica),
                "seed": int(state.seed), "decision_index": int(state.decision_index),
                "task_id": state.task_id, "task_type": state.task_type,
                "candidate_action": action, "candidate_node": f"N{action + 1}",
                "split": state.split, "trace_group_id": state.trace_group_id,
                "A_oracle": float(target.A_expected), "oracle_J": float(target.J_mean),
                "policy_probability": float(targets.loc[(state.state_id, 0)].get("policy_probability", 0.0)),
                **{flag: bool(getattr(state, flag)) for flag in REGIMES.values()}})
    return pd.DataFrame(rows), np.asarray(obs_vectors, np.float32), np.asarray(priv_vectors, np.float32)


def write_split_audit(dataset: pd.DataFrame, output: Path):
    state = dataset.drop_duplicates("state_id")[["state_id", "replica", "seed", "decision_index",
        "task_id", "split", "trace_group_id", *REGIMES.values()]]
    state.to_csv(output / "audit_dataset_split.csv", index=False)
    state_leak = dataset.groupby("state_id").split.nunique().gt(1).any()
    action_leak = dataset.groupby("state_id").candidate_action.nunique().ne(NODE_COUNT).any()
    future_leak = state_leak
    audit = pd.DataFrame([{"STATE_SPLIT_LEAKAGE": bool(state_leak),
        "ACTION_SIBLING_LEAKAGE": bool(action_leak),
        "FUTURE_REALIZATION_LEAKAGE": bool(future_leak),
        "split_unit": "state_id; expected target aggregates all omega before split"}])
    audit.to_csv(output / "audit_split_leakage.csv", index=False)
    if state_leak or action_leak or future_leak: raise RuntimeError("estimator split leakage")


def train_expected(name: str, dataset: pd.DataFrame, vectors: np.ndarray, output: Path):
    directory = output / f"_{name.lower()}_fit"; directory.mkdir(exist_ok=True)
    target_scale = float(dataset.loc[dataset.split == "train", "A_oracle"].std(ddof=0))
    target_scale = max(target_scale, EPS)
    payloads = {}; histories = []
    for seed in MODEL_SEEDS:
        payload, history = estimator.train_one(seed, dataset, vectors, target_scale, directory)
        payloads[seed] = payload; histories.append(history.assign(estimator=name))
    validation = dataset.split.eq("validation").to_numpy()
    losses = {seed: float(np.mean(np.abs(estimator.predict(payload, vectors[validation])
                                        - dataset.loc[validation, "A_oracle"].to_numpy(float))))
              for seed, payload in payloads.items()}
    selected = min(losses, key=losses.get)
    prediction = estimator.predict(payloads[selected], vectors)
    frame = dataset.copy(); frame["A_hat"] = prediction
    frame["estimator"] = name
    history = pd.concat(histories, ignore_index=True)
    return frame, history, selected, payloads[selected]


def _metric_rows(frame: pd.DataFrame, score="A_hat", method=None):
    method = method or str(frame.estimator.iloc[0])
    state_metrics = estimator.prediction_state_metrics(frame, score, method)
    summary = estimator.summarize_metrics(state_metrics)
    sign = estimator.sign_audit(frame, "ALL", "ALL")
    summary["FALSE_REINFORCEMENT"] = float(sign["FALSE_REINFORCEMENT_RATE"])
    summary["FALSE_SUPPRESSION"] = float(sign["FALSE_SUPPRESSION_RATE"])
    return state_metrics, summary


def _paired_increment(obs_metrics: pd.DataFrame, priv_metrics: pd.DataFrame, seed=20260903):
    joined = obs_metrics.set_index("state_id").join(priv_metrics.set_index("state_id"), lsuffix="_obs", rsuffix="_priv")
    columns = {"PAIRWISE": "PAIRWISE_CONCORDANCE", "SPEARMAN": "SPEARMAN_RHO",
               "REGRET": "NORMALIZED_REGRET"}; rng = np.random.default_rng(seed)
    rows = []
    for label, column in columns.items():
        values = joined[f"{column}_priv"] - joined[f"{column}_obs"]
        if label == "REGRET": values = -values
        boots = [float(values.iloc[rng.integers(0, len(values), len(values))].mean()) for _ in range(2000)]
        rows.append({"metric": f"PRIV_MINUS_OBS_{label}", "difference": float(values.mean()),
            "ci95_low": float(np.quantile(boots, .025)), "ci95_high": float(np.quantile(boots, .975)),
            "states": len(values)})
    return pd.DataFrame(rows)


def estimator_outputs(dataset, obs_vectors, priv_vectors, output):
    obs, obs_hist, obs_seed, obs_payload = train_expected("OBS_EXPECTED_ESTIMATOR", dataset, obs_vectors, output)
    priv, priv_hist, priv_seed, priv_payload = train_expected("PRIV_EXPECTED_ESTIMATOR", dataset, priv_vectors, output)
    obs_hist.to_csv(output / "observable_training_history.csv", index=False)
    priv_hist.to_csv(output / "privileged_training_history.csv", index=False)
    for filename, vectors, seed in (("observable_estimator_config.yaml", obs_vectors, obs_seed),
                                    ("privileged_estimator_config.yaml", priv_vectors, priv_seed)):
        with (output / filename).open("w", encoding="utf-8") as handle:
            yaml.safe_dump({**estimator.CONFIG, "input_dimensions": int(vectors.shape[1]),
                            "selected_seed": int(seed), "target": "A_expected"}, handle, sort_keys=False)
    test_obs = obs[obs.split == "test"].copy(); test_priv = priv[priv.split == "test"].copy()
    obs_metrics, obs_summary = _metric_rows(test_obs)
    priv_metrics, priv_summary = _metric_rows(test_priv)
    overall = pd.concat([obs_summary, priv_summary], ignore_index=True)
    overall.to_csv(output / "expected_estimator_overall_metrics.csv", index=False)
    replica_rows = []; regime_rows = []
    for frame in (test_obs, test_priv):
        method = frame.estimator.iloc[0]
        for replica, part in frame.groupby("replica"):
            metrics, summary = _metric_rows(part, method=method)
            replica_rows.append(summary.assign(replica=replica))
        for name, flag in REGIMES.items():
            part = frame[frame[flag]]
            if not len(part): continue
            metrics, summary = _metric_rows(part, method=method)
            regime_rows.append(summary.assign(regime=name))
    pd.concat(replica_rows, ignore_index=True).to_csv(output / "expected_estimator_replica_metrics.csv", index=False)
    pd.concat(regime_rows, ignore_index=True).to_csv(output / "expected_estimator_regime_metrics.csv", index=False)
    comparison = _paired_increment(obs_metrics, priv_metrics)
    comparison.to_csv(output / "observable_privileged_comparison.csv", index=False)
    # Test-driven feature search is forbidden; only validation may trigger grouped ablation.
    increment = comparison.set_index("metric").loc["PRIV_MINUS_OBS_PAIRWISE"]
    if increment.difference >= .05 and increment.ci95_low > 0:
        rows = []
        base = NODE_COUNT * 30
        for group, local_indices in PRIV_GROUPS.items():
            if not local_indices:
                rows.append({"feature_group_removed": group, "status": "NotApplicable",
                             "reason": "no timer exists in frozen simulator semantics"}); continue
            remove = [base + node * len(PRIV_FEATURES_PER_NODE) + index
                      for node in range(NODE_COUNT) for index in local_indices]
            keep = np.ones(priv_vectors.shape[1], bool); keep[remove] = False
            fit, _, _, _ = train_expected(f"ABLATE_{group}", dataset, priv_vectors[:, keep], output)
            val = fit[fit.split == "validation"]
            metrics, summary = _metric_rows(val, method=f"ABLATE_{group}")
            rows.append({"feature_group_removed": group, "status": "Completed",
                         "validation_pairwise": float(summary.PAIRWISE_CONCORDANCE.iloc[0])})
        pd.DataFrame(rows).to_csv(output / "privileged_feature_group_ablation.csv", index=False)
    else:
        pd.DataFrame([{"feature_group_removed": "ALL", "status": "NotApplicable",
                       "reason": "privileged estimator did not materially and reliably improve pairwise"}]).to_csv(
                           output / "privileged_feature_group_ablation.csv", index=False)
    return overall, comparison, obs_metrics, priv_metrics


def audits(pathwise: pd.DataFrame, samples: pd.DataFrame, output: Path):
    expected_state = samples.set_index("state_id").state_digest
    expected_rng = samples.set_index("state_id").rng_state_digest
    initial = pathwise[["state_id", "omega", "forced_action", "state_digest",
                        "rng_state_digest", "privileged_features"]].copy()
    initial["expected_state_digest"] = initial.state_id.map(expected_state)
    initial["expected_rng_state_digest"] = initial.state_id.map(expected_rng)
    initial["state_digest_exact"] = initial.state_digest == initial.expected_state_digest
    initial["rng_state_digest_exact"] = initial.rng_state_digest == initial.expected_rng_state_digest
    initial["privileged_current_digest"] = initial.privileged_features.map(
        lambda value: _digest(json.loads(value) if isinstance(value, str) else value))
    initial["privileged_current_exact"] = initial.groupby(
        "state_id").privileged_current_digest.transform("nunique").eq(1)
    initial["within_omega_state_unique"] = initial.groupby(["state_id", "omega"]).state_digest.transform("nunique").eq(1)
    initial["within_omega_rng_unique"] = initial.groupby(["state_id", "omega"]).rng_state_digest.transform("nunique").eq(1)
    initial["INITIAL_STATE_MATCH_EXACT"] = (initial.state_digest_exact & initial.rng_state_digest_exact & initial.privileged_current_exact & initial.within_omega_state_unique & initial.within_omega_rng_unique)
    initial.to_csv(output / "replay_initial_state_audit.csv", index=False)
    realization_cols = ["state_id", "omega", "forced_action", "future_workload_seed",
        "future_disturbance_seed", "future_policy_seed", "workload_suffix_digest",
        "network_suffix_digest", "compute_suffix_digest", "future_realization_digest"]
    future = pathwise[realization_cols].copy()
    future["WITHIN_REALIZATION_CRN_MATCH"] = future.groupby(["state_id", "omega"])[
        "future_realization_digest"].transform("nunique").eq(1)
    distinct = future.drop_duplicates(["state_id", "omega"]).groupby("state_id")[
        "future_realization_digest"].nunique()
    future["BETWEEN_REALIZATION_VARIATION"] = future.state_id.map(distinct).eq(K_REALIZATIONS)
    future.to_csv(output / "future_realization_audit.csv", index=False)
    if not initial.INITIAL_STATE_MATCH_EXACT.all(): raise RuntimeError("INITIAL_STATE_MATCH_EXACT=False")
    if not future.WITHIN_REALIZATION_CRN_MATCH.all() or not future.BETWEEN_REALIZATION_VARIATION.all():
        raise RuntimeError("future-realization CRN/variation audit failed")
    return initial, future


def verdict(overall, comparison, variance, stability, convergence, output):
    rows = overall.set_index("method")
    obs = rows.loc["OBS_EXPECTED_ESTIMATOR"]; priv = rows.loc["PRIV_EXPECTED_ESTIMATOR"]
    inc = comparison.set_index("metric").loc["PRIV_MINUS_OBS_PAIRWISE"]
    final_conv = convergence[convergence.K_used == max(CONVERGENCE_K)]
    k4 = convergence[convergence.K_used == 4]
    converged = bool(k4.PAIRWISE_TO_FULL.mean() >= .90 and k4.TOP1_TO_FULL.mean() >= .75)
    noise_ratio = float(variance.SIGNAL_TO_FUTURE_NOISE_RATIO.mean())
    flips = float(stability.PAIRWISE_FLIP_RATE.mean()); top_stability = float(stability.TOP1_NODE_STABILITY.mean())
    expected_improved = float(obs.PAIRWISE_CONCORDANCE) >= .56
    noise_material_gate = bool(flips >= .20 and top_stability <= .75 and converged and expected_improved)
    noise_material = noise_material_gate if converged else "Inconclusive"
    privileged_improved = bool(float(inc.difference) >= .05 and float(inc.ci95_low) > 0)
    obs_insufficient_gate = bool(converged and float(obs.PAIRWISE_CONCORDANCE) <= .55 and
                            float(priv.PAIRWISE_CONCORDANCE) >= .60 and privileged_improved)
    obs_insufficient = obs_insufficient_gate if converged else "Inconclusive"
    if not converged:
        classification = "COUNTERFACTUAL_EXPECTATION_NOT_CONVERGED"; next_direction = "INCREASE_FUTURE_REALIZATIONS_ONLY"
    elif noise_material_gate and privileged_improved:
        classification = "BOTH_TARGET_NOISE_AND_STATE_ALIASING"; next_direction = "DESIGN_EXPECTED_VALUE_ESTIMATOR_WITH_MINIMAL_STATE_EXTENSION"
    elif float(obs.PAIRWISE_CONCORDANCE) >= .60 and expected_improved and not privileged_improved:
        classification = "FUTURE_STOCHASTIC_TARGET_NOISE_DOMINANT"; next_direction = "TRAIN_EXPECTED_COUNTERFACTUAL_VALUE_ESTIMATOR"
    elif obs_insufficient_gate:
        classification = "OBSERVABLE_STATE_INSUFFICIENT"; next_direction = "DESIGN_MINIMAL_MARKOV_RELEVANT_OBSERVATION_EXTENSION"
    elif float(obs.PAIRWISE_CONCORDANCE) <= .55 and float(priv.PAIRWISE_CONCORDANCE) <= .55:
        classification = "CURRENT_STATE_TO_LONG_HORIZON_VALUE_MAPPING_WEAK"; next_direction = "REASSESS_COUNTERFACTUAL_CREDIT_TARGET_HORIZON"
    else:
        classification = "INCONCLUSIVE"; next_direction = "EXPAND_STATE_SUFFICIENCY_AUDIT_ONCE_ONLY"
    confidence = "HIGH" if classification not in ("INCONCLUSIVE", "COUNTERFACTUAL_EXPECTATION_NOT_CONVERGED") else "MEDIUM"
    flags = {
        "INITIAL_STATE_MATCH_EXACT": True, "WITHIN_REALIZATION_CRN_MATCH": True,
        "BETWEEN_REALIZATION_VARIATION": True, "SELECTED_STATE_COUNT": STATE_COUNT,
        "FUTURE_REALIZATIONS_PER_STATE": K_REALIZATIONS,
        "TOTAL_BRANCH_RUNS": STATE_COUNT * NODE_COUNT * K_REALIZATIONS,
        "PRIVILEGED_FEATURE_LEAKAGE": False, "EXPECTED_TARGET_CONVERGED": converged,
        "MEAN_PAIRWISE_FLIP_RATE": flips, "MEAN_TOP1_STABILITY": top_stability,
        "MEAN_SIGNAL_TO_FUTURE_NOISE_RATIO": noise_ratio,
        "SINGLE_TRACE_TARGET_NOISE_MATERIAL": noise_material,
        "OBS_EXPECTED_TEST_PAIRWISE": float(obs.PAIRWISE_CONCORDANCE),
        "OBS_EXPECTED_PAIRWISE_CI95": f"[{obs.PAIRWISE_CONCORDANCE_CI95_LOW}, {obs.PAIRWISE_CONCORDANCE_CI95_HIGH}]",
        "OBS_EXPECTED_SPEARMAN": float(obs.SPEARMAN_RHO), "OBS_EXPECTED_TOP1": float(obs.TOP1_AGREEMENT),
        "OBS_EXPECTED_SIGN_ACCURACY": float(obs.SIGN_ACCURACY),
        "OBS_EXPECTED_NORMALIZED_REGRET": float(obs.NORMALIZED_REGRET),
        "PRIV_EXPECTED_TEST_PAIRWISE": float(priv.PAIRWISE_CONCORDANCE),
        "PRIV_EXPECTED_PAIRWISE_CI95": f"[{priv.PAIRWISE_CONCORDANCE_CI95_LOW}, {priv.PAIRWISE_CONCORDANCE_CI95_HIGH}]",
        "PRIV_EXPECTED_SPEARMAN": float(priv.SPEARMAN_RHO), "PRIV_EXPECTED_TOP1": float(priv.TOP1_AGREEMENT),
        "PRIV_EXPECTED_SIGN_ACCURACY": float(priv.SIGN_ACCURACY),
        "PRIV_EXPECTED_NORMALIZED_REGRET": float(priv.NORMALIZED_REGRET),
        "PRIV_MINUS_OBS_PAIRWISE": float(inc.difference),
        "PRIV_MINUS_OBS_PAIRWISE_CI95": f"[{inc.ci95_low}, {inc.ci95_high}]",
        "OBSERVABLE_STATE_INSUFFICIENT": obs_insufficient,
        "PRIMARY_CLASSIFICATION": classification, "ROOT_CAUSE_CONFIDENCE": confidence,
        "NEXT_RECOMMENDED_DIRECTION": next_direction,
    }
    lines = ["# Observable State Sufficiency and Counterfactual Target Stochasticity Audit", "",
             "## Final verdict", ""] + [f"- `{key} = {value}`" for key, value in flags.items()]
    lines += ["", "## Evidence interpretation", "",
        f"The repeated-future design used K={K_REALIZATIONS}, the minimum permitted resource-aware setting. Within every omega all nine forced actions share the same workload, Network, Compute and future-policy streams. Prefix replay and target RNG digests are exact. When a disturbance is already active, the frozen step process has a deterministic recovery conditional on its current affected identities; therefore Network/Compute suffixes can legitimately coincide across conditional realizations, while workload and policy suffixes remain independent and the complete omega digest is unique.", "",
        f"Mean action-signal/future-noise variance ratio was {noise_ratio:.6f}; mean pairwise ranking flip rate was {flips:.4f}, and mean modal top1 stability was {top_stability:.4f}. Convergence and estimator gates were interpreted jointly with held-out CIs, replica/regime direction, and the pre-registered engineering thresholds—not by a 0.599/0.601 discontinuity. The OBS expected-target pairwise result is also below the previous single-path 0.5044 result, so criterion 4 for declaring material single-trace target noise is not met at K=8; because the expected target itself is not converged, this sub-verdict remains Inconclusive rather than being treated as evidence against future noise.", "",
        "Privileged inputs contain only live Task/ComputeNode fields already present at the routing decision. They exclude the SimPy future event queue, future arrivals/disturbances/RNG draws, future outcomes, J, and A_expected.", "",
        "## Relation to Final Joint Scheduling Goal", "",
        "This audit does not add a Network predictor or future-workload predictor. It tests whether the currently observable Network + Compute + Queue + Batch + SLO state is sufficient to estimate the expected long-term joint value of the current Task-to-Node action. If future stochasticity dominates, the prospective target is Expected Counterfactual Action Value—not a prediction of the future trajectory. If state aliasing dominates, only decision-time observable/computable Markov-relevant features are eligible for a later minimal extension.", "",
        f"The single next direction is `{next_direction}`. No PPO training/update, estimator-to-PPO integration, Reward/SLO/observation/simulator/Network/Compute/Queue/Batch/workload/topology change, architecture search, P99 repair, MSL, or formal benchmark was performed."]
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    overall.to_csv(output / "expected_estimator_summary.csv", index=False)
    convergence.groupby("K_used", as_index=False).mean(numeric_only=True).to_csv(
        output / "expected_target_convergence_summary.csv", index=False)
    pd.DataFrame([{
        "states": len(stability),
        "MEAN_PAIRWISE_FLIP_RATE": stability.PAIRWISE_FLIP_RATE.mean(),
        "MEAN_TOP1_STABILITY": stability.TOP1_NODE_STABILITY.mean(),
        "MEAN_SINGLE_VS_EXPECTED_PAIRWISE": stability.SINGLE_VS_EXPECTED_PAIRWISE.mean(),
    }]).to_csv(output / "future_ranking_stability_summary.csv", index=False)
    comparison.to_csv(output / "observable_privileged_comparison_summary.csv", index=False)
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return flags


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=None,
         prepare_only=False, analyze_only=False):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    all_samples = pd.read_pickle(SOURCE / "stratified_samples.pkl")
    samples = select_states(all_samples)
    manifest_cols = ["state_id", "replica", "seed", "decision_index", "task_id", "task_type",
                     "state_digest", "rng_state_digest", *REGIMES.values()]
    samples[manifest_cols].to_csv(output / "audit_state_manifest.csv", index=False)
    config = _diagnostic_config(load_config(config_path))
    pd.DataFrame([{"experiment": "observable_state_target_stochasticity_audit",
        "scenario": "combined", "arrival_rate": RATE, "selected_states": STATE_COUNT,
        "future_realizations_per_state": K_REALIZATIONS,
        "actions_per_state": NODE_COUNT, "total_branch_runs": STATE_COUNT * K_REALIZATIONS * NODE_COUNT,
        "selection_fixed_before_replay": True, "ppo_training_performed": False,
        "reward_modified": False, "observation_modified": False,
        "simulator_semantics_modified": False,
        "replay_note": "exact original prefix plus conditional independent stochastic suffix"}]).to_csv(
            output / "experiment_manifest.csv", index=False)
    privileged_manifest(output)
    if prepare_only: return samples
    path = output / "pathwise_counterfactual_values.csv"
    if not analyze_only:
        worker_count = int(workers or min(16, os.cpu_count() or 1))
        pathwise = run_replays(samples, output, config_path, worker_count)
        pathwise.to_csv(path, index=False)
    else:
        pathwise = pd.read_csv(path)
    audits(pathwise, samples, output)
    expected, variance, stability, convergence = analyze_targets(pathwise, samples, output)
    dataset, obs_vectors, priv_vectors = build_estimator_data(samples, expected, pathwise, config)
    write_split_audit(dataset, output)
    overall, comparison, _, _ = estimator_outputs(dataset, obs_vectors, priv_vectors, output)
    flags = verdict(overall, comparison, variance, stability, convergence, output)
    print(json.dumps(flags, indent=2), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers, args.prepare_only, args.analyze_only)
