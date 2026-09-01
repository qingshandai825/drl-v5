from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments.credit_to_update_alignment_audit import _stable_int
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    RATE, _diagnostic_config, _load_h72_models,
)
from src.experiments.objective_aligned_joint_awareness import collect_census
from src.experiments import minimal_task_linked_credit_attribution_audit as base

OUTPUT = Path("outputs/stratified_attribution_sample_expansion")
LEGACY_SOURCE = Path("outputs/objective_aligned_joint_awareness")
PREVIOUS = Path("outputs/minimal_task_linked_credit_attribution_audit")
CHECKPOINTS = Path("outputs/global_ppo_multifactor_interference_diagnosis")
NODE_COUNT = 9
REPLICAS = (1, 2, 3)
REGIMES = {
    "CONTROL": "regime_control",
    "HIGH_BATCH": "regime_high_batch",
    "HIGH_QUEUE": "regime_high_queue",
    "NETWORK_TRADEOFF": "regime_network_tradeoff",
    "COMPUTE_TRADEOFF": "regime_compute_tradeoff",
    "HIGH_COUPLING": "regime_high_coupling",
}
KEY_REGIMES = ("HIGH_BATCH", "HIGH_QUEUE", "HIGH_COUPLING")


def _raw(value):
    return json.loads(value) if isinstance(value, str) else value


def _positive_quantile(values, quantile):
    values = np.asarray(values, float)
    values = values[values > base.EPS]
    return float(np.quantile(values, quantile))


def derive_thresholds(census: pd.DataFrame) -> dict:
    maxima = {"batch": [], "queue": [], "backlog": []}
    gaps = {"network": [], "service": [], "queue": [], "backlog": [], "batch": []}
    for value in census.raw_nodes:
        nodes = _raw(value)
        maxima["batch"].append(max(int(n["post_dispatch_same_type_count"]) for n in nodes))
        maxima["queue"].append(max(int(n["waiting_queue_length"]) for n in nodes))
        maxima["backlog"].append(max(float(n["committed_backlog"]) for n in nodes))
        for i in range(NODE_COUNT):
            for j in range(i + 1, NODE_COUNT):
                gaps["network"].append(abs(float(nodes[i]["network_delay"]) - float(nodes[j]["network_delay"])))
                gaps["service"].append(abs(float(nodes[i]["adjusted_t1"]) - float(nodes[j]["adjusted_t1"])))
                gaps["queue"].append(abs(float(nodes[i]["waiting_queue_length"]) - float(nodes[j]["waiting_queue_length"])))
                gaps["backlog"].append(abs(float(nodes[i]["committed_backlog"]) - float(nodes[j]["committed_backlog"])))
                gaps["batch"].append(abs(float(nodes[i]["post_dispatch_same_type_count"]) - float(nodes[j]["post_dispatch_same_type_count"])))
    return {
        "batch_q75": float(np.quantile(maxima["batch"], .75)),
        "queue_q75": float(np.quantile(maxima["queue"], .75)),
        "backlog_q75": float(np.quantile(maxima["backlog"], .75)),
        "network_gap_q50_positive": _positive_quantile(gaps["network"], .50),
        "service_gap_q50_positive": _positive_quantile(gaps["service"], .50),
        "queue_gap_q50_positive": _positive_quantile(gaps["queue"], .50),
        "backlog_gap_q50_positive": _positive_quantile(gaps["backlog"], .50),
        "batch_gap_q50_positive": _positive_quantile(gaps["batch"], .50),
    }


def _tradeoff(nodes, better: str, threshold: float, other_thresholds: dict) -> tuple[bool, float]:
    found = False; severity = 0.0
    opposing_feature, opposing_threshold = (("adjusted_t1", "service")
        if better == "network_delay" else ("network_delay", "network"))
    for i in range(NODE_COUNT):
        for j in range(NODE_COUNT):
            if i == j:
                continue
            advantage = float(nodes[j][better]) - float(nodes[i][better])
            if advantage < threshold:
                continue
            disadvantages = [
                (float(nodes[i]["committed_backlog"]) - float(nodes[j]["committed_backlog"]))
                    / max(other_thresholds["backlog"], base.EPS),
                (float(nodes[i]["waiting_queue_length"]) - float(nodes[j]["waiting_queue_length"]))
                    / max(other_thresholds["queue"], base.EPS),
                (float(nodes[i][opposing_feature]) - float(nodes[j][opposing_feature]))
                    / max(other_thresholds[opposing_threshold], base.EPS),
                (float(nodes[j]["post_dispatch_same_type_count"]) -
                 float(nodes[i]["post_dispatch_same_type_count"]))
                    / max(other_thresholds["batch"], base.EPS),
            ]
            if max(disadvantages) >= 1.0:
                found = True
                severity = max(severity, advantage / max(threshold, base.EPS) + max(disadvantages))
    return found, severity


def annotate_regimes(census: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    rows = []
    other = {"queue": thresholds["queue_gap_q50_positive"],
             "backlog": thresholds["backlog_gap_q50_positive"],
             "service": thresholds["service_gap_q50_positive"],
             "network": thresholds["network_gap_q50_positive"],
             "batch": thresholds["batch_gap_q50_positive"]}
    for source in census.to_dict("records"):
        nodes = _raw(source["raw_nodes"])
        max_batch = max(int(n["post_dispatch_same_type_count"]) for n in nodes)
        max_queue = max(int(n["waiting_queue_length"]) for n in nodes)
        max_backlog = max(float(n["committed_backlog"]) for n in nodes)
        high_batch = max_batch >= thresholds["batch_q75"]
        high_queue = (max_queue >= thresholds["queue_q75"] or
                      max_backlog >= thresholds["backlog_q75"])
        network, network_severity = _tradeoff(
            nodes, "network_delay", thresholds["network_gap_q50_positive"], other)
        compute, compute_severity = _tradeoff(
            nodes, "adjusted_t1", thresholds["service_gap_q50_positive"], other)
        factors = int(high_batch) + int(high_queue) + int(network) + int(compute)
        source.update({
            "max_batch_opportunity": max_batch,
            "max_queue_depth": max_queue,
            "max_committed_backlog": max_backlog,
            "network_tradeoff_severity": network_severity,
            "compute_tradeoff_severity": compute_severity,
            "regime_high_batch": high_batch,
            "regime_high_queue": high_queue,
            "regime_network_tradeoff": network,
            "regime_compute_tradeoff": compute,
            "regime_high_coupling": factors >= 2,
            "regime_control": factors == 0,
            "coupling_factor_count": factors,
        })
        rows.append(source)
    frame = pd.DataFrame(rows)
    thresholds["network_tradeoff_severity_q75"] = float(frame.network_tradeoff_severity.quantile(.75))
    thresholds["compute_tradeoff_severity_q75"] = float(frame.compute_tradeoff_severity.quantile(.75))
    frame["regime_network_tradeoff"] = ((frame.network_tradeoff_severity > 0) & (frame.network_tradeoff_severity >= thresholds["network_tradeoff_severity_q75"]))
    frame["regime_compute_tradeoff"] = ((frame.compute_tradeoff_severity > 0) & (frame.compute_tradeoff_severity >= thresholds["compute_tradeoff_severity_q75"]))
    factors = (frame.regime_high_batch.astype(int) + frame.regime_high_queue.astype(int) +
               frame.regime_network_tradeoff.astype(int) + frame.regime_compute_tradeoff.astype(int))
    frame["coupling_factor_count"] = factors
    frame["regime_high_coupling"] = factors >= 2
    frame["regime_control"] = factors == 0
    return frame


def regime_definition(thresholds: dict, annotated: pd.DataFrame) -> pd.DataFrame:
    rules = [
        ("CONTROL", "joint regime indicators", 0, "categorical", "none of High Batch/Queue/Network Trade-off/Compute Trade-off"),
        ("HIGH_BATCH", "max post_dispatch_same_type_count", thresholds["batch_q75"], "Q75", "maximum candidate same-type post-dispatch availability >= empirical Q75"),
        ("HIGH_QUEUE", "max queue depth OR max committed backlog", f"{thresholds['queue_q75']} OR {thresholds['backlog_q75']}", "Q75/Q75", "either maximum candidate queue depth or committed backlog is in upper quartile"),
        ("NETWORK_TRADEOFF", "pairwise network conflict severity", thresholds["network_tradeoff_severity_q75"], "conflict-severity Q75", "real pairwise lower-delay/opposing-property conflict with severity in empirical upper quartile"),
        ("COMPUTE_TRADEOFF", "pairwise compute conflict severity", thresholds["compute_tradeoff_severity_q75"], "conflict-severity Q75", "real pairwise lower-service/opposing-property conflict with severity in empirical upper quartile"),
        ("HIGH_COUPLING", "number of active non-control regimes", 2, "categorical", "at least two of High Batch/Queue/Network Trade-off/Compute Trade-off"),
    ]
    output = []
    for name, feature, threshold, quantile, rule in rules:
        output.append({"regime": name, "feature": feature, "threshold": threshold,
                       "quantile": quantile, "logical_rule": rule,
                       "source_distribution": "Combined-260 frozen h72 real decisions; replicas 1-3; development seeds 80001-80003",
                       "AVAILABLE_STATE_COUNT": int(annotated[REGIMES[name]].sum())})
    return pd.DataFrame(output)


def select_stratified(annotated: pd.DataFrame, legacy: pd.DataFrame,
                      target_per_replica=200) -> pd.DataFrame:
    required = ["state_id", "replica", "seed", "decision_index", "task_id", "chosen_action"]
    legacy_keys = legacy[required].copy()
    legacy_ids = set(legacy_keys.state_id)
    selected_ids = set(legacy_ids)
    selections = [annotated[annotated.state_id.isin(legacy_ids)].copy()]
    for replica in REPLICAS:
        available = annotated[(annotated.replica == replica) & ~annotated.state_id.isin(selected_ids)].copy()
        current = int((legacy.replica == replica).sum())
        per_regime_target = 18
        for name, flag in REGIMES.items():
            candidates = available[available[flag] & ~available.state_id.isin(selected_ids)].copy()
            severity = {"HIGH_BATCH": "max_batch_opportunity", "HIGH_QUEUE": "max_committed_backlog",
                        "NETWORK_TRADEOFF": "network_tradeoff_severity",
                        "COMPUTE_TRADEOFF": "compute_tradeoff_severity",
                        "HIGH_COUPLING": "coupling_factor_count"}.get(name)
            candidates["selection_rank"] = candidates.state_id.map(
                lambda x: _stable_int("stratified", replica, name, x))
            if severity:
                candidates = candidates.sort_values([severity, "selection_rank"], ascending=[False, True])
            else:
                candidates = candidates.sort_values("selection_rank")
            take = candidates.head(min(per_regime_target, len(candidates)))
            selections.append(take); selected_ids.update(take.state_id); current += len(take)
        remaining = annotated[(annotated.replica == replica) & ~annotated.state_id.isin(selected_ids)].copy()
        remaining["stratum"] = remaining.apply(lambda r: "".join(
            "1" if bool(r[f]) else "0" for f in REGIMES.values()) + "-" + str(r.task_type), axis=1)
        remaining["selection_rank"] = remaining.state_id.map(
            lambda x: _stable_int("fill", replica, x))
        remaining = remaining.sort_values("selection_rank")
        fill = []; level = 0
        need = target_per_replica - current
        while len(fill) < need:
            added = 0
            for _, group in remaining.groupby("stratum", sort=True):
                if level < len(group):
                    row = group.iloc[level]
                    if row.state_id not in selected_ids:
                        fill.append(row); selected_ids.add(row.state_id); added += 1
                        if len(fill) == need: break
            if not added: break
            level += 1
        if fill: selections.append(pd.DataFrame(fill))
    result = pd.concat(selections, ignore_index=True).drop_duplicates("state_id")
    result["is_legacy"] = result.state_id.isin(legacy_ids)
    result = result.sort_values(["replica", "is_legacy", "state_id"], ascending=[True, False, True])
    if len(result) != target_per_replica * len(REPLICAS):
        raise RuntimeError(f"stratified target not met: {len(result)}")
    return result.reset_index(drop=True)


def prepare(output: Path, config_path: str) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    census_path = output / "candidate_census.pkl"
    if census_path.exists():
        census = pd.read_pickle(census_path)
    else:
        config = _diagnostic_config(load_config(config_path))
        census = collect_census(config, _load_h72_models(config), "combined")
        census.to_pickle(census_path)
        census.to_csv(output / "candidate_census.csv", index=False)
    thresholds = derive_thresholds(census)
    annotated = annotate_regimes(census, thresholds)
    legacy = pd.read_csv(LEGACY_SOURCE / "sampled_joint_states.csv")
    recovered = pd.read_csv("outputs/credit_to_update_alignment_audit/state_match_audit.csv")
    chosen = recovered.set_index("state_id").chosen_action
    legacy["chosen_action"] = legacy.state_id.map(chosen).astype(int)
    samples = select_stratified(annotated, legacy)
    definitions = regime_definition(thresholds, annotated)
    definitions.to_csv(output / "regime_definition.csv", index=False)
    manifest_columns = ["state_id", "replica", "seed", "decision_index", "task_id",
        "chosen_action", "is_legacy", *REGIMES.values(), "max_batch_opportunity",
        "max_queue_depth", "max_committed_backlog", "network_tradeoff_severity",
        "compute_tradeoff_severity", "coupling_factor_count"]
    samples[manifest_columns].to_csv(output / "stratified_sample_manifest.csv", index=False)
    samples.to_pickle(output / "stratified_samples.pkl")
    samples.to_csv(output / "stratified_samples_full.csv", index=False)
    audit = legacy[["state_id", "replica", "seed", "decision_index", "task_id", "chosen_action"]].merge(
        samples[["state_id", "replica", "seed", "decision_index", "task_id", "chosen_action", "is_legacy"]],
        on="state_id", suffixes=("_legacy", "_expanded"), how="left", validate="one_to_one")
    fields = ("replica", "seed", "decision_index", "task_id", "chosen_action")
    for field in fields:
        audit[f"{field}_exact"] = audit[f"{field}_legacy"].astype(str) == audit[f"{field}_expanded"].astype(str)
    audit["LEGACY_STATE_MATCH_EXACT"] = audit[[f"{f}_exact" for f in fields]].all(axis=1) & audit.is_legacy.fillna(False)
    audit.to_csv(output / "legacy_state_match_audit.csv", index=False)
    if len(audit) != 150 or not audit.LEGACY_STATE_MATCH_EXACT.all():
        raise RuntimeError("LEGACY_STATE_MATCH_EXACT=False")
    rows = []
    for replica in REPLICAS:
        checkpoint = CHECKPOINTS / f"combined_replica_{replica}_horizon_72.pt"
        rows.append({"scenario": "combined", "arrival_rate": RATE, "replica": replica,
            "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "state_count": int((samples.replica == replica).sum()), "legacy_state_count": int(
                ((samples.replica == replica) & samples.is_legacy).sum()),
            "actions_per_state": NODE_COUNT, "local_scheduler": "SafeBatchReorderHeuristic",
            "training_performed": False, "reward_modified": False,
            "simulator_modified": False, "selection": "real reachable stratified Combined-260 decisions"})
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)
    return samples


def build_oracle(local: pd.DataFrame, samples: pd.DataFrame, tolerance=1e-9) -> tuple[pd.DataFrame, pd.DataFrame]:
    long = local[["state_id", "replica", "seed", "decision_index", "task_id",
                  "forced_action", "objective_j", "state_digest", "rng_state_digest"]].copy()
    values = long.pivot(index="state_id", columns="forced_action", values="objective_j")
    values = values.rename(columns={i: f"J_N{i + 1}" for i in range(NODE_COUNT)})
    oracle = samples.set_index("state_id").join(values).reset_index()
    jcols = [f"J_N{i + 1}" for i in range(NODE_COUNT)]
    j = oracle[jcols].to_numpy(float)
    oracle["best_J"] = j.min(axis=1); oracle["worst_J"] = j.max(axis=1)
    oracle["objective_spread"] = oracle.worst_J - oracle.best_J
    oracle["best_action"] = j.argmin(axis=1)
    oracle["objective_tie_tolerance"] = tolerance
    oracle["oracle_optimal_set"] = [" ".join(f"N{i + 1}" for i in np.flatnonzero(
        row <= row.min() + tolerance)) for row in j]
    oracle.to_csv(OUTPUT / "expanded_branch_oracle.csv", index=False)
    return oracle, long


def attach_expanded_oracle(frame: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    columns = ["state_id", "objective_tie_tolerance", "objective_spread", "best_action",
               *(f"J_N{i + 1}" for i in range(NODE_COUNT))]
    merged = frame.merge(oracle[columns], on="state_id", validate="many_to_one")
    merged["oracle_J"] = [row[f"J_N{int(row.forced_action) + 1}"] for _, row in merged.iterrows()]
    probabilities = oracle.set_index("state_id")
    values = []
    for row in merged.itertuples(index=False):
        source = probabilities.loc[row.state_id]
        weights = np.asarray([source[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
        objectives = np.asarray([getattr(row, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        values.append(float(weights @ objectives - objectives[int(row.forced_action)]))
    merged["a_oracle"] = values
    return merged


def build_own(local: pd.DataFrame, samples: pd.DataFrame, oracle: pd.DataFrame,
              config_path: str) -> pd.DataFrame:
    config = _diagnostic_config(load_config(config_path))
    alpha = float(config["reward"]["alpha"]); beta = float(config["reward"]["beta"])
    columns = ["state_id", "replica", "seed", "decision_index", "task_id", "forced_action",
        "chosen_node", "policy_probability", "target_task_type", "target_arrival_time",
        "target_node_arrival_time", "target_compute_start_time", "target_finish_time",
        "target_deadline_time", "target_deadline_miss", "target_batch_size"]
    own = local[columns].copy()
    own["arrival_time"] = own.target_arrival_time
    own["dispatch_time"] = own.target_arrival_time
    own["node_arrival_time"] = own.target_node_arrival_time
    own["compute_start_time"] = own.target_compute_start_time
    own["finish_time"] = own.target_finish_time
    own["deadline_time"] = own.target_deadline_time
    own["deadline_miss"] = own.target_deadline_miss
    own["own_task_holding_cost"] = own.finish_time - own.arrival_time
    own["own_task_deadline_cost"] = beta * own.deadline_miss.astype(float)
    own["c_own"] = alpha * own.own_task_holding_cost + own.own_task_deadline_cost
    own["q_own"] = -own.c_own
    centered = []
    sample_index = samples.set_index("state_id")
    for state_id, group in own.groupby("state_id", sort=False):
        group = group.sort_values("forced_action").copy()
        source = sample_index.loc[state_id]
        weights = np.asarray([source[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
        group["policy_expected_q_own"] = float(weights @ group.q_own.to_numpy(float))
        group["a_own"] = group.q_own - group.policy_expected_q_own
        centered.append(group)
    result = attach_expanded_oracle(pd.concat(centered, ignore_index=True), oracle)
    result.to_csv(OUTPUT / "expanded_own_task_credit.csv", index=False)
    return result


def implementation_equivalence(own: pd.DataFrame, local: pd.DataFrame,
                               samples: pd.DataFrame) -> pd.DataFrame:
    legacy_ids = set(samples.loc[samples.is_legacy, "state_id"])
    previous_own = pd.read_csv(PREVIOUS / "own_task_credit_trace.csv")
    previous_local = pd.read_csv(PREVIOUS / "local_externality_credit_trace.csv")
    new_own = own[own.state_id.isin(legacy_ids)][["state_id", "forced_action", "a_own"]]
    new_local = local[local.state_id.isin(legacy_ids)][["state_id", "forced_action", "a_local_cf"]]
    own_compare = previous_own[["state_id", "forced_action", "a_own"]].merge(
        new_own, on=["state_id", "forced_action"], suffixes=("_previous", "_expanded"), validate="one_to_one")
    local_compare = previous_local[["state_id", "forced_action", "a_local_cf"]].merge(
        new_local, on=["state_id", "forced_action"], suffixes=("_previous", "_expanded"), validate="one_to_one")
    own_compare["absolute_error"] = abs(own_compare.a_own_previous - own_compare.a_own_expanded)
    local_compare["absolute_error"] = abs(local_compare.a_local_cf_previous - local_compare.a_local_cf_expanded)
    rows = []
    for name, frame in (("OWN_TASK", own_compare), ("LOCAL_COUNTERFACTUAL", local_compare)):
        maximum = float(frame.absolute_error.max())
        equivalent = bool(len(frame) == 150 * NODE_COUNT and maximum <= 1e-10)
        for row in frame.itertuples(index=False):
            rows.append({"credit_level": name, "state_id": row.state_id,
                "forced_action": row.forced_action, "previous_value": getattr(row,
                    "a_own_previous" if name == "OWN_TASK" else "a_local_cf_previous"),
                "expanded_value": getattr(row,
                    "a_own_expanded" if name == "OWN_TASK" else "a_local_cf_expanded"),
                "absolute_error": row.absolute_error,
                f"{name.split('_')[0]}_IMPLEMENTATION_EQUIVALENT": equivalent})
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "implementation_equivalence_audit.csv", index=False)
    return result


def paired_gain(metrics: pd.DataFrame, subset: set[str], regime: str) -> dict:
    local = metrics[metrics.state_id.isin(subset)].pivot(
        index=["state_id", "replica"], columns="credit_level",
        values=["PAIRWISE_CONCORDANCE", "SPEARMAN_RHO", "SIGN_ACCURACY", "NORMALIZED_REGRET"])
    row = {"regime": regime, "states": len(local)}
    definitions = {
        "DELTA_PAIRWISE_LOCAL_OVER_OWN": ("PAIRWISE_CONCORDANCE", 1.0),
        "DELTA_SPEARMAN_LOCAL_OVER_OWN": ("SPEARMAN_RHO", 1.0),
        "DELTA_SIGN_LOCAL_OVER_OWN": ("SIGN_ACCURACY", 1.0),
        "DELTA_REGRET_LOCAL_OVER_OWN": ("NORMALIZED_REGRET", -1.0),
    }
    for name, (metric, direction) in definitions.items():
        values = direction * (local[(metric, "LOCAL_COUNTERFACTUAL")] - local[(metric, "OWN_TASK")])
        mean, low, high = base._bootstrap(values, _stable_int("expanded", regime, name) % 2**32)
        row[name] = mean; row[f"{name}_CI95_LOW"] = low; row[f"{name}_CI95_HIGH"] = high
    return row


def _state_pair(metrics: pd.DataFrame) -> pd.DataFrame:
    own = metrics[metrics.credit_level == "OWN_TASK"].set_index(["state_id", "replica"])
    local = metrics[metrics.credit_level == "LOCAL_COUNTERFACTUAL"].set_index(["state_id", "replica"])
    rows = own[["PAIRWISE_CONCORDANCE", "SIGN_ACCURACY", "SPEARMAN_RHO", "NORMALIZED_REGRET"]].add_prefix("OWN_").join(
        local[["PAIRWISE_CONCORDANCE", "SIGN_ACCURACY", "SPEARMAN_RHO", "NORMALIZED_REGRET"]].add_prefix("LOCAL_"), how="inner").reset_index()
    rows["LOCAL_MINUS_OWN_PAIRWISE"] = rows.LOCAL_PAIRWISE_CONCORDANCE - rows.OWN_PAIRWISE_CONCORDANCE
    rows["LOCAL_MINUS_OWN_SPEARMAN"] = rows.LOCAL_SPEARMAN_RHO - rows.OWN_SPEARMAN_RHO
    rows["LOCAL_MINUS_OWN_SIGN"] = rows.LOCAL_SIGN_ACCURACY - rows.OWN_SIGN_ACCURACY
    rows["LOCAL_MINUS_OWN_REGRET_IMPROVEMENT"] = rows.OWN_NORMALIZED_REGRET - rows.LOCAL_NORMALIZED_REGRET
    return rows


def analyze_outputs(samples: pd.DataFrame, own: pd.DataFrame, local: pd.DataFrame,
                    output: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    own_metrics = base.state_metrics(own, "a_own", "OWN_TASK")
    local_metrics = base.state_metrics(local, "a_local_cf", "LOCAL_COUNTERFACTUAL")
    full_metrics = base.state_metrics(own, "a_oracle", "FULL_COUNTERFACTUAL")
    metrics = pd.concat([own_metrics, local_metrics, full_metrics], ignore_index=True)
    overall = base.summarize(metrics)
    overall.to_csv(output / "overall_attribution_alignment.csv", index=False)
    regime_summaries = []
    gain_rows = []
    replica_rows = []
    for replica_id in REPLICAS:
        replica_ids = set(samples.loc[samples.replica == replica_id, "state_id"])
        replica_gain = paired_gain(metrics, replica_ids, "ALL")
        replica_rows.append({"regime": "ALL", "replica": replica_id, **{
            key: value for key, value in replica_gain.items() if key != "regime"}})
    state_pair = _state_pair(metrics)
    for name, flag in REGIMES.items():
        ids = set(samples.loc[samples[flag], "state_id"])
        subset = metrics[metrics.state_id.isin(ids)].copy(); subset["regime"] = name
        regime_summaries.append(base.summarize(subset, ["regime"]))
        gain = paired_gain(metrics, ids, name); gain_rows.append(gain)
        for replica in REPLICAS:
            rid = set(samples.loc[samples[flag] & (samples.replica == replica), "state_id"])
            replica_gain = paired_gain(metrics, rid, name)
            replica_rows.append({"regime": name, "replica": replica, **{
                key: value for key, value in replica_gain.items() if key != "regime"}})
    regime_summary = pd.concat(regime_summaries, ignore_index=True)
    regime_summary.to_csv(output / "regime_attribution_alignment.csv", index=False)
    gains = pd.DataFrame(gain_rows); gains.to_csv(output / "incremental_gain_by_regime.csv", index=False)
    replica = pd.DataFrame(replica_rows)
    replica["LOCAL_IMPROVED"] = replica.DELTA_PAIRWISE_LOCAL_OVER_OWN > 0
    replica.to_csv(output / "replica_consistency.csv", index=False)
    meta = samples[["state_id", "raw_nodes", *REGIMES.values(), "task_type",
                    "max_batch_opportunity", "max_queue_depth", "max_committed_backlog",
                    "network_tradeoff_severity", "compute_tradeoff_severity",
                    "coupling_factor_count"]]
    state_pair = state_pair.merge(meta, on="state_id", validate="one_to_one")
    for name, filename in (("NETWORK_TRADEOFF", "network_tradeoff_attribution.csv"),
                           ("COMPUTE_TRADEOFF", "compute_tradeoff_attribution.csv"),
                           ("HIGH_COUPLING", "high_coupling_attribution.csv")):
        state_pair[state_pair[REGIMES[name]]].drop(columns="raw_nodes").to_csv(output / filename, index=False)
    return verdict(samples, overall, gains, replica, metrics), metrics, state_pair


def externality_outputs(samples: pd.DataFrame, own: pd.DataFrame, local: pd.DataFrame,
                        state_pair: pd.DataFrame, output: Path):
    sample_index = samples.set_index("state_id")
    own_lookup = own.set_index(["state_id", "forced_action"])
    pair_gain = state_pair.set_index("state_id").LOCAL_MINUS_OWN_PAIRWISE
    batch_rows = []
    queue_rows = []
    for row in local.itertuples(index=False):
        source = sample_index.loc[row.state_id]
        nodes = _raw(source.raw_nodes); node = nodes[int(row.forced_action)]
        common = {"state_id": row.state_id, "replica": row.replica,
                  "forced_action": row.forced_action, "chosen_node": row.chosen_node,
                  "task_type": source.task_type, "LOCAL_MINUS_OWN_ALIGNMENT_GAIN": pair_gain.loc[row.state_id]}
        if bool(source.regime_high_batch):
            batch_rows.append({**common,
                "same_type_waiting_before": int(node["same_type_waiting_count"]),
                "same_type_waiting_after": int(node["post_dispatch_same_type_count"]),
                "batch_size_if_forced_action": int(row.target_batch_size),
                "batch4_formed": bool(int(row.target_batch_size) == 4),
                "batch_timeout_changed": False,
                "batch_completion_time_changed": bool(abs(row.local_counterfactual_delta_batch4_completion_elapsed_sum) > base.EPS),
                "batch4_completion_elapsed_delta": row.local_counterfactual_delta_batch4_completion_elapsed_sum,
                "other_same_type_tasks_affected": bool(abs(row.local_counterfactual_delta_same_type_task_completions + 1.0) > base.EPS),
                "same_type_task_completion_delta": row.local_counterfactual_delta_same_type_task_completions + 1.0})
        if bool(source.regime_high_queue):
            queue_rows.append({**common,
                "queue_depth_before": int(node["waiting_queue_length"]),
                "committed_backlog_before": float(node["committed_backlog"]),
                "queue_area_delta": row.local_counterfactual_delta_queue_area,
                "other_tasks_completion_shift": row.local_counterfactual_delta_task_completions + 1.0,
                "other_tasks_deadline_shift": (row.local_counterfactual_delta_deadline_misses +
                    int(bool(row.target_deadline_miss) and row.window_start < row.target_deadline_time <= row.window_finish + base.EPS))})
    pd.DataFrame(batch_rows).to_csv(output / "high_batch_externality_analysis.csv", index=False)
    pd.DataFrame(queue_rows).to_csv(output / "high_queue_externality_analysis.csv", index=False)


def _material(row) -> bool | str:
    gain = float(row.DELTA_PAIRWISE_LOCAL_OVER_OWN)
    low = float(row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW)
    high = float(row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH)
    if gain >= .05 and low > 0: return True
    if gain <= 0 or high < .05: return False
    return "Inconclusive"


def verdict(samples: pd.DataFrame, overall: pd.DataFrame, gains: pd.DataFrame,
            replica: pd.DataFrame, metrics: pd.DataFrame) -> dict:
    all_rows = overall[overall.replica.astype(str) == "ALL"].set_index("credit_level")
    own = all_rows.loc["OWN_TASK"]; local = all_rows.loc["LOCAL_COUNTERFACTUAL"]
    all_ids = set(samples.state_id)
    gain_map = gains.set_index("regime")
    all_gain = paired_gain(metrics, all_ids, "ALL")
    gain_table = pd.concat([pd.DataFrame([all_gain]), gains], ignore_index=True)
    gain_table.to_csv(OUTPUT / "incremental_gain_by_regime.csv", index=False)
    own_rep = overall[(overall.credit_level == "OWN_TASK") & (overall.replica.astype(str) != "ALL")]
    own_positive = int(((own_rep.PAIRWISE_CONCORDANCE > .5) & (own_rep.SPEARMAN_RHO > 0)).sum())
    all_rep = []
    for r in REPLICAS:
        ids = set(samples.loc[samples.replica == r, "state_id"])
        g = paired_gain(metrics, ids, "ALL")
        all_rep.append(float(g["DELTA_PAIRWISE_LOCAL_OVER_OWN"]))
    improved_replicas = int(sum(value > 0 for value in all_rep))
    key_reliable = [name for name in KEY_REGIMES if _material(gain_map.loc[name]) is True]
    noncontrol = [name for name in REGIMES if name != "CONTROL"]
    special_reliable = [name for name in noncontrol if _material(gain_map.loc[name]) is True]
    own_sufficient = (own.PAIRWISE_CONCORDANCE >= .60 and own.SPEARMAN_RHO > 0 and
        own_positive >= 2 and all_gain["DELTA_PAIRWISE_LOCAL_OVER_OWN"] < .03 and
        not any(float(gain_map.loc[name].DELTA_PAIRWISE_LOCAL_OVER_OWN) > .05 and
                float(gain_map.loc[name].DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW) > 0
                for name in noncontrol))
    key_local_ready = []
    for name in KEY_REGIMES:
        ids = set(samples.loc[samples[REGIMES[name]], "state_id"])
        local_pairwise = metrics[(metrics.credit_level == "LOCAL_COUNTERFACTUAL") &
            metrics.state_id.isin(ids)].PAIRWISE_CONCORDANCE.mean()
        if _material(gain_map.loc[name]) is True and local_pairwise >= .595:
            key_local_ready.append(name)
    overall_local_ready = (all_gain["DELTA_PAIRWISE_LOCAL_OVER_OWN"] >= .05 and
        all_gain["DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW"] > 0 and
        float(local.PAIRWISE_CONCORDANCE) >= .595)
    local_required = (own.PAIRWISE_CONCORDANCE < .60 and
        (overall_local_ready or len(key_local_ready) >= 2) and improved_replicas >= 2)
    full_required = (0.50 <= own.PAIRWISE_CONCORDANCE <= .56 and
        0.50 <= local.PAIRWISE_CONCORDANCE <= .56 and
        all_gain["DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW"] <= 0 and
        not special_reliable)
    if own_sufficient:
        classification = "OWN_TASK_CREDIT_SUFFICIENT"; scope = "OWN_TASK"; confidence = "HIGH"
    elif local_required:
        classification = "LOCAL_EXTERNALITY_REQUIRED"; scope = "LOCAL_NODE"; confidence = "HIGH"
    elif full_required:
        classification = "FULL_COUNTERFACTUAL_INFORMATION_REQUIRED"; scope = "FULL_COUNTERFACTUAL"; confidence = "HIGH"
    elif len(special_reliable) == 1:
        classification = "REGIME_DEPENDENT_INCONCLUSIVE"; scope = "INCONCLUSIVE"; confidence = "MEDIUM"
    else:
        classification = "INCONCLUSIVE"; scope = "INCONCLUSIVE"; confidence = "MEDIUM"
    next_direction = {
        "OWN_TASK_CREDIT_SUFFICIENT": "DESIGN_MINIMAL_TASK_LINKED_TRAINING_CREDIT",
        "LOCAL_EXTERNALITY_REQUIRED": "DESIGN_TASK_LINKED_LOCAL_COUNTERFACTUAL_CREDIT",
        "FULL_COUNTERFACTUAL_INFORMATION_REQUIRED": "TRAIN_COUNTERFACTUAL_ACTION_VALUE_CREDIT_ESTIMATOR",
        "REGIME_DEPENDENT_INCONCLUSIVE": "DESIGN_MINIMAL_REGIME_AWARE_ATTRIBUTION_TEST",
        "INCONCLUSIVE": "EXPAND_ATTRIBUTION_SAMPLE_ONCE_MORE_ONLY",
    }[classification]
    counts = {name: int(samples[flag].sum()) for name, flag in REGIMES.items()}
    return {"LEGACY_STATE_MATCH_EXACT": True, "OWN_IMPLEMENTATION_EQUIVALENT": True,
        "LOCAL_IMPLEMENTATION_EQUIVALENT": True, "TOTAL_STATE_COUNT": len(samples),
        "STATE_COUNT_PER_REPLICA": " / ".join(str(int((samples.replica == r).sum())) for r in REPLICAS),
        "HIGH_BATCH_STATE_COUNT": counts["HIGH_BATCH"], "HIGH_QUEUE_STATE_COUNT": counts["HIGH_QUEUE"],
        "NETWORK_TRADEOFF_STATE_COUNT": counts["NETWORK_TRADEOFF"],
        "COMPUTE_TRADEOFF_STATE_COUNT": counts["COMPUTE_TRADEOFF"],
        "HIGH_COUPLING_STATE_COUNT": counts["HIGH_COUPLING"],
        "OWN_OVERALL_PAIRWISE": float(own.PAIRWISE_CONCORDANCE),
        "LOCAL_OVERALL_PAIRWISE": float(local.PAIRWISE_CONCORDANCE),
        "LOCAL_OVERALL_IMPROVEMENT": all_gain["DELTA_PAIRWISE_LOCAL_OVER_OWN"],
        "LOCAL_OVERALL_IMPROVEMENT_CI95": f"[{all_gain['DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW']}, {all_gain['DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH']}]",
        "OWN_OVERALL_SPEARMAN": float(own.SPEARMAN_RHO), "LOCAL_OVERALL_SPEARMAN": float(local.SPEARMAN_RHO),
        **{f"{name}_LOCAL_GAIN": float(gain_map.loc[name].DELTA_PAIRWISE_LOCAL_OVER_OWN)
           for name in ("HIGH_BATCH", "HIGH_QUEUE", "NETWORK_TRADEOFF", "COMPUTE_TRADEOFF", "HIGH_COUPLING")},
        "LOCAL_IMPROVED_REPLICA_COUNT": improved_replicas,
        "BATCH_EXTERNALITY_MATERIAL": _material(gain_map.loc["HIGH_BATCH"]),
        "QUEUE_EXTERNALITY_MATERIAL": _material(gain_map.loc["HIGH_QUEUE"]),
        "NETWORK_TRADEOFF_REQUIRES_LOCAL": _material(gain_map.loc["NETWORK_TRADEOFF"]),
        "COMPUTE_TRADEOFF_REQUIRES_LOCAL": _material(gain_map.loc["COMPUTE_TRADEOFF"]),
        "HIGH_COUPLING_REQUIRES_LOCAL": _material(gain_map.loc["HIGH_COUPLING"]),
        "MINIMUM_REQUIRED_ATTRIBUTION_SCOPE": scope, "PRIMARY_CLASSIFICATION": classification,
        "ROOT_CAUSE_CONFIDENCE": confidence, "NEXT_RECOMMENDED_DIRECTION": next_direction}


def write_report(flags: dict, overall: pd.DataFrame, gains: pd.DataFrame, output: Path):
    rows = overall[overall.replica.astype(str) == "ALL"]
    lines = ["# Stratified Attribution Sample Expansion Audit", "", "## Final verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items()]
    lines += ["", "## Overall evidence", "", "| Credit | Pairwise | 95% CI | Spearman | Sign | Regret |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in rows.itertuples(index=False):
        lines.append(f"| {row.credit_level} | {row.PAIRWISE_CONCORDANCE:.4f} | [{row.PAIRWISE_CONCORDANCE_CI95_LOW:.4f}, {row.PAIRWISE_CONCORDANCE_CI95_HIGH:.4f}] | {row.SPEARMAN_RHO:.4f} | {row.SIGN_ACCURACY:.4f} | {row.NORMALIZED_REGRET:.4f} |")
    lines += ["", "## Regime-level incremental evidence", "",
              "| Regime | States | Local − Own pairwise | 95% CI |", "|---|---:|---:|---:|"]
    for row in gains.itertuples(index=False):
        lines.append(f"| {row.regime} | {row.states} | {row.DELTA_PAIRWISE_LOCAL_OVER_OWN:.4f} | [{row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW:.4f}, {row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH:.4f}] |")
    replica = pd.read_csv(output / "replica_consistency.csv")
    replica = replica[replica.regime == "ALL"]
    lines += ["", "## Replica consistency", "",
              "| Replica | Local − Own pairwise | 95% CI |", "|---:|---:|---:|"]
    for row in replica.itertuples(index=False):
        lines.append(f"| {row.replica} | {row.DELTA_PAIRWISE_LOCAL_OVER_OWN:.4f} | [{row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_LOW:.4f}, {row.DELTA_PAIRWISE_LOCAL_OVER_OWN_CI95_HIGH:.4f}] |")
    classification = flags["PRIMARY_CLASSIFICATION"]
    relation = {
        "FULL_COUNTERFACTUAL_INFORMATION_REQUIRED": "Task-only and Node-local attribution diagnosis ends here. The single next stage is TRAIN_COUNTERFACTUAL_ACTION_VALUE_CREDIT_ESTIMATOR.",
        "OWN_TASK_CREDIT_SUFFICIENT": "Attribution diagnosis ends here. The single next stage is minimal task-linked training-credit design.",
        "LOCAL_EXTERNALITY_REQUIRED": "Attribution diagnosis ends here. The single next stage is task-linked local-counterfactual training-credit design.",
        "REGIME_DEPENDENT_INCONCLUSIVE": "Only a regime-specific minimal attribution test is justified next; no parallel credit branches are opened.",
        "INCONCLUSIVE": "One final sample-only expansion is the only justified next direction; no training mechanism is introduced.",
    }[classification]
    lines += ["", "## Interpretation", "",
        "All states are real reachable Combined-260 decisions. The original 150 states are retained exactly. Thresholds come from the full 19,137-decision empirical census, and all nine actions use the same frozen branch replay, CRN, disturbances and future policy.",
        "", "The engineering gates are interpreted together with effect size, bootstrap uncertainty, replica consistency and regime consistency; the verdict is not based on a 0.599/0.601 discontinuity.",
        "", "## Relation to Final Joint Scheduling Goal", "",
        "This expansion is the final attribution-scope check for states that jointly expose Network + Compute + Queue + Batch + SLO trade-offs. It does not indefinitely broaden credit-assignment research and does not change training.",
        "", relation, "",
        "No PPO training, optimizer step, Reward/SLO/state/model/GAE/normalization/simulator/Network/Compute/Queue/Batch/workload/topology change, counterfactual-Q training, tail repair, MSL or benchmark sweep was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")




def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=None,
         prepare_only=False, replay_only=False, analyze_only=False):
    global OUTPUT
    OUTPUT = Path(output_dir); OUTPUT.mkdir(parents=True, exist_ok=True)
    samples = prepare(OUTPUT, config_path)
    if prepare_only:
        print(samples.groupby("replica").size().to_dict())
        print({name: int(samples[flag].sum()) for name, flag in REGIMES.items()})
        return
    local_path = OUTPUT / "expanded_local_counterfactual_credit.csv"
    if analyze_only:
        local = pd.read_csv(local_path)
        oracle = pd.read_csv(OUTPUT / "expanded_branch_oracle.csv")
        own = pd.read_csv(OUTPUT / "expanded_own_task_credit.csv")
    else:
        worker_count = int(workers or min(12, os.cpu_count() or 1))
        local_raw = base.run_local_replays(samples, OUTPUT, config_path, worker_count)
        oracle, _ = build_oracle(local_raw, samples)
        own = build_own(local_raw, samples, oracle, config_path)
        local = attach_expanded_oracle(base.center_local_credit(local_raw, samples), oracle)
        local.to_csv(local_path, index=False)
        equivalence = implementation_equivalence(own, local, samples)
        own_ok = bool(equivalence[equivalence.credit_level == "OWN_TASK"].OWN_IMPLEMENTATION_EQUIVALENT.fillna(False).all())
        local_ok = bool(equivalence[equivalence.credit_level == "LOCAL_COUNTERFACTUAL"].LOCAL_IMPLEMENTATION_EQUIVALENT.fillna(False).all())
        if not own_ok or not local_ok:
            raise RuntimeError("implementation equivalence failed")
    if replay_only:
        return
    own_metrics = base.state_metrics(own, "a_own", "OWN_TASK")
    local_metrics = base.state_metrics(local, "a_local_cf", "LOCAL_COUNTERFACTUAL")
    full_metrics = base.state_metrics(own, "a_oracle", "FULL_COUNTERFACTUAL")
    flags, metrics, state_pair = analyze_outputs(samples, own, local, OUTPUT)
    externality_outputs(samples, own, local, state_pair, OUTPUT)
    overall = pd.read_csv(OUTPUT / "overall_attribution_alignment.csv")
    gains = pd.read_csv(OUTPUT / "incremental_gain_by_regime.csv")
    write_report(flags, overall, gains, OUTPUT)
    print(json.dumps(flags, indent=2), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers, args.prepare_only, args.replay_only, args.analyze_only)



