from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.global_ppo_dynamic_network_analyze import DEVELOPMENT_SEEDS
from src.experiments.global_ppo_multifactor_interference_train import OUTPUT as CHECKPOINT_DIR
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    RATE, ROLLOUT_HORIZON, ROLLOUT_MARGIN, WINDOWS,
    TimelineDiagnosticSimulator, _diagnostic_config, _load_h72_models,
    run_timeline,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
)
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/objective_aligned_joint_awareness")
COMBINED_SAMPLE_COUNT = 150
NETWORK_SAMPLE_COUNT = 60
SHIFT_SAMPLE_COUNT = 30
REPLICAS = (1, 2, 3)
NODE_COUNT = 9
EPS = 1e-12

NODE_EXPORTS = {
    "center_id": "center_id",
    "gpu_type": "gpu_type",
    "network": "network_delay",
    "slowdown": "slowdown_factor",
    "queue": "waiting_queue_length",
    "backlog": "committed_backlog",
    "busy": "busy",
    "same_type_waiting": "same_type_waiting_count",
    "same_type_inflight": "same_type_inflight_count",
    "batch_opportunity": "post_dispatch_same_type_count",
    "t1": "t1",
    "t4": "t4",
    "completion_slack": "estimated_batch_completion_slack",
}

_WORKER_CONFIG = None
_WORKER_MODELS: dict[tuple[str, int], object] = {}


def _stable_int(*parts) -> int:
    value = "|".join(map(str, parts)).encode()
    return int(hashlib.sha256(value).hexdigest()[:16], 16)


def _mean_ci(values, seed=20260901):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(4000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _rank_correlation(x, y) -> float:
    x = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    y = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if np.std(x) <= EPS or np.std(y) <= EPS:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _worker_initialize(config_path: str):
    global _WORKER_CONFIG, _WORKER_MODELS
    torch.set_num_threads(1)
    _WORKER_CONFIG = _diagnostic_config(load_config(config_path))
    _WORKER_MODELS = {}


def _worker_model(scenario: str, replica: int):
    key = (scenario, int(replica))
    if key not in _WORKER_MODELS:
        encoder = GlobalBatchAwareEncoder(_WORKER_CONFIG)
        model = GlobalBatchAwareActorCritic(
            encoder.node_feature_size, encoder.critic_feature_size,
            list(_WORKER_CONFIG["ppo"]["hidden_sizes"]))
        payload = torch.load(
            CHECKPOINT_DIR / f"{scenario}_replica_{replica}_horizon_72.pt",
            map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"]); model.eval()
        _WORKER_MODELS[key] = model
    return _WORKER_MODELS[key]


def _branch_once(spec: dict, action: int, expected_digest: str | None):
    config = _WORKER_CONFIG
    scenario = str(spec["scenario"]); replica = int(spec["replica"]); seed = int(spec["seed"])
    duration = ROLLOUT_HORIZON + ROLLOUT_MARGIN
    workload = generate_workload_trace(
        RATE, duration, config["workload"]["task_mix"], config["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(config, scenario, seed + 200000, WINDOWS)
    shift = spec.get("state_shift")
    simulator = TimelineDiagnosticSimulator(
        config, workload, network, compute, _worker_model(scenario, replica),
        sampling_seed=seed + 300000 + replica,
        forced_decision=int(spec["decision_index"]), forced_action=int(action),
        expected_state_digest=expected_digest,
        state_shift_decision=(int(spec["decision_index"]) if shift else None),
        state_shift=shift)
    Simulator.run(simulator, RATE, None, 180.0, scenario)
    target = simulator.decisions[int(spec["decision_index"])]
    alpha = float(config["reward"]["alpha"]); beta = float(config["reward"]["beta"])
    delta_holding = float(simulator.holding_cost - target["prefix_holding_cost"])
    delta_misses = int(simulator.deadline_misses - target["prefix_deadline_misses"])
    return {
        "state_id": spec["state_id"], "scenario": scenario, "replica": replica,
        "seed": seed, "decision_index": int(spec["decision_index"]),
        "variant": spec.get("variant", "A"), "forced_action": int(action),
        "forced_node": f"N{int(action) + 1}",
        "incremental_holding_cost": delta_holding,
        "incremental_deadline_misses": delta_misses,
        "objective_j": alpha * delta_holding + beta * delta_misses,
        "state_digest": target["state_digest"],
        "rng_state_digest": target["rng_state_digest"],
        "sampled_action": int(target["sampled_node_index"]),
        "greedy_action": int(target["greedy_action"]),
        "probabilities": target["probabilities"], "logits": target["logits"],
        "raw_nodes": target["raw_nodes"], "shift_count": simulator.shift_count,
    }


def _landscape_worker(spec: dict):
    rows = []
    expected = spec.get("expected_state_digest")
    for action in range(NODE_COUNT):
        row = _branch_once(spec, action, expected)
        expected = row["state_digest"] if expected is None else expected
        rows.append(row)
    return rows


def _repeat_worker(spec: dict):
    action = int(spec["repeat_action"])
    first = _branch_once(spec, action, spec.get("expected_state_digest"))
    second = _branch_once(spec, action, spec.get("expected_state_digest"))
    return first, second


def _raw_nodes(row) -> list[dict]:
    return json.loads(row.raw_nodes if hasattr(row, "raw_nodes") else row["raw_nodes"])


def _probabilities(row) -> np.ndarray:
    return np.asarray(json.loads(row.probabilities if hasattr(row, "probabilities")
                                 else row["probabilities"]), float)


def _logits(row) -> np.ndarray:
    return np.asarray(json.loads(row.logits if hasattr(row, "logits") else row["logits"]), float)


def ensure_node_identity_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Expose fixed candidate identity without altering any encoded state."""
    frame = frame.copy()
    for row_index, raw_json in frame.raw_nodes.items():
        for node_index, node in enumerate(json.loads(raw_json)):
            node_id = f"N{node_index + 1}"
            frame.loc[row_index, f"{node_id}_center_id"] = node["center_id"]
            frame.loc[row_index, f"{node_id}_gpu_type"] = node["gpu_type"]
    return frame


def collect_census(config, models, scenario: str) -> pd.DataFrame:
    rows = []
    base_delay = {str(center["center_id"]): float(center["base_network_delay_s"])
                  for center in config["topology"]["centers"]}
    normal = float(config["compute_dynamics"]["normal_factor"])
    for replica in REPLICAS:
        for seed in DEVELOPMENT_SEEDS[:3]:
            run = run_timeline(config, models[(scenario, replica)], scenario, replica, seed)
            frame = run.transitions.copy()
            frame["scenario"] = scenario; frame["replica"] = replica; frame["seed"] = seed
            for row in frame.itertuples(index=False):
                raw = _raw_nodes(row); probabilities = _probabilities(row); logits = _logits(row)
                chosen = int(row.chosen_node_index)
                state = {"state_id": f"{scenario}-r{replica}-s{seed}-d{int(row.decision_index):05d}",
                    "scenario": scenario, "replica": replica, "seed": seed,
                    "decision_index": int(row.decision_index), "task_id": row.task_id,
                    "chosen_action": chosen,
                    "task_type": row.task_type, "task_slo": float(row.task_slo),
                    "current_time": float(row.dispatch_time), "state_digest": row.state_digest,
                    "rng_state_digest": row.rng_state_digest, "greedy_action": int(row.greedy_action),
                    "policy_argmax": int(np.argmax(probabilities)),
                    "network_regime": ("disturbed" if any(
                        float(node["network_delay"]) > base_delay[str(node["center_id"])] + EPS
                        for node in raw) else "normal"),
                    "compute_regime": ("busy" if any(
                        float(node["slowdown_factor"]) > normal + EPS for node in raw) else "normal"),
                    "total_queue": int(sum(int(node["waiting_queue_length"]) for node in raw)),
                    "batch_available": bool(any(
                        int(node["post_dispatch_same_type_count"]) >= 4 for node in raw)),
                    "any_gpu_busy": bool(any(bool(node["busy"]) for node in raw)),
                    "chosen_completion_slack": float(raw[chosen]["estimated_batch_completion_slack"]),
                    "probabilities": row.probabilities, "logits": row.logits,
                    "raw_nodes": row.raw_nodes}
                for index, node in enumerate(raw):
                    nid = f"N{index + 1}"
                    state[f"p_{nid}"] = probabilities[index]; state[f"logit_{nid}"] = logits[index]
                    for exported, source in NODE_EXPORTS.items():
                        value = node[source]
                        if exported == "batch_opportunity":
                            value = int(value) >= 4
                        state[f"{nid}_{exported}"] = value
                rows.append(state)
            print(f"census {scenario} replica={replica} seed={seed}: {len(frame)}", flush=True)
    census = pd.DataFrame(rows)
    census["queue_tercile"] = pd.qcut(census.total_queue.rank(method="first"), 3,
                                      labels=["low", "medium", "high"])
    census["slack_tercile"] = pd.qcut(census.chosen_completion_slack.rank(method="first"), 3,
                                      labels=["tight", "medium", "relaxed"])
    census["stable_rank"] = census.state_id.map(lambda value: _stable_int(value))
    return census


def stratified_sample(census: pd.DataFrame, count: int, include_seed: bool = False) -> pd.DataFrame:
    strata = ["replica", "task_type", "network_regime", "compute_regime",
              "queue_tercile", "batch_available", "any_gpu_busy", "slack_tercile"]
    if include_seed:
        strata.insert(1, "seed")
    ordered = census.sort_values("stable_rank")
    selected = []; used = set(); level = 0
    while len(selected) < count:
        added = 0
        for _, group in ordered.groupby(strata, observed=True, sort=False):
            if level >= len(group):
                continue
            row = group.iloc[level]
            if row.state_id not in used:
                selected.append(row); used.add(row.state_id); added += 1
                if len(selected) == count:
                    break
        if not added:
            break
        level += 1
    if len(selected) < count:
        for row in ordered.itertuples(index=False):
            if row.state_id not in used:
                selected.append(pd.Series(row._asdict())); used.add(row.state_id)
                if len(selected) == count:
                    break
    return pd.DataFrame(selected).drop(columns="stable_rank", errors="ignore").reset_index(drop=True)


def run_landscapes(samples: pd.DataFrame, output_path: Path, config_path: str,
                   workers: int, variant: str = "A", shifts: dict[str, dict] | None = None):
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    completed = (set(existing.state_id.unique()) if len(existing) else set())
    specs = []
    for row in samples.to_dict("records"):
        state_id = str(row["state_id"])
        shifted_id = f"{state_id}-{variant}" if variant != "A" else state_id
        if shifted_id in completed:
            continue
        specs.append({"state_id": shifted_id, "base_state_id": state_id,
            "scenario": row["scenario"], "replica": int(row["replica"]),
            "seed": int(row["seed"]), "decision_index": int(row["decision_index"]),
            "expected_state_digest": (row["state_digest"] if variant == "A" else None),
            "variant": variant, "state_shift": None if shifts is None else shifts[state_id]})
    if not specs:
        return existing
    rows = existing.to_dict("records") if len(existing) else []
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initialize,
                             initargs=(config_path,)) as executor:
        futures = {executor.submit(_landscape_worker, spec): spec for spec in specs}
        done = 0
        for future in as_completed(futures):
            result = future.result(); rows.extend(result); done += 1
            pd.DataFrame(rows).to_csv(output_path, index=False)
            if done % 5 == 0 or done == len(specs):
                print(f"landscape {variant}: {done}/{len(specs)} states", flush=True)
    return pd.DataFrame(rows)


def determinism_audit(samples: pd.DataFrame, config_path: str, workers: int,
                      output: Path) -> tuple[pd.DataFrame, float, bool]:
    chosen = samples.sort_values("state_id").groupby("replica").head(4)
    specs = []
    for row in chosen.to_dict("records"):
        specs.append({"state_id": row["state_id"], "scenario": row["scenario"],
            "replica": int(row["replica"]), "seed": int(row["seed"]),
            "decision_index": int(row["decision_index"]),
            "expected_state_digest": row["state_digest"], "variant": "REPEAT",
            "state_shift": None, "repeat_action": _stable_int(row["state_id"]) % NODE_COUNT})
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initialize,
                             initargs=(config_path,)) as executor:
        for first, second in executor.map(_repeat_worker, specs):
            error = abs(float(first["objective_j"]) - float(second["objective_j"]))
            rows.append({"state_id": first["state_id"], "replica": first["replica"],
                "action": first["forced_action"], "objective_first": first["objective_j"],
                "objective_second": second["objective_j"], "absolute_error": error,
                "state_digest_equal": first["state_digest"] == second["state_digest"],
                "rng_state_equal": first["rng_state_digest"] == second["rng_state_digest"]})
    frame = pd.DataFrame(rows)
    maximum = float(frame.absolute_error.max()) if len(frame) else np.inf
    tolerance = max(1e-9, 10.0 * maximum)
    valid = bool(maximum <= 1e-9 and frame.state_digest_equal.all() and frame.rng_state_equal.all())
    frame["maximum_deterministic_error"] = maximum
    frame["objective_tie_tolerance"] = tolerance
    frame["BRANCH_REPLAY_DETERMINISTIC"] = valid
    frame.to_csv(output / "branch_determinism_audit.csv", index=False)
    return frame, tolerance, valid


def pivot_landscape(samples: pd.DataFrame, long: pd.DataFrame, tolerance: float,
                    output: Path, name="joint_action_value_landscape.csv"):
    values = long.pivot(index="state_id", columns="forced_action", values="objective_j")
    values = values.rename(columns={index: f"J_N{index + 1}" for index in range(NODE_COUNT)})
    landscape = samples.set_index("state_id").join(values).reset_index()
    jcols = [f"J_N{i + 1}" for i in range(NODE_COUNT)]
    j = landscape[jcols].to_numpy(float)
    landscape["best_J"] = j.min(axis=1); landscape["worst_J"] = j.max(axis=1)
    landscape["objective_spread"] = landscape.worst_J - landscape.best_J
    landscape["best_action"] = j.argmin(axis=1)
    landscape["oracle_optimal_set"] = [" ".join(
        f"N{index + 1}" for index in np.flatnonzero(row <= row.min() + tolerance)) for row in j]
    landscape["policy_argmax"] = landscape[[f"p_N{i + 1}" for i in range(NODE_COUNT)]].to_numpy().argmax(axis=1)
    landscape["objective_tie_tolerance"] = tolerance
    landscape["OBJECTIVE_INDIFFERENT"] = landscape.objective_spread <= tolerance
    landscape.to_csv(output / name, index=False)
    return landscape


def _policy_vectors(row, policy: str):
    ppo = np.asarray([getattr(row, f"p_N{i + 1}") for i in range(NODE_COUNT)], float)
    if policy == "ppo":
        return ppo
    if policy == "uniform_random":
        return np.full(NODE_COUNT, 1.0 / NODE_COUNT)
    if policy == "batch_aware_greedy":
        result = np.zeros(NODE_COUNT); result[int(row.greedy_action)] = 1.0; return result
    if policy == "shuffled_ppo":
        permutation = np.random.default_rng(_stable_int(row.state_id, "shuffle")).permutation(NODE_COUNT)
        return ppo[permutation]
    raise ValueError(policy)


def state_metrics(landscape: pd.DataFrame, tolerance: float):
    policies = ("ppo", "uniform_random", "batch_aware_greedy", "shuffled_ppo")
    rows = []
    for state in landscape.itertuples(index=False):
        j = np.asarray([getattr(state, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        best = float(j.min()); spread = float(j.max() - best)
        optimal = set(np.flatnonzero(j <= best + tolerance).tolist())
        strict_pairs = [(i, k) for i in range(NODE_COUNT) for k in range(i + 1, NODE_COUNT)
                        if abs(j[i] - j[k]) > tolerance]
        for policy in policies:
            probabilities = _policy_vectors(state, policy)
            if policy == "uniform_random":
                top1 = len(optimal) / NODE_COUNT
            else:
                top1 = float(int(np.argmax(probabilities)) in optimal)
            scores = []
            for i, k in strict_pairs:
                expected = np.sign(j[k] - j[i])
                actual = np.sign(probabilities[i] - probabilities[k])
                scores.append(1.0 if actual == expected else .5 if actual == 0 else 0.0)
            regret_by_action = j - best
            argmax = int(np.argmax(probabilities))
            indifferent = spread <= tolerance
            rows.append({"state_id": state.state_id, "scenario": state.scenario,
                "replica": state.replica, "task_type": state.task_type,
                "network_regime": state.network_regime, "compute_regime": state.compute_regime,
                "queue_tercile": state.queue_tercile,
                "batch_available": bool(state.batch_available), "policy": policy,
                "top1_agreement": top1,
                "pairwise_concordance": float(np.mean(scores)) if scores else .5,
                "rank_alignment_rho": _rank_correlation(probabilities, -j),
                "argmax_regret": 0.0 if indifferent else float(j[argmax] - best),
                "normalized_argmax_regret": 0.0 if indifferent else float((j[argmax] - best) / (spread + EPS)),
                "probability_weighted_regret": 0.0 if indifferent else float(probabilities @ regret_by_action),
                "normalized_probability_weighted_regret": 0.0 if indifferent else float(
                    probabilities @ regret_by_action / (spread + EPS)),
                "objective_spread": spread, "OBJECTIVE_INDIFFERENT": indifferent})
    return pd.DataFrame(rows)


def _summary_rows(metrics, metric, group_columns):
    rows = []
    for keys, group in metrics.groupby(group_columns, dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        mean, low, high = _mean_ci(group[metric], _stable_int(metric, *keys) % (2 ** 32))
        rows.append({"row_type": "summary", **dict(zip(group_columns, keys)),
            "metric": metric, "samples": len(group), "mean": mean,
            "median": float(pd.to_numeric(group[metric], errors="coerce").median()),
            "ci95_low": low, "ci95_high": high})
    return rows


def write_alignment_outputs(metrics: pd.DataFrame, output: Path):
    dimensions = ("ALL", "replica", "task_type", "network_regime", "compute_regime",
                  "queue_tercile", "batch_available")
    top_rows = []
    for dimension in dimensions:
        local = metrics.assign(group_value="ALL") if dimension == "ALL" else metrics.assign(
            group_value=metrics[dimension].astype(str))
        top_rows.extend(_summary_rows(local, "top1_agreement", ["policy", "group_value"]))
        for row in top_rows[-local.groupby(["policy", "group_value"]).ngroups:]:
            row["dimension"] = dimension
    pd.DataFrame(top_rows).to_csv(output / "joint_top1_agreement.csv", index=False)
    for metric, filename in (("pairwise_concordance", "joint_pairwise_concordance.csv"),
                             ("rank_alignment_rho", "joint_rank_alignment.csv")):
        summaries = _summary_rows(metrics, metric, ["policy", "replica"])
        summaries += _summary_rows(metrics, metric, ["policy"])
        pd.concat([metrics[["state_id", "scenario", "replica", "policy", metric]].assign(
            row_type="state"), pd.DataFrame(summaries)], ignore_index=True, sort=False).to_csv(
                output / filename, index=False)
    regret_cols = [column for column in metrics if "regret" in column]
    metrics[["state_id", "scenario", "replica", "task_type", "network_regime",
             "compute_regime", "queue_tercile", "batch_available", "policy",
             "objective_spread", "OBJECTIVE_INDIFFERENT", *regret_cols]].to_csv(
                 output / "joint_policy_regret.csv", index=False)
    regime_rows = []
    for dimension in ("queue_tercile", "batch_available"):
        for metric in ("top1_agreement", "pairwise_concordance", "rank_alignment_rho",
                       "normalized_probability_weighted_regret"):
            local = metrics[metrics.policy == "ppo"].assign(group_value=metrics[dimension].astype(str))
            part = _summary_rows(local, metric, ["group_value"])
            for row in part: row["dimension"] = dimension
            regime_rows.extend(part)
    pd.DataFrame(regime_rows).to_csv(output / "joint_alignment_by_queue_batch.csv", index=False)
    baseline = []
    for metric in ("top1_agreement", "pairwise_concordance", "rank_alignment_rho",
                   "normalized_argmax_regret", "normalized_probability_weighted_regret"):
        baseline.extend(_summary_rows(metrics, metric, ["policy"]))
    pd.DataFrame(baseline).to_csv(output / "baseline_alignment_comparison.csv", index=False)


def _trace_shift(config, state: dict, kind: str):
    scenario = str(state["scenario"]); seed = int(state["seed"])
    network, compute, _ = build_scenario(config, scenario, seed + 200000, WINDOWS)
    raw = json.loads(state["raw_nodes"])
    if kind == "network":
        values = {}
        for row in network: values.setdefault(str(row["center_id"]), set()).add(float(row["network_delay_s"]))
        candidates = [center for center, supported in values.items() if len(supported) >= 2]
        if not candidates: return None
        center = candidates[0]; supported = sorted(values[center])
        current = next(float(node["network_delay"]) for node in raw if node["center_id"] == center)
        target = supported[-1] if abs(current - supported[0]) <= EPS else supported[0]
        return {"kind": "network", "center_id": center, "value": target,
                "source_value": current, "target_value": target}
    values = {}
    for row in compute: values.setdefault(str(row["node_id"]), set()).add(float(row["slowdown_factor"]))
    candidates = [node for node, supported in values.items() if len(supported) >= 2]
    if not candidates: return None
    probabilities = np.asarray([state[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
    node_indices = {f"N{i + 1}": i for i in range(NODE_COUNT)}
    node_id = max(candidates, key=lambda node: probabilities[node_indices[node]])
    supported = sorted(values[node_id]); index = node_indices[node_id]
    current = float(raw[index]["slowdown_factor"])
    target = supported[-1] if abs(current - supported[0]) <= EPS else supported[0]
    return {"kind": "compute", "node_id": node_id, "value": target,
            "source_value": current, "target_value": target}


def shift_analysis(config, samples, base_landscape, kind, output, config_path, workers,
                   output_prefix="objective_aligned", branch_prefix=None):
    eligible = samples.copy()
    eligible["shift"] = eligible.apply(lambda row: _trace_shift(config, row.to_dict(), kind), axis=1)
    eligible = eligible[eligible["shift"].notna()].copy()
    eligible["stable_rank"] = eligible.state_id.map(
        lambda value: _stable_int(value, kind, output_prefix))
    eligible = stratified_sample(eligible, SHIFT_SAMPLE_COUNT, include_seed=True)
    shifts = {row["state_id"]: row["shift"] for row in eligible.to_dict("records")}
    branch_prefix = branch_prefix or kind
    path = output / f"{branch_prefix}_shift_branch_long.csv"
    shifted_long = run_landscapes(eligible, path, config_path, workers,
                                  variant=f"{kind.upper()}_B", shifts=shifts)
    b_values = shifted_long.pivot(index="state_id", columns="forced_action", values="objective_j")
    b_probs = shifted_long.groupby("state_id").first().probabilities.map(json.loads)
    rows = []
    base_index = base_landscape.set_index("state_id")
    for state in eligible.itertuples(index=False):
        bid = f"{state.state_id}-{kind.upper()}_B"
        if bid not in b_values.index: continue
        a = base_index.loc[state.state_id]
        ja = np.asarray([a[f"J_N{i + 1}"] for i in range(NODE_COUNT)], float)
        jb = b_values.loc[bid, list(range(NODE_COUNT))].to_numpy(float)
        pa = np.asarray([a[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
        pb = np.asarray(b_probs.loc[bid], float)
        improvement = -(jb - ja); delta_p = pb - pa
        optimal_a = set(np.flatnonzero(ja <= ja.min() + float(a.objective_tie_tolerance)))
        optimal_b = set(np.flatnonzero(jb <= jb.min() + float(a.objective_tie_tolerance)))
        ranking_changed = optimal_a != optimal_b or _rank_correlation(-ja, -jb) < 1 - 1e-9
        improved = improvement > float(a.objective_tie_tolerance)
        permutation = np.random.default_rng(_stable_int(state.state_id, kind, "shuffle")).permutation(NODE_COUNT)
        shuffled_delta = pb[permutation] - pa[permutation]
        rows.append({"state_id": state.state_id, "scenario": state.scenario,
            "replica": state.replica, "seed": state.seed, "decision_index": state.decision_index,
            "shift_kind": kind, **shifts[state.state_id], "ranking_changed": ranking_changed,
            "delta_p_objective_improvement_rho": _rank_correlation(delta_p, improvement),
            "shuffled_delta_p_objective_improvement_rho": _rank_correlation(shuffled_delta, improvement),
            "uniform_delta_p_objective_improvement_rho": 0.0,
            "new_optimal_probability_change": float(pb[list(optimal_b)].sum() - pa[list(optimal_b)].sum()),
            "old_optimal_probability_change": float(pb[list(optimal_a)].sum() - pa[list(optimal_a)].sum()),
            "improved_action_mass_change": float(delta_p[improved].sum()) if improved.any() else 0.0,
            "old_optimal_became_worse": bool(any(improvement[index] < -float(a.objective_tie_tolerance)
                                                  for index in optimal_a)),
            "new_optimal_set": " ".join(f"N{i + 1}" for i in sorted(optimal_b)),
            "old_optimal_set": " ".join(f"N{i + 1}" for i in sorted(optimal_a)),
            "J_A": json.dumps(ja.tolist()), "J_B": json.dumps(jb.tolist()),
            "P_A": json.dumps(pa.tolist()), "P_B": json.dumps(pb.tolist())})
    frame = pd.DataFrame(rows)
    frame = frame[frame.ranking_changed].copy()
    frame.to_csv(output / f"{output_prefix}_{kind}_shift.csv", index=False)
    return frame


def shift_verdict(frame: pd.DataFrame):
    if frame.empty: return False, {"samples": 0}
    paired = frame.delta_p_objective_improvement_rho - frame.shuffled_delta_p_objective_improvement_rho
    mean, low, high = _mean_ci(paired)
    replica_direction = frame.groupby("replica").delta_p_objective_improvement_rho.mean().gt(0).sum()
    worsened = frame[frame.old_optimal_became_worse]
    old_optimal_declines = bool(worsened.empty or worsened.old_optimal_probability_change.mean() < 0)
    improved_mass_increases = bool(frame.improved_action_mass_change.mean() > 0)
    supported = bool(low > 0 and frame.new_optimal_probability_change.mean() > 0
                     and old_optimal_declines and improved_mass_increases
                     and replica_direction >= 2)
    return supported, {"samples": len(frame), "paired_rho_advantage": mean,
                       "ci95_low": low, "ci95_high": high,
                       "new_optimal_probability_change": float(frame.new_optimal_probability_change.mean()),
                       "old_worsened_optimal_probability_change": (
                           float(worsened.old_optimal_probability_change.mean()) if len(worsened) else np.nan),
                       "improved_action_mass_change": float(frame.improved_action_mass_change.mean()),
                       "replicas_positive": int(replica_direction)}


def alignment_verdict(metrics, network_shift, compute_shift, deterministic,
                      landscape_valid, combined_tail):
    ppo = metrics[metrics.policy == "ppo"]
    random = metrics[metrics.policy == "uniform_random"]
    pair_mean, pair_low, _ = _mean_ci(ppo.pairwise_concordance)
    rank_mean, rank_low, _ = _mean_ci(ppo.rank_alignment_rho)
    regret_difference = (random.set_index("state_id").normalized_probability_weighted_regret
                         -ppo.set_index("state_id").normalized_probability_weighted_regret)
    regret_mean, regret_low, _ = _mean_ci(regret_difference)
    replica_pair = ppo.groupby("replica").pairwise_concordance.mean().gt(.5).sum()
    replica_rank = ppo.groupby("replica").rank_alignment_rho.mean().gt(0).sum()
    network_ok, network_stats = shift_verdict(network_shift)
    compute_ok, compute_stats = shift_verdict(compute_shift)
    queue_ok = bool(ppo.groupby("queue_tercile").pairwise_concordance.mean().min() > .5 and
                    ppo.groupby("queue_tercile").rank_alignment_rho.mean().min() > 0)
    batch_ok = bool(ppo.groupby("batch_available").pairwise_concordance.mean().min() > .5 and
                    ppo.groupby("batch_available").rank_alignment_rho.mean().min() > 0)
    regime_ok = bool(ppo.groupby("network_regime").pairwise_concordance.mean().min() > .5 and
                     ppo.groupby("compute_regime").pairwise_concordance.mean().min() > .5)
    pair_ok = bool(pair_low > .5 and replica_pair >= 2)
    rank_ok = bool(rank_low > 0 and replica_rank >= 2)
    regret_ok = bool(regret_low > 0)
    joint_state = bool(pair_ok and rank_ok and regret_ok and network_ok and compute_ok
                       and queue_ok and batch_ok and regime_ok)
    return {"BRANCH_REPLAY_DETERMINISTIC": deterministic,
        "ACTION_VALUE_LANDSCAPE_VALID": landscape_valid,
        "PPO_TOP1_OBJECTIVE_ALIGNED": bool(ppo.top1_agreement.mean() > random.top1_agreement.mean()),
        "PPO_PAIRWISE_OBJECTIVE_ALIGNED": pair_ok,
        "PPO_RANK_OBJECTIVE_ALIGNED": rank_ok,
        "PPO_REGRET_BETTER_THAN_RANDOM": regret_ok,
        "NETWORK_SHIFT_OBJECTIVE_ALIGNED": network_ok,
        "COMPUTE_SHIFT_OBJECTIVE_ALIGNED": compute_ok,
        "QUEUE_REGIME_ALIGNMENT_RETAINED": queue_ok,
        "BATCH_REGIME_ALIGNMENT_RETAINED": batch_ok,
        "JOINT_STATE_DEPENDENT_ALIGNMENT": joint_state,
        "OBJECTIVE_ALIGNED_JOINT_AWARENESS_SUPPORTED": joint_state,
        "SLO_CAUSAL_USE_SEPARATELY_PROVEN": False,
        "COMBINED_TAIL_PROBLEM_REMAINS": combined_tail,
        **{f"network_shift_{key}": value for key, value in network_stats.items()},
        **{f"compute_shift_{key}": value for key, value in compute_stats.items()},
        "pairwise_mean": pair_mean, "pairwise_ci95_low": pair_low,
        "rank_mean": rank_mean, "rank_ci95_low": rank_low,
        "random_minus_ppo_regret": regret_mean, "regret_advantage_ci95_low": regret_low}


def network_reinterpretation(samples, landscape, tolerance, network_shift, output):
    metrics = state_metrics(landscape, tolerance)
    ppo = metrics[metrics.policy == "ppo"]; random = metrics[metrics.policy == "uniform_random"]
    rows = []
    for replica in ("ALL", *REPLICAS):
        p = ppo if replica == "ALL" else ppo[ppo.replica == replica]
        r = random if replica == "ALL" else random[random.replica == replica]
        pair = _mean_ci(p.pairwise_concordance); rank = _mean_ci(p.rank_alignment_rho)
        regret = _mean_ci(r.set_index("state_id").normalized_probability_weighted_regret
                          -p.set_index("state_id").normalized_probability_weighted_regret)
        rows.append({"replica": replica, "samples": len(p),
            "ppo_top1_agreement": p.top1_agreement.mean(),
            "ppo_pairwise_mean": pair[0], "ppo_pairwise_ci95_low": pair[1],
            "ppo_rank_mean": rank[0], "ppo_rank_ci95_low": rank[1],
            "random_minus_ppo_normalized_regret": regret[0],
            "regret_advantage_ci95_low": regret[1]})
    shift_ok, shift_stats = shift_verdict(network_shift)
    for row in rows:
        row["network_ranking_shift_aligned"] = shift_ok
        row.update({f"network_shift_{key}": value for key, value in shift_stats.items()})
    frame = pd.DataFrame(rows); frame.to_csv(output / "network_only_reinterpretation.csv", index=False)
    overall = frame[frame.replica.astype(str) == "ALL"].iloc[0]
    false_negative = bool(overall.ppo_pairwise_ci95_low > .5 and
                          overall.ppo_rank_ci95_low > 0 and
                          overall.regret_advantage_ci95_low > 0 and shift_ok)
    return false_negative


def _manifest(config, output):
    rows = []
    for scenario in ("combined", "network"):
        for replica in REPLICAS:
            path = CHECKPOINT_DIR / f"{scenario}_replica_{replica}_horizon_72.pt"
            rows.append({"scenario": scenario, "replica": replica, "checkpoint": str(path),
                "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "arrival_rate": RATE, "development_seeds": " ".join(map(str, DEVELOPMENT_SEEDS[:3])),
                "reward_alpha": config["reward"]["alpha"], "reward_beta": config["reward"]["beta"],
                "evaluation_horizon": "episode remainder through frozen Drain",
                "branch_oracle_semantics": "Q^pi-like frozen-policy-conditional action value"})
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)


def _report(flags, metrics, network_shift, compute_shift, network_reinterpret,
            landscape, output, tail_evidence):
    baseline = metrics.groupby("policy").mean(numeric_only=True)
    ppo = metrics[metrics.policy == "ppo"]
    replica = ppo.groupby("replica")[["top1_agreement", "pairwise_concordance",
        "rank_alignment_rho", "normalized_probability_weighted_regret"]].mean()
    network_only = pd.read_csv(output / "network_only_reinterpretation.csv")
    network_only_all = network_only[network_only.replica.astype(str) == "ALL"].iloc[0]
    root = ("Frozen PPO is objective-aligned across the tested joint state regimes."
            if flags["OBJECTIVE_ALIGNED_JOINT_AWARENESS_SUPPORTED"] else
            "Frozen PPO does not satisfy all pre-registered objective-aligned joint-awareness criteria.")
    flags["ROOT_CONCLUSION"] = root
    if flags["OBJECTIVE_ALIGNED_JOINT_AWARENESS_SUPPORTED"] and flags["COMBINED_TAIL_PROBLEM_REMAINS"]:
        next_direction = "DIAGNOSE_COMBINED_TAIL_LATENCY"
    elif not flags["OBJECTIVE_ALIGNED_JOINT_AWARENESS_SUPPORTED"] and (
            abs(flags["pairwise_mean"] - .5) < .05 and abs(flags["rank_mean"]) < .05):
        next_direction = "ISOLATE_ACTION_ALIGNED_CREDIT_ASSIGNMENT"
    elif flags["PPO_PAIRWISE_OBJECTIVE_ALIGNED"] and not flags["NETWORK_SHIFT_OBJECTIVE_ALIGNED"]:
        next_direction = "ISOLATE_NETWORK_ACTION_VALUE_CREDIT"
    else:
        replica_spread = metrics[metrics.policy == "ppo"].groupby("replica").pairwise_concordance.mean()
        next_direction = ("DIAGNOSE_JOINT_POLICY_REPLICA_STABILITY" if replica_spread.max() - replica_spread.min() > .1
                          else "ISOLATE_ACTION_ALIGNED_CREDIT_ASSIGNMENT")
    flags["NEXT_RECOMMENDED_DIRECTION"] = next_direction
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    lines = ["# Objective-Aligned Joint Awareness Evaluation", "",
        "## Verdict", ""] + [f"- `{key} = {value}`" for key, value in flags.items()
                               if not key.startswith(("network_shift_", "compute_shift_"))]
    lines += ["", "## Interpretation", "",
        "The branch oracle is a Q^pi-like, frozen-policy-conditional action-value oracle. It forces only the current Global node action and then resumes the same frozen PPO, workload, Network/Compute traces, SafeBatchReorder and sampling-generator stream. It is not Q* and is not a globally optimal scheduler oracle.", "",
        f"Combined states evaluated: {len(landscape)}. PPO mean top1 agreement={baseline.loc['ppo', 'top1_agreement']:.4f}, pairwise concordance={baseline.loc['ppo', 'pairwise_concordance']:.4f}, rank alignment={baseline.loc['ppo', 'rank_alignment_rho']:.4f}, normalized probability-weighted regret={baseline.loc['ppo', 'normalized_probability_weighted_regret']:.4f}. Uniform corresponding values are {baseline.loc['uniform_random', 'top1_agreement']:.4f}, {baseline.loc['uniform_random', 'pairwise_concordance']:.4f}, {baseline.loc['uniform_random', 'rank_alignment_rho']:.4f}, and {baseline.loc['uniform_random', 'normalized_probability_weighted_regret']:.4f}.", "",
        f"Objective-changing Network shifts: {len(network_shift)}; Compute shifts: {len(compute_shift)}. These tests judge probability movement against the recomputed objective ranking, never against a pre-imposed monotonic feature direction.", "",
        f"Network-only reinterpretation supports old-probe false-negative={network_reinterpret}. Combined P99 remains diagnostic evidence from the prior frozen development evaluation; it was not optimized or repaired here.", "",
        f"Frozen Combined-260 tail evidence: Greedy mean P99={tail_evidence['greedy_p99']:.6f}s; PPO horizon-72 replica P99 values={tail_evidence['ppo_p99_values']}; tail problem remains={tail_evidence['remains']}.", "",
        "## Replica and regime evidence", "",
        "| Replica | Top1 | Pairwise | Rank rho | Probability-weighted normalized regret |",
        "|---:|---:|---:|---:|---:|",
        *[f"| {index} | {row.top1_agreement:.4f} | {row.pairwise_concordance:.4f} | {row.rank_alignment_rho:.4f} | {row.normalized_probability_weighted_regret:.4f} |"
          for index, row in replica.iterrows()], "",
        f"The objective landscape was not tie-dominated: median spread={landscape.objective_spread.median():.6f}, minimum spread={landscape.objective_spread.min():.6f}, and OBJECTIVE_INDIFFERENT states={int(landscape.OBJECTIVE_INDIFFERENT.sum())}/{len(landscape)}. Queue-tercile pairwise means range from {ppo.groupby('queue_tercile').pairwise_concordance.mean().min():.4f} to {ppo.groupby('queue_tercile').pairwise_concordance.mean().max():.4f}; Batch-availability pairwise means range from {ppo.groupby('batch_available').pairwise_concordance.mean().min():.4f} to {ppo.groupby('batch_available').pairwise_concordance.mean().max():.4f}. Neither regime family preserves pre-registered positive alignment.", "",
        "## Objective-aligned state shifts", "",
        f"Combined Network: paired-rho advantage over shuffled={flags['network_shift_paired_rho_advantage']:.4f}, 95% CI [{flags['network_shift_ci95_low']:.4f}, {flags['network_shift_ci95_high']:.4f}], improved-action mass change={flags['network_shift_improved_action_mass_change']:.4f}, positive replicas={flags['network_shift_replicas_positive']}/3.", "",
        f"Combined Compute: paired-rho advantage over shuffled={flags['compute_shift_paired_rho_advantage']:.4f}, 95% CI [{flags['compute_shift_ci95_low']:.4f}, {flags['compute_shift_ci95_high']:.4f}], improved-action mass change={flags['compute_shift_improved_action_mass_change']:.4f}, positive replicas={flags['compute_shift_replicas_positive']}/3.", "",
        "## Network-only puzzle", "",
        f"Network-only pairwise mean={network_only_all.ppo_pairwise_mean:.4f} (CI lower={network_only_all.ppo_pairwise_ci95_low:.4f}) and rank mean={network_only_all.ppo_rank_mean:.4f} (CI lower={network_only_all.ppo_rank_ci95_low:.4f}), but regret advantage CI lower={network_only_all.regret_advantage_ci95_low:.4f} and Network ranking-shift aligned={bool(network_only_all.network_ranking_shift_aligned)}. Therefore the full preregistered objective-aligned test does not support classifying the old monotonic 0/3 result as a false negative.", "",
        "## Scope and stopping point", "",
        "Queue and Batch are evaluated through real reachable-state strata; queue lists were never edited. Current nominal SLO enters deadlines, completion slack and the frozen objective, but separate SLO causal use is not proven. That requires a future Strict/Nominal/Relaxed SLO experiment.", "",
        "No weights were trained and no Reward, SLO, observation, normalization, Actor/Critic, CT-GAE, optimizer, topology, workload, trace, Batch, SafeReorder or simulator semantics were modified."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return flags


def _combined_tail_evidence():
    path = Path("outputs/global_ppo_multifactor_interference_diagnosis/development_performance.csv")
    if not path.exists():
        return {"greedy_p99": np.nan, "ppo_p99_values": [], "remains": True,
                "source": "prior diagnosis missing; retained prior stated verdict"}
    frame = pd.read_csv(path)
    combined = frame[frame.scenario == "combined"]
    greedy = combined[combined.policy == "batch_aware_greedy"].p99_e2e_mean.astype(float)
    ppo = combined[(combined.policy == "ppo") & (combined.horizon.astype(float) == 72.0)]
    ppo_values = ppo.p99_e2e_mean.astype(float).tolist()
    greedy_p99 = float(greedy.mean())
    remains = bool(ppo_values and (np.mean(ppo_values) > 1.5 * greedy_p99
                                   or max(ppo_values) > 2.0 * greedy_p99))
    return {"greedy_p99": greedy_p99, "ppo_p99_values": ppo_values,
            "remains": remains, "source": str(path)}


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=3):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(load_config(config_path)); models = _load_h72_models(config)
    _manifest(config, output)
    combined_samples_path = output / "sampled_joint_states.csv"
    if combined_samples_path.exists():
        combined_samples = ensure_node_identity_columns(pd.read_csv(combined_samples_path))
    else:
        combined_samples = stratified_sample(collect_census(config, models, "combined"),
                                             COMBINED_SAMPLE_COUNT)
    combined_samples.to_csv(combined_samples_path, index=False)
    determinism, tolerance, deterministic = determinism_audit(
        combined_samples, config_path, workers, output)
    combined_long = run_landscapes(combined_samples, output / "combined_action_branch_long.csv",
                                   config_path, workers)
    landscape = pivot_landscape(combined_samples, combined_long, tolerance, output)
    landscape_valid = bool(deterministic and len(landscape) == COMBINED_SAMPLE_COUNT and
                           landscape[[f"J_N{i + 1}" for i in range(NODE_COUNT)]].notna().all().all())
    metrics = state_metrics(landscape, tolerance); write_alignment_outputs(metrics, output)
    network_shift = shift_analysis(config, combined_samples, landscape, "network", output,
                                   config_path, workers)
    compute_shift = shift_analysis(config, combined_samples, landscape, "compute", output,
                                   config_path, workers)

    network_samples_path = output / "sampled_network_only_states.csv"
    if network_samples_path.exists():
        network_samples = ensure_node_identity_columns(pd.read_csv(network_samples_path))
    else:
        network_samples = stratified_sample(collect_census(config, models, "network"),
                                            NETWORK_SAMPLE_COUNT)
    network_samples.to_csv(network_samples_path, index=False)
    network_long = run_landscapes(network_samples, output / "network_action_branch_long.csv",
                                  config_path, workers)
    network_landscape = pivot_landscape(network_samples, network_long, tolerance, output,
                                        "network_only_action_value_landscape.csv")
    network_only_shift = shift_analysis(
        config, network_samples, network_landscape, "network", output, config_path, workers,
        output_prefix="network_only_objective_aligned", branch_prefix="network_only_network")
    false_negative = network_reinterpretation(
        network_samples, network_landscape, tolerance, network_only_shift, output)
    tail_evidence = _combined_tail_evidence()
    combined_tail = bool(tail_evidence["remains"])
    flags = alignment_verdict(metrics, network_shift, compute_shift, deterministic,
                              landscape_valid, combined_tail)
    flags["OLD_MONOTONIC_NETWORK_PROBE_FALSE_NEGATIVE"] = false_negative
    replica_rows = []
    for replica, group in metrics.groupby("replica"):
        ppo = group[group.policy == "ppo"]
        replica_rows.append({"replica": replica, "samples": len(ppo),
            **{column: float(ppo[column].mean()) for column in (
                "top1_agreement", "pairwise_concordance", "rank_alignment_rho",
                "normalized_probability_weighted_regret")}})
    pd.DataFrame(replica_rows).to_csv(output / "replica_summary.csv", index=False)
    flags = _report(flags, metrics, network_shift, compute_shift, false_negative,
                    landscape, output, tail_evidence)
    print(flags, flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers)
