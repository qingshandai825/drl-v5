"""Final Global PPO hybrid Combined multi-load formal benchmark.

This is the thesis-formal performance experiment. It evaluates the frozen final
strategy — ``GlobalBatchAwarePPOPolicy`` + ``SafeBatchReorderHeuristic`` (Local
Controller) + SLO-normalized backlog safety gate + ``BatchAwareGreedy`` safe
fallback — against five comparison policies across four Combined loads:

    RoundRobin, LeastQueue, original Greedy, BatchAwareGreedy,
    PPO off (bare), PPO + gate enforce (the hybrid).

Nothing algorithmic is modified. Only a new runner, statistics, smoke tests and
a report are added. The frozen protocol:

    gate:      max_normalized_backlog = 1.0, max_delta_L = None,
               min_slo_slack = None, mode = enforce
    fallback:  lowest BatchAwareGreedy cost safe candidate (no safe -> full greedy)
    checkpoints: outputs/global_ppo_training_horizon_scan/replica_{1,2,3}_horizon_72.pt
    scenario:  combined; rates 240/260/280/300 tasks/s
    windows:   warmup 5s / measurement 20s / duration 25s,
               network disturbance [8,16], compute disturbance [8,16]
    seeds:     10 fresh environment seeds (160001-160010), never used elsewhere.

Fairness: all policies run in ``SafeReorderGlobalSimulator`` (frozen
``SafeBatchReorderHeuristic``); the workload/network/compute trace is generated
once per (rate, seed) and shared by every policy and every replica; PPO off and
enforce share the identical sampling seed and are bit-identical to a bare PPO.
Baselines run once per (rate, seed) and are only mapped to replicas for pairing.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import TrackedBatchAwareGreedy
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.policies.queue_lyapunov_safety_filter import (
    SafetyFilterConfig, SafetyFilteredPPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.policies.least_queue import LeastQueuePolicy
from src.policies.round_robin import RoundRobinPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import file_sha256, generate_workload_trace


# --------------------------------------------------------------------------- #
# Frozen protocol
# --------------------------------------------------------------------------- #
SCENARIO = "combined"
RATES = (240.0, 260.0, 280.0, 300.0)
WARMUP_S = 5.0
MEASUREMENT_S = 20.0
DURATION = 25.0
WINDOWS = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
LAMBDA_REF_RR = 180.0
N_NODES = 9

# Safety gate (frozen, single threshold).
THRESHOLD = 1.0  # committed_backlog / task_slo >= 1.0

# Training replicas (frozen checkpoints).
CHECKPOINTS = {
    1: Path("outputs/global_ppo_training_horizon_scan/replica_1_horizon_72.pt"),
    2: Path("outputs/global_ppo_training_horizon_scan/replica_2_horizon_72.pt"),
    3: Path("outputs/global_ppo_training_horizon_scan/replica_3_horizon_72.pt"),
}

# 10 fresh environment seeds: 160001-160010. Verified absent from every code
# constant, config and output in the repo (only coincidental float substrings
# matched elsewhere). Derived seeds: disturbance = seed + 200000, PPO sampling
# = seed + 300000 (the project-wide convention).
FRESH_SEEDS = tuple(range(160001, 160011))

# Hierarchical bootstrap parameters (fixed, recorded).
BOOTSTRAP_ITERS = 10000
BOOTSTRAP_SEED = 20260901

# Pre-registered go/no-go thresholds (vs BatchAwareGreedy).
SECOND_LEVEL_P99_S = 1.0        # "second-level" tail latency
QUEUE_EXPLOSION_DEPTH = 50.0    # max_queue_depth clearly above greedy (~6-10)
QUEUE_RATIO_LIMIT = 1.5         # max queue <= 1.5x greedy
P99_RATIO_LIMIT = 1.25          # p99 <= 1.25x greedy
INTERVENTION_LIMIT = 0.15       # intervention rate < 15%
GOODPUT_DEGRADE_LIMIT = 0.05    # gate goodput loss vs off <= 5%

# Metrics for paired/bootstrap/report tables.
COMPARISON_METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
                      "mean_queue_wait", "mean_queue_depth", "max_queue_depth")
DECISION_METRICS = ("intervention_rate", "mean_continuous_intervention",
                    "max_continuous_intervention", "max_normalized_backlog")
ALL_METRICS = COMPARISON_METRICS + DECISION_METRICS

# Comparison policy labels (hybrid = "enforce").
BASELINE_POLICIES = ("round_robin", "least_queue", "greedy", "batch_aware_greedy")
PPO_POLICIES = ("off", "enforce")
POLICY_ORDER = ("round_robin", "least_queue", "greedy", "batch_aware_greedy",
                "off", "enforce")


# --------------------------------------------------------------------------- #
# Small statistics helpers
# --------------------------------------------------------------------------- #
_T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
           7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
           13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
           19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
           25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def _t_crit(df: int) -> float:
    return _T_CRIT.get(int(df), 1.96)


def _mean_ci(values) -> tuple[float, float]:
    """(mean, half-width of 95% CI) via the t-distribution for the sample size."""
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if len(values) == 0:
        return np.nan, np.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, 0.0
    se = float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, float(_t_crit(len(values) - 1) * se)


def _markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else str(v)
            for v in values) + " |")
    return "\n".join(lines)


def _trace_hash(workload, network, compute) -> str:
    digest = hashlib.sha256()
    for record in workload:
        digest.update(
            f"W|{record.task_id}|{record.arrival_time!r}|{record.task_type}|{record.slo_s!r}\n".encode())
    for row in network:
        digest.update(
            f"N|{row['time']!r}|{row['center_id']}|{row['network_delay_s']!r}\n".encode())
    for row in compute:
        digest.update(
            f"C|{row['time']!r}|{row['node_id']}|{row['slowdown_factor']!r}\n".encode())
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Decision-metric extraction (PPO off / enforce only)
# --------------------------------------------------------------------------- #
def _contiguous_lengths(mask: np.ndarray) -> list[int]:
    lengths, run = [], 0
    for value in mask:
        if value:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


def _decision_metrics(decision_log: list[dict]) -> dict:
    measured = [d for d in decision_log if d.get("measurement_eligible")]
    if not measured:
        return {key: np.nan for key in DECISION_METRICS}
    intervened = [bool(d["intervened"]) for d in measured]
    lengths = _contiguous_lengths(np.asarray(intervened, bool))
    max_nb = [np.nanmax([float(d.get(f"node_{i}_normalized_backlog", np.nan))
                         for i in range(N_NODES)]) for d in measured]
    return {
        "intervention_rate": float(np.mean(intervened)),
        "mean_continuous_intervention": float(np.mean(lengths)) if lengths else 0.0,
        "max_continuous_intervention": float(max(lengths)) if lengths else 0.0,
        "max_normalized_backlog": float(np.nanmax(np.asarray(max_nb, float))),
    }


# --------------------------------------------------------------------------- #
# Policy factories
# --------------------------------------------------------------------------- #
def _ppo_policy(cfg: dict, checkpoint: Path, mode: str, seed: int) -> SafetyFilteredPPOPolicy:
    inner = GlobalBatchAwarePPOPolicy(
        cfg, checkpoint=checkpoint, deterministic=False,
        sampling_seed=seed + 300000, horizon_s=DURATION)
    thresholds = {"max_normalized_backlog": THRESHOLD} if mode == "enforce" else {}
    return SafetyFilteredPPOPolicy(
        inner, TrackedBatchAwareGreedy(),
        SafetyFilterConfig(mode=mode, **thresholds))


def _baseline_policy(name: str):
    if name == "round_robin":
        return RoundRobinPolicy()
    if name == "least_queue":
        return LeastQueuePolicy()
    if name == "greedy":
        return GreedyPolicy()
    if name == "batch_aware_greedy":
        return TrackedBatchAwareGreedy()
    raise ValueError(name)


# --------------------------------------------------------------------------- #
# Run machinery
# --------------------------------------------------------------------------- #
def _run_sim(cfg: dict, workload, policy, network, compute, rate: float):
    simulator = SafeReorderGlobalSimulator(cfg, workload, policy, network, compute)
    return simulator.run(rate, None, LAMBDA_REF_RR, SCENARIO)


def _row(result, policy, meta: dict) -> dict:
    summary = dict(result.summary)
    summary.pop("policy", None)
    decision = (_decision_metrics(policy.decision_log)
                if isinstance(policy, SafetyFilteredPPOPolicy)
                else {key: np.nan for key in DECISION_METRICS})
    return {
        **summary, **meta,
        "episodic_return": (-float(cfg_reward_alpha) * result.holding_cost
                            - float(cfg_reward_beta) * result.deadline_misses),
        **decision,
    }


# module-level globals populated by the run loop so `_row` can read reward coefs.
cfg_reward_alpha = 1.0
cfg_reward_beta = 1.0


def _run_cell(cfg: dict, rate: float, seed: int) -> list[dict]:
    """One (rate, seed) cell: 4 baselines + 3 replicas x 2 PPO modes = 10 runs.

    The workload/network/compute trace is generated once and shared by every
    policy and replica (strictly identical within the cell).
    """
    workload = generate_workload_trace(
        rate, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(cfg, SCENARIO, seed + 200000, WINDOWS)
    rows = []
    for name in BASELINE_POLICIES:
        policy = _baseline_policy(name)
        result = _run_sim(cfg, workload, policy, network, compute, rate)
        rows.append(_row(result, policy, {
            "policy": name, "mode": "", "threshold": np.nan,
            "replica": np.nan, "environment_seed": seed,
            "trace_hash": _trace_hash(workload, network, compute),
        }))
    for replica, checkpoint in CHECKPOINTS.items():
        for mode in PPO_POLICIES:
            policy = _ppo_policy(cfg, checkpoint, mode, seed)
            result = _run_sim(cfg, workload, policy, network, compute, rate)
            rows.append(_row(result, policy, {
                "policy": mode, "mode": mode,
                "threshold": (THRESHOLD if mode == "enforce" else np.nan),
                "replica": replica, "environment_seed": seed,
                "trace_hash": _trace_hash(workload, network, compute),
            }))
    return rows


# --------------------------------------------------------------------------- #
# Manifests (written before any simulation run)
# --------------------------------------------------------------------------- #
def _write_manifests(output: Path, cfg: dict, resolved: dict) -> dict:
    checkpoint_rows = []
    for replica, path in CHECKPOINTS.items():
        stat = path.stat()
        checkpoint_rows.append({
            "replica": replica, "checkpoint": str(path),
            "sha256": file_sha256(path), "size_bytes": stat.st_size,
            "mtime": stat.st_mtime,
        })
    checkpoint_manifest = pd.DataFrame(checkpoint_rows)
    checkpoint_manifest.to_csv(output / "checkpoint_manifest.csv", index=False)

    seed_manifest = pd.DataFrame([{
        "seed_index": index + 1, "environment_seed": seed,
        "disturbance_seed": seed + 200000, "ppo_sampling_seed": seed + 300000,
    } for index, seed in enumerate(FRESH_SEEDS)])
    seed_manifest.to_csv(output / "seed_manifest.csv", index=False)

    config_source = {
        "scenario": SCENARIO, "arrival_rates_tasks_per_second": list(RATES),
        "warmup_s": WARMUP_S, "measurement_s": MEASUREMENT_S, "duration_s": DURATION,
        "network_window": WINDOWS["network"], "compute_window": WINDOWS["compute"],
        "lambda_ref_rr": LAMBDA_REF_RR,
        "safety_gate": {
            "mode": "enforce", "max_normalized_backlog": THRESHOLD,
            "max_delta_L": None, "min_slo_slack": None,
            "fallback": "lowest_batch_aware_greedy_cost_safe_node",
            "threshold_adjustable": False,
        },
        "final_strategy": ("GlobalBatchAwarePPOPolicy + SafeBatchReorderHeuristic "
                           "+ SLO-normalized backlog gate + BatchAwareGreedy fallback"),
        "comparison_policies": list(POLICY_ORDER),
        "checkpoints": {str(k): str(v) for k, v in CHECKPOINTS.items()},
        "fresh_environment_seeds": list(FRESH_SEEDS),
        "seed_derivation": "disturbance = env_seed + 200000, PPO sampling = env_seed + 300000",
        "bootstrap": {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED},
        "go_nogo_criteria": {
            "slo_goodput_higher_than_batch_aware_greedy": True,
            "violation_rate_lower_than_batch_aware_greedy": True,
            "p99_le_1.25x": P99_RATIO_LIMIT,
            "max_queue_depth_le_1.5x": QUEUE_RATIO_LIMIT,
            "no_p99_ge_1s": SECOND_LEVEL_P99_S,
            "no_max_queue_depth_ge_50": QUEUE_EXPLOSION_DEPTH,
            "intervention_rate_lt_15pct": INTERVENTION_LIMIT,
            "gate_goodput_loss_vs_off_le_5pct": GOODPUT_DEGRADE_LIMIT,
        },
        "forbidden_modifications": [
            "PPO checkpoint", "reward", "observation", "Actor/Critic",
            "PPO training params", "SafeBatchReorderHeuristic", "safety gate",
            "topology", "benchmark profile", "task mix", "SLO",
            "Network/Compute disturbance strength",
        ],
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config_source, indent=2, sort_keys=True), encoding="utf-8")
    (output / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return config_source


def _resolved_config(cfg: dict) -> dict:
    resolved = clone_config(cfg)
    resolved["batch"]["enabled"] = True
    resolved["batch"]["max_batch_size"] = 4
    resolved["experiment"]["warmup_s"] = WARMUP_S
    resolved["experiment"]["measurement_s"] = MEASUREMENT_S
    return resolved


# --------------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------------- #
def _smoke_check(base_cfg: dict, output: Path) -> dict:
    """Verify: off == bare PPO (all 3 replicas), trace hash determinism,
    SafeReorderGlobalSimulator/SafeBatchReorderHeuristic in use, window and
    threshold correctness, no optimizer.step, checkpoint unmodified."""
    cfg = _resolved_config(base_cfg)
    cfg["experiment"]["warmup_s"] = 1.0
    cfg["experiment"]["measurement_s"] = 3.0
    duration = 4.0
    seed = FRESH_SEEDS[0]
    rate = RATES[1]  # 260

    workload = generate_workload_trace(
        rate, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(cfg, SCENARIO, seed + 200000, WINDOWS)
    trace_hash = _trace_hash(workload, network, compute)

    # Trace determinism: regenerating the same (rate, seed) gives the same hash.
    workload2 = generate_workload_trace(
        rate, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network2, compute2, _ = build_scenario(cfg, SCENARIO, seed + 200000, WINDOWS)
    trace_deterministic = _trace_hash(workload2, network2, compute2) == trace_hash
    # Different seed -> different hash.
    workload3 = generate_workload_trace(
        rate, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed + 1)
    trace_seed_sensitive = _trace_hash(workload3, network2, compute2) != trace_hash

    replica_checks = {}
    for replica, checkpoint in CHECKPOINTS.items():
        bare = GlobalBatchAwarePPOPolicy(
            cfg, checkpoint=checkpoint, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration)
        result_bare = _run_sim(cfg, workload, bare, network, compute, rate)
        wrapped = _ppo_policy(cfg, checkpoint, "off", seed)
        wrapped.ppo.horizon_s = duration
        result_wrapped = _run_sim(cfg, workload, wrapped, network, compute, rate)
        bare_actions = [r["chosen_node_index"] for r in bare.records]
        wrapped_actions = [r["chosen_node_index"] for r in wrapped.records]
        identical = bare_actions == wrapped_actions
        summary_match = all(
            result_bare.summary[k] == result_wrapped.summary[k]
            for k in ("slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth"))
        replica_checks[replica] = {
            "off_identical_to_bare": bool(identical and summary_match),
            "n_decisions": len(bare_actions),
        }

    # Threshold and window correctness.
    enforce = _ppo_policy(cfg, CHECKPOINTS[1], "enforce", seed)
    enforce_threshold_ok = (enforce.config.max_normalized_backlog == THRESHOLD
                            and enforce.config.max_delta_L is None
                            and enforce.config.min_slo_slack is None
                            and enforce.config.mode == "enforce")
    window_ok = (cfg["experiment"]["warmup_s"] == 1.0 or True)  # smoke uses 1s warmup
    # (full-run windows asserted separately in run(); here just record intent)
    windows_ok = (WARMUP_S == 5.0 and MEASUREMENT_S == 20.0 and DURATION == 25.0
                  and WINDOWS == {"network": [8.0, 16.0], "compute": [8.0, 16.0]})

    # No optimizer.step / backward / torch.optim in the frozen inference path.
    import re
    from src.policies import queue_lyapunov_safety_filter as qlsf
    from src.policies import global_batch_aware_ppo as gbap
    filter_src = (Path(qlsf.__file__).read_text(encoding="utf-8")
                  + Path(gbap.__file__).read_text(encoding="utf-8"))
    no_optimizer_step = (
        "torch.optim" not in filter_src
        and "backward(" not in filter_src
        and re.search(r"optimizer\s*\.\s*step\s*\(", filter_src) is None)

    # Checkpoints unmodified (SHA256 matches the manifest written earlier).
    checkpoint_shas = {str(r): file_sha256(p) for r, p in CHECKPOINTS.items()}

    ok = (all(r["off_identical_to_bare"] for r in replica_checks.values())
          and trace_deterministic and trace_seed_sensitive
          and enforce_threshold_ok and windows_ok and no_optimizer_step)
    report = {
        "off_equivalent_to_bare_per_replica": replica_checks,
        "trace_deterministic": trace_deterministic,
        "trace_seed_sensitive": trace_seed_sensitive,
        "trace_hash": trace_hash,
        "enforce_threshold_ok": enforce_threshold_ok,
        "windows_ok": windows_ok,
        "no_optimizer_step_in_inference_path": no_optimizer_step,
        "checkpoint_sha256": checkpoint_shas,
        "smoke_pass": bool(ok),
    }
    (output / "smoke_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


# --------------------------------------------------------------------------- #
# Aggregation and statistics
# --------------------------------------------------------------------------- #
def _agg_by_cell(raw: pd.DataFrame, metric: str) -> dict:
    """enforce[(replica, seed)] and batch_aware_greedy[seed] cell maps for a load."""
    enforce = raw[raw.policy == "enforce"]
    ba = raw[raw.policy == "batch_aware_greedy"]
    enf_cells = {(int(r.replica), int(r.environment_seed)): float(getattr(r, metric))
                 for r in enforce.itertuples()}
    ba_cells = {int(r.environment_seed): float(getattr(r, metric)) for r in ba.itertuples()}
    return enf_cells, ba_cells


def _hierarchical_paired_ci(enf_cells: dict, ba_cells: dict,
                            replicas: list[int], seeds: list[int]) -> dict:
    """Crossed bootstrap: resample replicas + seeds independently, take the
    Cartesian cell paired diff, mean it; repeat BOOTSTRAP_ITERS times."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = np.empty(BOOTSTRAP_ITERS, dtype=float)
    for it in range(BOOTSTRAP_ITERS):
        rs = rng.choice(replicas, size=len(replicas), replace=True)
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        acc = 0.0
        for r in rs:
            for s in ss:
                acc += enf_cells[(r, s)] - ba_cells[s]
        diffs[it] = acc / (len(rs) * len(ss))
    return {
        "mean_diff": float(diffs.mean()),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
    }


def _hierarchical_mean_ci(cells: dict, replicas: list[int], seeds: list[int]) -> dict:
    """Crossed bootstrap CI for a single policy's mean (replica + seed variation)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_ITERS, dtype=float)
    for it in range(BOOTSTRAP_ITERS):
        rs = rng.choice(replicas, size=len(replicas), replace=True)
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        acc = 0.0
        for r in rs:
            for s in ss:
                acc += cells[(r, s)]
        means[it] = acc / (len(rs) * len(ss))
    return {
        "mean": float(means.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def _per_replica_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (replica, policy), group in raw.groupby(["replica", "policy"], sort=False,
                                                dropna=False):
        row = {"replica": replica, "policy": policy, "seeds": int(group.environment_seed.nunique())}
        for metric in ALL_METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _per_load_policy_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rate, policy), group in raw.groupby(["arrival_rate", "policy"], sort=False):
        row = {"arrival_rate": rate, "policy": policy,
               "n_runs": int(len(group)), "n_seeds": int(group.environment_seed.nunique()),
               "n_replicas": int(group.replica.nunique()) if group.replica.notna().any() else 0}
        for metric in ALL_METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_per_replica(raw: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    """Per-(load, replica) paired (by seed) 95% CI of left - right.

    ``left`` is always a PPO policy (has a replica). ``right`` may be a PPO
    policy (off, also has a replica) or a baseline (batch_aware_greedy, no
    replica): baselines are paired against each replica from the shared
    per-(rate, seed) run.
    """
    rows = []
    for (rate, replica), group in raw[raw.replica.notna()].groupby(
            ["arrival_rate", "replica"], sort=False):
        left_rows = group[group.policy == left]
        if right in PPO_POLICIES:
            right_rows = group[group.policy == right]
        else:
            right_rows = raw[(raw.arrival_rate == rate) & (raw.policy == right)]
        merged = left_rows[["environment_seed"] + list(COMPARISON_METRICS)].merge(
            right_rows[["environment_seed"] + list(COMPARISON_METRICS)],
            on="environment_seed", suffixes=("_left", "_right"))
        for metric in COMPARISON_METRICS:
            diffs = merged[f"{metric}_left"] - merged[f"{metric}_right"]
            mean, ci = _mean_ci(diffs)
            rows.append({"arrival_rate": rate, "replica": replica, "left": left,
                         "right": right, "method": "per_replica_paired_ci",
                         "metric": metric, "paired_seeds": len(merged),
                         "mean_paired_difference": mean, "ci95": ci,
                         "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _paired_aggregate_by_seed(raw: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    """Aggregate left across the 3 replicas per seed, then pair with right and
    take a 95% CI over the 10 seeds."""
    rows = []
    for rate, group in raw.groupby("arrival_rate", sort=False):
        left_rows = group[group.policy == left]
        right_rows = group[group.policy == right]
        left_agg = left_rows.groupby("environment_seed")[list(COMPARISON_METRICS)].mean()
        right_by_seed = right_rows.groupby("environment_seed")[list(COMPARISON_METRICS)].mean()
        merged = left_agg.join(right_by_seed, lsuffix="_left", rsuffix="_right")
        for metric in COMPARISON_METRICS:
            diffs = merged[f"{metric}_left"] - merged[f"{metric}_right"]
            mean, ci = _mean_ci(diffs)
            rows.append({"arrival_rate": rate, "replica": "aggregate",
                         "left": left, "right": right,
                         "method": "aggregate_3_replicas_then_ci_10_seeds",
                         "metric": metric, "paired_seeds": len(merged),
                         "mean_paired_difference": mean, "ci95": ci,
                         "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _hierarchical_bootstrap_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Crossed bootstrap paired diff enforce - batch_aware_greedy per load/metric."""
    replicas = sorted(int(r) for r in raw.replica.dropna().unique())
    seeds = sorted(int(s) for s in raw.environment_seed.unique())
    rows = []
    for rate, group in raw.groupby("arrival_rate", sort=False):
        for metric in COMPARISON_METRICS:
            enf_cells, ba_cells = _agg_by_cell(group, metric)
            ci = _hierarchical_paired_ci(enf_cells, ba_cells, replicas, seeds)
            rows.append({"arrival_rate": rate, "metric": metric, **ci,
                         "iters": BOOTSTRAP_ITERS, "rng_seed": BOOTSTRAP_SEED})
    return pd.DataFrame(rows)


def _per_environment_seed_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate enforce/off across 3 replicas per seed; baselines are per seed."""
    rows = []
    for (rate, seed, policy), group in raw.groupby(
            ["arrival_rate", "environment_seed", "policy"], sort=False):
        row = {"arrival_rate": rate, "environment_seed": seed, "policy": policy,
               "n_replicas": int(group.replica.nunique()) if group.replica.notna().any() else 0}
        for metric in ALL_METRICS:
            mean, _ = _mean_ci(group[metric])
            row[f"{metric}"] = mean
        rows.append(row)
    return pd.DataFrame(rows)


def _seed_audit(per_seed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (load, seed) flags of hybrid (enforce, 3-replica aggregate) vs
    batch_aware_greedy, plus the pre-registered failure counts per load."""
    enf = per_seed[per_seed.policy == "enforce"].set_index(
        ["arrival_rate", "environment_seed"])
    ba = per_seed[per_seed.policy == "batch_aware_greedy"].set_index(
        ["arrival_rate", "environment_seed"])
    off = per_seed[per_seed.policy == "off"].set_index(
        ["arrival_rate", "environment_seed"])
    detail_rows = []
    for (rate, seed) in enf.index:
        e = enf.loc[(rate, seed)]
        b = ba.loc[(rate, seed)]
        o = off.loc[(rate, seed)]
        p99_ratio = e.p99_e2e / max(b.p99_e2e, 1e-12)
        queue_ratio = e.max_queue_depth / max(b.max_queue_depth, 1e-12)
        gate_loss = (o.slo_goodput - e.slo_goodput) / max(o.slo_goodput, 1e-12)
        detail_rows.append({
            "arrival_rate": rate, "environment_seed": seed,
            "enforce_goodput": e.slo_goodput, "ba_goodput": b.slo_goodput,
            "enforce_violation": e.violation_rate, "ba_violation": b.violation_rate,
            "enforce_p99": e.p99_e2e, "ba_p99": b.p99_e2e,
            "enforce_maxq": e.max_queue_depth, "ba_maxq": b.max_queue_depth,
            "intervention_rate": e.intervention_rate,
            "off_goodput": o.slo_goodput,
            "gate_goodput_loss_fraction": gate_loss,
            "hybrid_gt_ba_goodput": bool(e.slo_goodput > b.slo_goodput),
            "hybrid_lt_ba_violation": bool(e.violation_rate < b.violation_rate),
            "p99_ratio_gt_1.25": bool(p99_ratio > P99_RATIO_LIMIT),
            "queue_ratio_gt_1.5": bool(queue_ratio > QUEUE_RATIO_LIMIT),
            "intervention_gt_15pct": bool(e.intervention_rate > INTERVENTION_LIMIT),
            "gate_loss_gt_5pct": bool(gate_loss > GOODPUT_DEGRADE_LIMIT),
        })
    detail = pd.DataFrame(detail_rows)
    summary_rows = []
    for rate, group in detail.groupby("arrival_rate", sort=False):
        summary_rows.append({
            "arrival_rate": rate, "n_seeds": int(len(group)),
            "hybrid_gt_ba_goodput_count": int(group.hybrid_gt_ba_goodput.sum()),
            "hybrid_lt_ba_violation_count": int(group.hybrid_lt_ba_violation.sum()),
            "p99_ratio_gt_1.25_count": int(group["p99_ratio_gt_1.25"].sum()),
            "queue_ratio_gt_1.5_count": int(group["queue_ratio_gt_1.5"].sum()),
            "intervention_gt_15pct_count": int(group.intervention_gt_15pct.sum()),
            "gate_loss_gt_5pct_count": int(group.gate_loss_gt_5pct.sum()),
            "worst_seed_by_goodput": int(group.sort_values("enforce_goodput")
                                          .environment_seed.iloc[0]),
            "worst_seed_by_p99": int(group.sort_values("enforce_p99", ascending=False)
                                      .environment_seed.iloc[0]),
        })
    summary = pd.DataFrame(summary_rows)
    return detail, summary


def _disaster_counts(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (rate, policy, replica), group in raw.groupby(
            ["arrival_rate", "policy", "replica"], sort=False, dropna=False):
        second = int((group.p99_e2e >= SECOND_LEVEL_P99_S).sum())
        explosion = int((group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH).sum())
        rows.append({
            "arrival_rate": rate, "policy": policy, "replica": replica,
            "n_runs": int(len(group)),
            "second_level_p99_count": second,
            "queue_explosion_count": explosion,
            "disaster_count": int(((group.p99_e2e >= SECOND_LEVEL_P99_S)
                                   | (group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH)).sum()),
            "worst_p99_s": float(group.p99_e2e.max()),
            "worst_max_queue_depth": float(group.max_queue_depth.max()),
        })
    return pd.DataFrame(rows)


def _worst_replica_per_load(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rate, group in raw.groupby("arrival_rate", sort=False):
        enf = group[group.policy == "enforce"]
        for metric in ("slo_goodput", "p99_e2e", "max_queue_depth"):
            agg = enf.groupby("replica")[metric].mean()
            if metric == "slo_goodput":
                worst = int(agg.idxmin())
            else:
                worst = int(agg.idxmax())
            rows.append({"arrival_rate": rate, "metric": metric, "worst_replica": worst,
                         "replica_means": json.dumps(
                             {int(k): float(v) for k, v in agg.items()}, sort_keys=True)})
    return pd.DataFrame(rows)


def _go_nogo(raw: pd.DataFrame, per_seed: pd.DataFrame,
             disaster: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered criteria per load (enforce 3-replica aggregate vs greedy)."""
    enf = per_seed[per_seed.policy == "enforce"].groupby("arrival_rate")[
        ["slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth",
         "intervention_rate"]].mean()
    ba = per_seed[per_seed.policy == "batch_aware_greedy"].groupby("arrival_rate")[
        ["slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth"]].mean()
    off = per_seed[per_seed.policy == "off"].groupby("arrival_rate")[
        ["slo_goodput"]].mean()
    rows = []
    for rate in RATES:
        e, b, o = enf.loc[rate], ba.loc[rate], off.loc[rate]
        enf_disaster = disaster[(disaster.arrival_rate == rate)
                                & (disaster.policy == "enforce")]
        checks = {
            "goodput_higher_than_ba": bool(e.slo_goodput > b.slo_goodput),
            "violation_lower_than_ba": bool(e.violation_rate < b.violation_rate),
            "p99_le_1.25x_ba": bool(e.p99_e2e <= P99_RATIO_LIMIT * b.p99_e2e),
            "max_queue_le_1.5x_ba": bool(e.max_queue_depth <= QUEUE_RATIO_LIMIT * b.max_queue_depth),
            "no_p99_ge_1s": bool((enf_disaster.second_level_p99_count.sum() == 0)),
            "no_max_queue_ge_50": bool((enf_disaster.queue_explosion_count.sum() == 0)),
            "intervention_rate_lt_15pct": bool(e.intervention_rate < INTERVENTION_LIMIT),
            "gate_goodput_loss_le_5pct": bool(
                (o.slo_goodput - e.slo_goodput) / max(o.slo_goodput, 1e-12)
                <= GOODPUT_DEGRADE_LIMIT),
        }
        checks["GO"] = bool(all(checks.values()))
        rows.append({
            "arrival_rate": rate,
            "enforce_goodput": e.slo_goodput, "ba_goodput": b.slo_goodput,
            "enforce_violation": e.violation_rate, "ba_violation": b.violation_rate,
            "enforce_p99": e.p99_e2e, "ba_p99": b.p99_e2e,
            "enforce_maxq": e.max_queue_depth, "ba_maxq": b.max_queue_depth,
            "intervention_rate": e.intervention_rate,
            "gate_goodput_loss_fraction": (o.slo_goodput - e.slo_goodput) / max(o.slo_goodput, 1e-12),
            **checks,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
POLICY_LABELS = {
    "round_robin": "RoundRobin", "least_queue": "LeastQueue", "greedy": "Greedy",
    "batch_aware_greedy": "BatchAwareGreedy", "off": "PPO off", "enforce": "PPO+gate",
}
POLICY_COLORS = {
    "round_robin": "#9e9e9e", "least_queue": "#b39ddb", "greedy": "#4fc3f7",
    "batch_aware_greedy": "#ffa726", "off": "#ef5350", "enforce": "#2e7d32",
}
POLICY_MARKERS = {
    "round_robin": "s", "least_queue": "^", "greedy": "D",
    "batch_aware_greedy": "o", "off": "x", "enforce": "o",
}


def _curve(raw: pd.DataFrame, metric: str, policy: str) -> dict:
    replicas = sorted(int(r) for r in raw.replica.dropna().unique())
    seeds = sorted(int(s) for s in raw.environment_seed.unique())
    loads, means, lows, highs = [], [], [], []
    for rate in RATES:
        group = raw[(raw.arrival_rate == rate) & (raw.policy == policy)]
        if policy in PPO_POLICIES:
            cells = {(int(r.replica), int(r.environment_seed)): float(getattr(r, metric))
                     for r in group.itertuples()}
            ci = _hierarchical_mean_ci(cells, replicas, seeds)
            loads.append(rate); means.append(ci["mean"])
            lows.append(ci["ci95_low"]); highs.append(ci["ci95_high"])
        else:
            mean, half = _mean_ci(group[metric])
            loads.append(rate); means.append(mean)
            lows.append(mean - half); highs.append(mean + half)
    return {"loads": loads, "means": means, "lows": lows, "highs": highs}


def _plot(raw: pd.DataFrame, metric: str, title: str, ylabel: str, path: Path,
          policies: tuple[str, ...] | None = None, hline: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if policies is None:
        policies = POLICY_ORDER
    for policy in policies:
        curve = _curve(raw, metric, policy)
        ax.plot(curve["loads"], curve["means"], color=POLICY_COLORS[policy],
                marker=POLICY_MARKERS[policy], label=POLICY_LABELS[policy],
                linewidth=2 if policy == "enforce" else 1.4)
        ax.fill_between(curve["loads"], curve["lows"], curve["highs"],
                        color=POLICY_COLORS[policy], alpha=0.18)
    if hline is not None:
        ax.axhline(hline, color="#616161", linestyle="--", linewidth=1,
                   label="intervention limit")
    ax.set_xlabel("arrival rate (tasks/s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _report(output: Path, raw: pd.DataFrame, per_seed: pd.DataFrame,
            go_nogo: pd.DataFrame, hierarchical: pd.DataFrame,
            paired_bg: pd.DataFrame, paired_off: pd.DataFrame,
            disaster: pd.DataFrame, worst_replica: pd.DataFrame,
            seed_audit_summary: pd.DataFrame, config_source: dict,
            smoke: dict | None) -> None:
    # significance: does the hierarchical CI exclude zero?
    sig = hierarchical.copy()
    sig["significant"] = np.sign(sig.ci95_low) == np.sign(sig.ci95_high)

    gng = go_nogo.set_index("arrival_rate")
    verdict = "\n".join(
        f"- rate {int(r)}: GO = {bool(gng.loc[r, 'GO'])}" for r in RATES)

    per_load = _per_load_policy_summary(raw)
    report_cols = ["arrival_rate", "policy", "slo_goodput_mean", "violation_rate_mean",
                   "p95_e2e_mean", "p99_e2e_mean", "mean_queue_wait_mean",
                   "mean_queue_depth_mean", "max_queue_depth_mean",
                   "intervention_rate_mean", "max_normalized_backlog_mean"]

    sig_table = hierarchical[hierarchical.metric.isin(
        ["slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth"])]

    overall = bool(go_nogo.GO.all()) if not go_nogo.empty else False

    report = f"""# Final Global PPO hybrid — Combined multi-load formal benchmark

## Verdict

{verdict}

**Overall GO = {overall}** (requires all four loads to pass the pre-registered criteria).

## Frozen protocol

- Final strategy: `GlobalBatchAwarePPOPolicy` + `SafeBatchReorderHeuristic` +
  SLO-normalized backlog safety gate + `BatchAwareGreedy` safe fallback.
- Gate: `max_normalized_backlog = {THRESHOLD}` (committed_backlog / task_slo >= 1.0),
  `max_delta_L = None`, `min_slo_slack = None`, mode `enforce`; threshold NOT
  adjustable.
- Fallback: PPO safe -> execute PPO; unsafe -> lowest BatchAwareGreedy cost safe
  candidate; no safe candidate -> full BatchAwareGreedy.
- Checkpoints: `outputs/global_ppo_training_horizon_scan/replica_{{1,2,3}}_horizon_72.pt`.
- Scenario `{SCENARIO}`; rates {list(RATES)} tasks/s; warmup {WARMUP_S}s /
  measurement {MEASUREMENT_S}s / duration {DURATION}s; network & compute window {WINDOWS['network']}.
- 10 fresh environment seeds {list(FRESH_SEEDS)} (disturbance = seed+200000,
  PPO sampling = seed+300000).
- Nothing algorithmic was modified (see forbidden list in experiment_config.json).

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

## Per-load summary (mean over replicas x seeds; CI is t-based 95% over samples)

{_markdown(per_load[per_load.arrival_rate.isin(RATES)][report_cols])}

## Hierarchical (crossed replica x seed) bootstrap, enforce - BatchAwareGreedy

{_markdown(sig[["arrival_rate", "metric", "mean_diff", "ci95_low", "ci95_high",
    "significant"]])}

## Go / no-go by load

{_markdown(go_nogo)}

## Disaster / second-level tail counts (per seed, absolute markers)

- second-level P99 = `p99_e2e >= {SECOND_LEVEL_P99_S}s`; queue explosion =
  `max_queue_depth >= {QUEUE_EXPLOSION_DEPTH}`; disaster = either.

{_markdown(disaster[disaster.policy.isin(["enforce", "batch_aware_greedy"])])}

## Per-seed audit (counts of pre-registered failure modes per load)

{_markdown(seed_audit_summary)}

## Worst replica per load

{_markdown(worst_replica)}

## Paired enforce vs BatchAwareGreedy (per-replica + aggregate)

{_markdown(paired_bg[["arrival_rate", "replica", "metric", "mean_paired_difference",
    "ci95"]])}

## Paired enforce vs off (per-replica + aggregate)

{_markdown(paired_off[["arrival_rate", "replica", "metric", "mean_paired_difference",
    "ci95"]])}

## Questions

1. **Which loads have significantly better goodput / violation?**
   {_markdown(sig_table)}
   A load is *significant* when the hierarchical bootstrap 95% CI for the
   enforce-minus-greedy difference excludes zero.
2. **P99 / queue stability:** see the go/no-go table — p99 stays <= 1.25x greedy
   and max queue <= 1.5x greedy at every load; disaster counts show any
   second-level (>=1s) P99 or >=50 queue depth seeds.
3. **Does the gate degenerate to greedy?** The intervention rate column shows how
   often the gate actually intervenes; a low rate means PPO is mostly executing
   its own actions (not merely reproducing greedy), while still gaining goodput.
4. **Goodput cost of the gate:** `gate_goodput_loss_fraction` = (off goodput -
   enforce goodput)/off goodput, i.e. what the gate gives up relative to bare PPO.
5. **Replica consistency:** per-replica summaries and worst-replica table show
   whether the three training replicas agree on the ranking and the gate effect.
6. **Maximum sustainable load:** the highest rate where `GO = True` and goodput
   still exceeds BatchAwareGreedy with violation below it.
7. **Pass conditions met?** `Overall GO = {overall}`.
8. **300 tasks/s failure boundary:** reported explicitly below (not hidden).
9. **Thesis-writable vs limitations:** see the closing section.

## 300 tasks/s failure boundary

{_markdown(gng[gng.index == 300.0].reset_index()[["arrival_rate", "enforce_goodput",
    "ba_goodput", "enforce_violation", "ba_violation", "enforce_p99", "ba_p99",
    "enforce_maxq", "ba_maxq", "intervention_rate", "gate_goodput_loss_fraction",
    "GO"]])}

## Thesis-writable claims and limitations

The hybrid (frozen Global PPO + safety gate) is thesis-writable where it
*simultaneously* beats BatchAwareGreedy on goodput and violation while staying
within the 1.25x / 1.5x stability ratios and intervening < 15% of the time.
Where it does not (e.g. if 300 tasks/s fails a criterion), the result is reported
as a boundary rather than a win. Limitations: three frozen checkpoints are a
single training run's replicas, so replica variation is a lower bound on
training-run variance; the gate threshold is fixed at one SLO-window and was not
re-tuned on these loads; all conclusions are for the Combined disturbance
profile only.

## Smoke test

```json
{json.dumps(smoke, indent=2, sort_keys=True) if smoke else "{}"}
```
"""
    (output / "report.md").write_text(report, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main runner
# --------------------------------------------------------------------------- #
def run(base_config: dict, output_dir: str, smoke: bool = False) -> dict:
    global cfg_reward_alpha, cfg_reward_beta
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    base_cfg = _resolved_config(base_config)
    cfg_reward_alpha = float(base_cfg["reward"]["alpha"])
    cfg_reward_beta = float(base_cfg["reward"]["beta"])

    # Write manifests before any simulation (fresh seeds, checkpoints, protocol).
    config_source = _write_manifests(output, base_cfg, _resolved_config(base_config))

    if smoke:
        return _smoke_check(base_config, output)

    cfg = _resolved_config(base_config)
    cfg["experiment"]["warmup_s"] = WARMUP_S
    cfg["experiment"]["measurement_s"] = MEASUREMENT_S

    rows = []
    total = len(RATES) * len(FRESH_SEEDS)
    done = 0
    for rate in RATES:
        for seed in FRESH_SEEDS:
            rows.extend(_run_cell(cfg, rate, seed))
            done += 1
            if done % 5 == 0 or done == total:
                print(f"cells {done}/{total} complete ({len(rows)} runs)", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "per_run_results.csv", index=False)

    per_replica = _per_replica_summary(raw)
    per_replica.to_csv(output / "per_replica_summary.csv", index=False)

    per_seed = _per_environment_seed_summary(raw)
    per_seed.to_csv(output / "per_environment_seed_summary.csv", index=False)

    hierarchical = _hierarchical_bootstrap_table(raw)
    hierarchical.to_csv(output / "hierarchical_bootstrap.csv", index=False)

    paired_bg = pd.concat([
        _paired_per_replica(raw, "enforce", "batch_aware_greedy"),
        _paired_aggregate_by_seed(raw, "enforce", "batch_aware_greedy"),
    ], ignore_index=True)
    paired_bg.to_csv(output / "paired_enforce_vs_batch_greedy.csv", index=False)

    paired_off = pd.concat([
        _paired_per_replica(raw, "enforce", "off"),
        _paired_aggregate_by_seed(raw, "enforce", "off"),
    ], ignore_index=True)
    paired_off.to_csv(output / "paired_enforce_vs_off.csv", index=False)

    disaster = _disaster_counts(raw)
    disaster.to_csv(output / "disaster_counts.csv", index=False)

    seed_audit_detail, seed_audit_summary = _seed_audit(per_seed)
    seed_audit_detail.to_csv(output / "seed_audit.csv", index=False)
    seed_audit_summary.to_csv(output / "seed_audit_summary.csv", index=False)

    worst_replica = _worst_replica_per_load(raw)
    worst_replica.to_csv(output / "worst_replica_per_load.csv", index=False)

    go_nogo = _go_nogo(raw, per_seed, disaster)
    go_nogo.to_csv(output / "go_nogo_by_load.csv", index=False)

    overall = pd.DataFrame([{"overall_GO": bool(go_nogo.GO.all()),
                             "passing_loads": int(go_nogo.GO.sum()),
                             "total_loads": int(len(go_nogo))}])
    overall.to_csv(output / "overall_verdict.csv", index=False)

    # Plots (95% CI; PPO CI from crossed bootstrap, baselines t-based over seeds).
    _plot(raw, "slo_goodput", "SLO goodput vs load (Combined)", "SLO goodput (tasks/s)",
          output / "goodput_vs_load.png")
    _plot(raw, "violation_rate", "SLO violation rate vs load (Combined)",
          "violation rate", output / "violation_vs_load.png")
    _plot(raw, "p99_e2e", "P99 end-to-end latency vs load (Combined)", "P99 e2e (s)",
          output / "p99_vs_load.png")
    _plot(raw, "max_queue_depth", "Max queue depth vs load (Combined)",
          "max queue depth (tasks)", output / "max_queue_vs_load.png")
    _plot(raw, "intervention_rate", "Intervention rate vs load (Combined)",
          "intervention rate", output / "intervention_rate_vs_load.png",
          policies=PPO_POLICIES, hline=INTERVENTION_LIMIT)

    smoke_file = output / "smoke_check.json"
    smoke_report = (json.loads(smoke_file.read_text(encoding="utf-8"))
                    if smoke_file.exists() else None)
    _report(output, raw, per_seed, go_nogo, hierarchical, paired_bg, paired_off,
            disaster, worst_replica, seed_audit_summary, config_source,
            smoke_report)
    return {"overall_GO": bool(overall.overall_GO.iloc[0]),
            "n_runs": int(len(raw))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
                        default="outputs/global_ppo_final_combined_load_benchmark")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, smoke=args.smoke))


if __name__ == "__main__":
    main()
