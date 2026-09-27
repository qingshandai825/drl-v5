"""Go/no-go validation of the SLO-normalized backlog safety gate across
training replicas.

This runner applies the EXISTING, frozen ``QueueLyapunovSafetyFilter`` (no
modification to PPO, reward, observation, network structure, Local Controller,
or safety-gate logic) to three Stable-260-trained checkpoints
(``global_ppo_training_horizon_scan/replica_{1,2,3}_horizon_72.pt``) under the
fixed Combined-260 protocol:

    threshold = committed_backlog / task_slo >= 1.0   (``max_normalized_backlog=1.0``)
    fallback  = lowest-BatchAwareGreedy-cost safe node

Each workload/network/compute trace is strictly paired across Greedy, PPO off,
and PPO enforce. The 10 environment seeds are fresh (never used for
development, threshold selection, or formal evaluation anywhere in the repo).

The pre-registered go/no-go criteria are evaluated in ``_go_nogo``.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_batch_aware_ppo_diagnosis import _mean_ci
from src.experiments.global_ppo_safety_filter_combined import (
    DECISION_METRICS, PRIMARY_METRICS, _evaluation_config, _experiment_config,
    _filtered_ppo_policy, _greedy_policy, _markdown, _policy_summary,
    _run_block, _smoke_config,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.policies.queue_lyapunov_safety_filter import (
    SafetyFilterConfig, SafetyFilteredPPOPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


RATE = 260.0
SCENARIO = "combined"
THRESHOLD = 1.0  # committed_backlog / task_slo >= 1.0

CHECKPOINTS = {
    1: Path("outputs/global_ppo_training_horizon_scan/replica_1_horizon_72.pt"),
    2: Path("outputs/global_ppo_training_horizon_scan/replica_2_horizon_72.pt"),
    3: Path("outputs/global_ppo_training_horizon_scan/replica_3_horizon_72.pt"),
}

# 10 environment seeds confirmed absent from every code constant, config, and
# output in the repo (see experiment_config.csv). Derived seeds follow the same
# convention as the rest of the project: disturbance = seed + 200000,
# PPO sampling = seed + 300000.
FRESH_SEEDS = tuple(range(150001, 150011))

POLICY_SPECS = [
    ("greedy", "", {}),
    ("off", "off", {}),
    ("enforce", "enforce", {"max_normalized_backlog": THRESHOLD}),
]

# Pre-registered go/no-go thresholds (recorded before running).
SECOND_LEVEL_P99_S = 1.0        # "second-level" tail latency
QUEUE_EXPLOSION_DEPTH = 50.0    # max_queue_depth clearly above greedy (~6-10)
QUEUE_RATIO_LIMIT = 1.5         # max queue <= 1.5x greedy
P99_RATIO_LIMIT = 1.25          # p99 <= 1.25x greedy
INTERVENTION_LIMIT = 0.15       # intervention rate < 15%
GOODPUT_DEGRADE_LIMIT = 0.05    # stable PPO goodput degradation <= 5%

ALL_METRICS = PRIMARY_METRICS + DECISION_METRICS


def _per_replica_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (replica, policy), group in raw.groupby(["replica", "policy"], sort=False):
        row = {"replica": replica, "policy": policy, "seeds": int(group.environment_seed.nunique())}
        for metric in ALL_METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _pooled_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate across all 3 replicas (30 samples per policy)."""
    rows = []
    for policy, group in raw.groupby("policy", sort=False):
        row = {"policy": policy, "samples": int(len(group))}
        for metric in ALL_METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_diff_keyed(raw: pd.DataFrame, left: str, right: str,
                       keys: list[str]) -> pd.DataFrame:
    metrics = ALL_METRICS
    left_rows = raw[raw.policy == left]
    right_rows = raw[raw.policy == right]
    merged = left_rows[keys + list(metrics)].merge(
        right_rows[keys + list(metrics)], on=keys, suffixes=("_left", "_right"))
    rows = []
    for metric in metrics:
        values = merged[f"{metric}_left"] - merged[f"{metric}_right"]
        mean, ci = _mean_ci(values)
        rows.append({"left": left, "right": right, "metric": metric,
                     "paired_samples": len(merged), "mean_paired_difference": mean,
                     "ci95": ci, "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _paired_diff_by_replica(raw: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    frames = []
    for replica, group in raw.groupby("replica", sort=False):
        diff = _paired_diff_keyed(group, left, right, ["environment_seed"])
        diff.insert(0, "replica", replica)
        frames.append(diff)
    return pd.concat(frames, ignore_index=True)


def _disaster_counts(raw: pd.DataFrame) -> pd.DataFrame:
    """Per replica x policy: second-level P99 seeds, queue-explosion seeds,
    and the union (disaster) count. All comparisons are per-seed absolute
    markers, independent of the go/no-go ratio thresholds."""
    rows = []
    for (replica, policy), group in raw.groupby(["replica", "policy"], sort=False):
        second_level = int((group.p99_e2e >= SECOND_LEVEL_P99_S).sum())
        queue_explosion = int((group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH).sum())
        disaster = int(((group.p99_e2e >= SECOND_LEVEL_P99_S) |
                        (group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH)).sum())
        rows.append({
            "replica": replica, "policy": policy, "seeds": int(len(group)),
            "second_level_p99_seeds": second_level,
            "queue_explosion_seeds": queue_explosion,
            "disaster_seeds": disaster,
            "worst_p99_s": float(group.p99_e2e.max()),
            "worst_max_queue_depth": float(group.max_queue_depth.max()),
        })
    return pd.DataFrame(rows)


def _goodput_degradation(raw: pd.DataFrame) -> pd.DataFrame:
    """off -> enforce goodput degradation per replica and pooled.

    positive == gate reduced goodput vs off; fraction = (off - enforce)/off.
    """
    rows = []
    for replica, group in raw.groupby("replica", sort=False):
        off = float(group[group.policy == "off"].slo_goodput.mean())
        enf = float(group[group.policy == "enforce"].slo_goodput.mean())
        rows.append({
            "replica": replica,
            "off_goodput_mean": off, "enforce_goodput_mean": enf,
            "goodput_degradation_fraction": (off - enf) / max(off, 1e-12),
            "exceeds_5pct_degradation": bool((off - enf) / max(off, 1e-12) > GOODPUT_DEGRADE_LIMIT),
        })
    off = float(raw[raw.policy == "off"].slo_goodput.mean())
    enf = float(raw[raw.policy == "enforce"].slo_goodput.mean())
    rows.append({
        "replica": "aggregate",
        "off_goodput_mean": off, "enforce_goodput_mean": enf,
        "goodput_degradation_fraction": (off - enf) / max(off, 1e-12),
        "exceeds_5pct_degradation": bool((off - enf) / max(off, 1e-12) > GOODPUT_DEGRADE_LIMIT),
    })
    return pd.DataFrame(rows)


def _go_nogo(raw: pd.DataFrame, pooled: pd.DataFrame,
             disaster: pd.DataFrame) -> dict:
    pooled = pooled.set_index("policy")
    greedy = pooled.loc["greedy"]
    enforce = pooled.loc["enforce"]

    # C1: all 3 replicas free of second-level P99 and queue explosion under enforce.
    enf_disaster = disaster[(disaster.policy == "enforce")]
    replica_explosion_free = {}
    for replica in (1, 2, 3):
        row = enf_disaster[enf_disaster.replica == replica].iloc[0]
        replica_explosion_free[replica] = bool(
            row.second_level_p99_seeds == 0 and row.queue_explosion_seeds == 0)

    checks = {
        "all_replicas_explosion_free": bool(all(replica_explosion_free.values())),
        "max_queue_le_1.5x_greedy": bool(
            enforce.max_queue_depth_mean <= QUEUE_RATIO_LIMIT * greedy.max_queue_depth_mean),
        "p99_le_1.25x_greedy": bool(
            enforce.p99_e2e_mean <= P99_RATIO_LIMIT * greedy.p99_e2e_mean),
        "goodput_gt_greedy": bool(enforce.slo_goodput_mean > greedy.slo_goodput_mean),
        "violation_lt_greedy": bool(enforce.violation_rate_mean < greedy.violation_rate_mean),
        "intervention_rate_lt_15pct": bool(
            enforce.intervention_rate_mean < INTERVENTION_LIMIT),
    }
    checks["GO"] = bool(all(checks.values()))
    checks["per_replica_explosion_free"] = replica_explosion_free
    return checks


def _report(output: Path, raw: pd.DataFrame, per_replica: pd.DataFrame,
            pooled: pd.DataFrame, disaster: pd.DataFrame,
            paired_off: pd.DataFrame, paired_greedy: pd.DataFrame,
            degradation: pd.DataFrame, checks: dict, config_source: dict) -> None:
    pooled = pooled.set_index("policy")
    enf = pooled.loc["enforce"]
    off = pooled.loc["off"]
    greedy = pooled.loc["greedy"]

    verdict_lines = "\n".join(
        f"- `{k} = {v}`" for k, v in checks.items()
        if k not in ("per_replica_explosion_free",))
    verdict_lines += "\n- per-replica explosion-free: " + json.dumps(
        checks["per_replica_explosion_free"])

    # per-replica table (key metrics)
    per_rep_cols = ["replica", "policy", "slo_goodput_mean", "violation_rate_mean",
                    "p99_e2e_mean", "max_queue_depth_mean", "intervention_rate_mean"]
    per_rep_table = _markdown(per_replica[per_rep_cols])

    report = f"""# Global PPO + SLO-normalized backlog safety gate — cross-replica go/no-go

## Verdict

{verdict_lines}

**GO = {checks['GO']}**

## Frozen protocol

- Threshold: `committed_backlog / task_slo >= 1.0` (`max_normalized_backlog = {THRESHOLD}`).
- Fallback: lowest `BatchAwareGreedy` cost among safe candidates (no safe node ->
  full greedy). Existing `QueueLyapunovSafetyFilter`, unmodified.
- Scenario `{SCENARIO}`, arrival rate `{RATE}` tasks/s, warmup 5s / measurement 20s.
- Checkpoints: replica 1/2/3 from `global_ppo_training_horizon_scan` (Static-260 trained).
- 10 fresh environment seeds: `{list(FRESH_SEEDS)}` (absent from every code
  constant / config / output in the repo).

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

## Cross-replica pooled summary (3 replicas x 10 seeds = 30 samples/policy)

{_markdown(pooled.reset_index()[["policy", "slo_goodput_mean", "violation_rate_mean",
    "p95_e2e_mean", "p99_e2e_mean", "mean_queue_depth_mean", "max_queue_depth_mean",
    "intervention_rate_mean", "max_normalized_backlog_mean"]])}

## Per-replica summary

{per_rep_table}

## Disaster / second-level tail counts (per seed, absolute markers)

- second-level P99 = `p99_e2e >= {SECOND_LEVEL_P99_S}s`; queue explosion =
  `max_queue_depth >= {QUEUE_EXPLOSION_DEPTH}`; disaster = either.

{_markdown(disaster)}

## Enforce vs off (paired, per replica + pooled)

{_markdown(paired_off[["replica", "metric", "mean_paired_difference", "ci95"]])}

## Enforce vs greedy (paired, per replica + pooled)

{_markdown(paired_greedy[["replica", "metric", "mean_paired_difference", "ci95"]])}

## Stable-PPO goodput degradation from the gate

Fraction = (off_goodput - enforce_goodput) / off_goodput; positive = gate reduced
goodput. `exceeds_5pct_degradation` flags a >{int(GOODPUT_DEGRADE_LIMIT*100)}% loss.

{_markdown(degradation)}

## Questions

1. **Per-checkpoint x seed full metrics** -> `per_checkpoint_seed_runs.csv`.
2. **Per-replica paired 95% CI** -> `paired_enforce_vs_off_by_replica.csv`,
   `paired_enforce_vs_greedy_by_replica.csv`.
3. **Cross-replica summary** -> `cross_replica_summary.csv`.
4. **Second-level P99 / max queue over-limit / disaster seed count** -> `disaster_counts.csv`
   (also in table above).
5. **Intervention rate** (enforce) = {enf.intervention_rate_mean:.4f} pooled,
   off would-be-dangerous rate = {off.intervention_rate_mean:.4f}.
6. **Enforce differences** vs off (goodput {enf.slo_goodput_mean - off.slo_goodput_mean:+.3f},
   p99 {enf.p99_e2e_mean - off.p99_e2e_mean:+.4f}s) and vs greedy (goodput
   {enf.slo_goodput_mean - greedy.slo_goodput_mean:+.3f}, p99
   {enf.p99_e2e_mean - greedy.p99_e2e_mean:+.4f}s).
7. **Stable-PPO goodput degradation** = {(off.slo_goodput_mean - enf.slo_goodput_mean) / max(off.slo_goodput_mean, 1e-12):.4%}
   (>5% threshold flagged in table above).

## Stop

No PPO retraining, no checkpoint rewrite, no reward/observation/weight/
network-structure/Local-Controller/safety-gate change. Only inference-time
routing interception at a single frozen threshold, evaluated on fresh seeds.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def _smoke_check(base: dict, output: Path) -> dict:
    """Confirm off-mode is bit-identical to a bare GlobalBatchAwarePPOPolicy."""
    cfg, payload = _experiment_config(base, CHECKPOINTS[1])
    cfg, duration = _smoke_config(cfg)
    seed = FRESH_SEEDS[0]
    workload = generate_workload_trace(
        RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(
        cfg, SCENARIO, seed + 200000,
        {"network": [8.0, 16.0], "compute": [8.0, 16.0]})

    bare = GlobalBatchAwarePPOPolicy(
        cfg, checkpoint=CHECKPOINTS[1], deterministic=False,
        sampling_seed=seed + 300000, horizon_s=duration)
    sim_bare = SafeReorderGlobalSimulator(cfg, workload, bare, network, compute)
    result_bare = sim_bare.run(RATE, None, 180.0, SCENARIO)

    wrapped = SafetyFilteredPPOPolicy(
        GlobalBatchAwarePPOPolicy(
            cfg, checkpoint=CHECKPOINTS[1], deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration),
        _greedy_policy().inner,  # TrackedBatchAwareGreedy
        SafetyFilterConfig(mode="off"))
    sim_wrapped = SafeReorderGlobalSimulator(cfg, workload, wrapped, network, compute)
    result_wrapped = sim_wrapped.run(RATE, None, 180.0, SCENARIO)

    bare_actions = [r["chosen_node_index"] for r in bare.records]
    wrapped_actions = [r["chosen_node_index"] for r in wrapped.records]
    identical = bare_actions == wrapped_actions
    summary_match = all(
        result_bare.summary[k] == result_wrapped.summary[k]
        for k in ("slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth"))
    ok = bool(identical and summary_match)
    (output / "smoke_check.json").write_text(json.dumps({
        "replica": 1, "seed": seed, "actions_identical": identical,
        "summary_identical": summary_match, "off_equivalent_to_ppo": ok,
        "n_decisions": len(bare_actions),
    }, indent=2), encoding="utf-8")
    return {"off_equivalent_to_ppo": ok, "n_decisions": len(bare_actions)}


def run(base_config: dict, output_dir: str, smoke: bool = False) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Record the fixed protocol and fresh seeds before any runs.
    config_source = {
        "threshold": THRESHOLD, "fallback": "lowest_batch_aware_greedy_cost_safe_node",
        "scenario": SCENARIO, "arrival_rate": RATE,
        "checkpoints": {str(k): str(v) for k, v in CHECKPOINTS.items()},
        "fresh_environment_seeds": list(FRESH_SEEDS),
        "go_nogo_criteria": {
            "second_level_p99_s": SECOND_LEVEL_P99_S,
            "queue_explosion_depth": QUEUE_EXPLOSION_DEPTH,
            "queue_ratio_limit": QUEUE_RATIO_LIMIT,
            "p99_ratio_limit": P99_RATIO_LIMIT,
            "intervention_limit": INTERVENTION_LIMIT,
            "goodput_degrade_limit": GOODPUT_DEGRADE_LIMIT,
        },
    }
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (dict, list)) else v)
                   for k, v in config_source.items()}]).to_csv(
        output / "experiment_config.csv", index=False)

    if smoke:
        return _smoke_check(base_config, output)

    # Paired block per replica; strictly identical workload/network/compute per
    # seed within a replica.
    blocks = []
    for replica, checkpoint in CHECKPOINTS.items():
        cfg, _ = _experiment_config(base_config, checkpoint)
        cfg, duration = _evaluation_config(cfg)
        block = _run_block(cfg, checkpoint, FRESH_SEEDS, duration, POLICY_SPECS)
        block["replica"] = replica
        block["checkpoint"] = str(checkpoint)
        blocks.append(block)
        print(f"replica {replica} complete ({len(block)} runs)", flush=True)
    raw = pd.concat(blocks, ignore_index=True)
    raw.to_csv(output / "per_checkpoint_seed_runs.csv", index=False)

    per_replica = _per_replica_summary(raw)
    per_replica.to_csv(output / "per_replica_summary.csv", index=False)

    pooled = _pooled_summary(raw)
    pooled.to_csv(output / "cross_replica_summary.csv", index=False)

    disaster = _disaster_counts(raw)
    disaster.to_csv(output / "disaster_counts.csv", index=False)

    paired_off = _paired_diff_by_replica(raw, "enforce", "off")
    paired_off.to_csv(output / "paired_enforce_vs_off_by_replica.csv", index=False)
    paired_greedy = _paired_diff_by_replica(raw, "enforce", "greedy")
    paired_greedy.to_csv(output / "paired_enforce_vs_greedy_by_replica.csv", index=False)

    # pooled paired diffs keyed on (replica, seed)
    pooled_off = _paired_diff_keyed(raw, "enforce", "off", ["replica", "environment_seed"])
    pooled_off.to_csv(output / "paired_enforce_vs_off_pooled.csv", index=False)
    pooled_greedy = _paired_diff_keyed(raw, "enforce", "greedy", ["replica", "environment_seed"])
    pooled_greedy.to_csv(output / "paired_enforce_vs_greedy_pooled.csv", index=False)

    degradation = _goodput_degradation(raw)
    degradation.to_csv(output / "goodput_degradation.csv", index=False)

    checks = _go_nogo(raw, pooled, disaster)
    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict) else v)
                   for k, v in checks.items()}]).to_csv(
        output / "go_nogo_verdict.csv", index=False)

    # append pooled paired diffs as a combined view for the report
    pooled_off["scope"] = "pooled"
    pooled_greedy["scope"] = "pooled"
    paired_off["scope"] = "per_replica"
    paired_greedy["scope"] = "per_replica"
    combined_off = pd.concat([paired_off, pooled_off], ignore_index=True)
    combined_greedy = pd.concat([paired_greedy, pooled_greedy], ignore_index=True)

    _report(output, raw, per_replica, pooled, disaster, combined_off,
            combined_greedy, degradation, checks, config_source)
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
                        default="outputs/global_ppo_safety_filter_replica_validation")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, smoke=args.smoke))


if __name__ == "__main__":
    main()
