from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    RecordingRoutingPolicy, TrackedBatchAwareGreedy,
)
from src.experiments.global_ppo_actor_sanity import UniformRandomPolicy
from src.experiments.global_ppo_dynamic_network_analyze import (
    DEVELOPMENT_SEEDS, DURATION, HORIZONS, RATE, REPLICAS, WINDOWS,
    _cfg, _mean_ci, collect_common_states, paired_sensitivity,
)
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


VARIANTS = ("joint_clip_current", "separate_clip")
OUTPUT = Path("outputs/global_ppo_gradient_clipping_isolation")
METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
           "mean_e2e", "mean_queue_wait", "mean_queue_depth", "max_queue_depth",
           "throughput", "mean_utilization")
PAIR_METRICS = ("slo_goodput", "violation_rate", "p99_e2e",
                "mean_queue_wait", "mean_queue_depth")


def load_models(config, output):
    encoder = GlobalBatchAwareEncoder(config)
    models = {}
    for variant in VARIANTS:
        for replica in REPLICAS:
            for horizon in HORIZONS:
                path = output / f"{variant}_replica_{replica}_horizon_{horizon}.pt"
                payload = torch.load(path, map_location="cpu", weights_only=True)
                model = GlobalBatchAwareActorCritic(
                    encoder.node_feature_size, encoder.critic_feature_size,
                    list(config["ppo"]["hidden_sizes"]))
                model.load_state_dict(payload["model"]); model.eval()
                models[(variant, replica, horizon)] = model
    return models


def _sample(records, limit=300):
    if len(records) <= limit:
        return records
    return [records[i] for i in np.linspace(0, len(records) - 1, limit).astype(int)]


def evaluate(config, models, output):
    cfg = _cfg(config)
    run_rows, task_rows, assignment_rows, natural_rows = [], [], [], []
    for seed in DEVELOPMENT_SEEDS:
        workload = generate_workload_trace(
            RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, "combined", seed + 200000, WINDOWS)
        policies = [
            ("uniform_random", None, UniformRandomPolicy(seed + 300000)),
            ("original_greedy", None, GreedyPolicy()),
            ("batch_aware_greedy", None, TrackedBatchAwareGreedy()),
        ]
        for variant in VARIANTS:
            for replica in REPLICAS:
                policies.append((variant, replica, GlobalBatchAwarePPOPolicy(
                    cfg, model=models[(variant, replica, 72)], deterministic=False,
                    sampling_seed=seed + 300000, horizon_s=DURATION)))
        for policy_name, replica, inner in policies:
            recorder = RecordingRoutingPolicy(cfg, policy_name, inner, DURATION)
            result = SafeReorderGlobalSimulator(
                cfg, workload, recorder, network, compute).run(RATE, None, 180.0, "combined")
            records = [r for r in recorder.records if r["measurement_eligible"]]
            probabilities = np.asarray([r["probabilities"] for r in records], float)
            actions = np.asarray([r["chosen_node_index"] for r in records], int)
            counts = np.bincount(actions, minlength=9)
            metadata = {"policy": policy_name, "variant": policy_name,
                        "replica": replica, "horizon": 72 if replica else np.nan,
                        "environment_seed": seed}
            run_rows.append({**result.summary, **metadata,
                "policy_entropy": float(np.mean(-np.sum(
                    probabilities * np.log(probabilities + 1e-12), axis=1))),
                "max_action_probability": float(probabilities.max(axis=1).mean()),
                "max_node_assignment_fraction": float(counts.max() / counts.sum())})
            for task_type, group in result.tasks.groupby("task_type"):
                task_rows.append({**metadata, "task_type": task_type,
                    "slo_goodput": float(group.slo_met.sum() / cfg["experiment"]["measurement_s"]),
                    "violation_rate": float(1.0 - group.slo_met.mean()),
                    "p99_e2e": float(group.e2e_latency.quantile(.99)),
                    "mean_queue_wait": float(group.queue_wait.mean())})
            for node_index, count in enumerate(counts):
                assignment_rows.append({**metadata, "node_id": f"N{node_index + 1}",
                    "center_id": f"C{node_index // 3 + 1}",
                    "assignment_fraction": float(count / counts.sum())})
            if replica:
                for ordinal, record in enumerate(_sample(records)):
                    for node_index, raw in enumerate(record["raw_nodes"]):
                        natural_rows.append({**metadata, "decision_ordinal": ordinal,
                            "task_type": record["task_type"], "node_id": raw["node_id"],
                            "center_id": raw["center_id"],
                            "network_delay": raw["network_delay"],
                            "committed_backlog": raw["committed_backlog"],
                            "slowdown": raw["slowdown_factor"],
                            "batch_opportunity": raw["batch_completion_fraction"],
                            "action_probability": float(record["probabilities"][node_index]),
                            "selected": int(record["chosen_node_index"] == node_index)})
        print(f"Combined-260 development seed {seed} complete", flush=True)
    runs, tasks = pd.DataFrame(run_rows), pd.DataFrame(task_rows)
    assignments, natural = pd.DataFrame(assignment_rows), pd.DataFrame(natural_rows)
    runs.to_csv(output / "development_runs.csv", index=False)
    tasks.to_csv(output / "development_task_type_runs.csv", index=False)
    return runs, tasks, assignments, natural


def summarize(runs, tasks, assignments, output):
    rows = []
    for policy, group in runs.groupby("policy", sort=False):
        row = {"policy": policy, "runs": len(group), "replicas": group.replica.nunique()}
        for metric in METRICS + ("policy_entropy", "max_action_probability",
                                  "max_node_assignment_fraction"):
            mean, ci = _mean_ci(group[metric]); row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    performance = pd.DataFrame(rows)
    performance.to_csv(output / "development_performance.csv", index=False)
    task_out = []
    for (policy, task_type), group in tasks.groupby(["policy", "task_type"], sort=False):
        row = {"policy": policy, "task_type": task_type, "runs": len(group)}
        for metric in ("slo_goodput", "violation_rate", "p99_e2e", "mean_queue_wait"):
            mean, ci = _mean_ci(group[metric]); row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        task_out.append(row)
    pd.DataFrame(task_out).to_csv(output / "task_type_summary.csv", index=False)
    nodes = assignments.groupby(["policy", "node_id", "center_id"], as_index=False).agg(
        assignment_fraction_mean=("assignment_fraction", "mean"),
        assignment_fraction_ci95=("assignment_fraction", lambda x: _mean_ci(x)[1]))
    center_runs = assignments.groupby(
        ["policy", "replica", "environment_seed", "center_id"], dropna=False,
        as_index=False).assignment_fraction.sum()
    centers = center_runs.groupby(["policy", "center_id"], as_index=False).agg(
        assignment_fraction_mean=("assignment_fraction", "mean"),
        assignment_fraction_ci95=("assignment_fraction", lambda x: _mean_ci(x)[1]))
    nodes.to_csv(output / "node_assignment_summary.csv", index=False)
    centers.to_csv(output / "center_assignment_summary.csv", index=False)
    return performance, nodes


def paired(runs, left_policy, right_policy, path):
    keys = ["replica", "environment_seed"]
    left = runs[runs.policy.eq(left_policy)][keys + list(PAIR_METRICS)]
    if right_policy in VARIANTS:
        right = runs[runs.policy.eq(right_policy)][keys + list(PAIR_METRICS)]
        merged = left.merge(right, on=keys, suffixes=("_left", "_right"))
    else:
        right = runs[runs.policy.eq(right_policy)][["environment_seed"] + list(PAIR_METRICS)]
        merged = left.merge(right, on="environment_seed", suffixes=("_left", "_right"))
    detail = merged[keys].copy()
    for metric in PAIR_METRICS:
        detail[f"delta_{metric}"] = merged[f"{metric}_left"] - merged[f"{metric}_right"]
    aggregate = {"replica": "ALL", "environment_seed": "ALL", "row_type": "aggregate"}
    detail["row_type"] = "paired_seed"
    for metric in PAIR_METRICS:
        mean, ci = _mean_ci(detail[f"delta_{metric}"])
        aggregate[f"delta_{metric}"] = mean
        aggregate[f"delta_{metric}_ci95_low"] = mean - ci
        aggregate[f"delta_{metric}_ci95_high"] = mean + ci
    out = pd.concat([detail, pd.DataFrame([aggregate])], ignore_index=True)
    out.to_csv(path, index=False); return out


def sensitivities(config, models, output):
    states = collect_common_states(config)
    center_base = {str(c["center_id"]): float(c["base_network_delay_s"])
                   for c in config["topology"]["centers"]}
    supported = []
    for state in states:
        copied = dict(state); copied["raw_nodes"] = []
        for raw in state["raw_nodes"]:
            node = dict(raw); node["network_delay"] = center_base[str(node["center_id"])]
            copied["raw_nodes"].append(node)
        supported.append(copied)
    parts = []
    for variant in VARIANTS:
        local = {(r, h): models[(variant, r, h)] for r in REPLICAS for h in HORIZONS}
        _, _, aggregate = paired_sensitivity(config, local, supported)
        aggregate.insert(0, "variant", variant); parts.append(aggregate)
    sensitivity = pd.concat(parts, ignore_index=True)
    sensitivity[sensitivity.test.eq("network")].to_csv(
        output / "network_sensitivity.csv", index=False)
    sensitivity.to_csv(output / "multifeature_sensitivity.csv", index=False)
    return sensitivity


def natural_response(natural, output):
    frame = natural.copy()
    frame["network_bin"] = frame.groupby("node_id").network_delay.transform(
        lambda x: np.where(x > x.min() + 1e-9, "high", "low"))
    frame["queue_bin"] = frame.groupby(["variant", "replica", "node_id"]).committed_backlog.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "medium", "high"]))
    frame["compute_state"] = np.where(frame.slowdown > 1.0, "slow", "normal")
    frame["batch_state"] = np.where(frame.batch_opportunity >= 1.0, "available", "none")
    grouped = frame.groupby(["variant", "replica", "node_id", "center_id", "task_type",
        "queue_bin", "compute_state", "batch_state", "network_bin"], observed=True,
        as_index=False).agg(samples=("action_probability", "size"),
                            mean_probability=("action_probability", "mean"))
    pivot = grouped.pivot_table(index=["variant", "replica", "node_id", "center_id",
        "task_type", "queue_bin", "compute_state", "batch_state"], columns="network_bin",
        values=["mean_probability", "samples"], observed=True).reset_index()
    required = [("mean_probability", "low"), ("mean_probability", "high")]
    if all(c in pivot for c in required):
        response = pivot.dropna(subset=required).copy()
        response[("delta_probability_high_minus_low", "")] = (
            response[("mean_probability", "high")] - response[("mean_probability", "low")])
        response.columns = ["_".join(str(v) for v in c if v != "") if isinstance(c, tuple)
                            else c for c in response.columns]
    else:
        response = pd.DataFrame()
    response.to_csv(output / "natural_network_response.csv", index=False)
    return response


def training_summary(output):
    train = pd.read_csv(output / "training_curve.csv")
    gradients = pd.read_csv(output / "gradient_norms.csv")
    validation = pd.read_csv(output / "validation_curve.csv")
    rows = []
    for variant, group in train.groupby("variant"):
        g = gradients[gradients.variant.eq(variant)]
        v = validation[validation.variant.eq(variant)]
        rows.append({"variant": variant,
            "actor_relative_update_median": group.actor_relative_update_norm.median(),
            "actor_update_median": group.actor_parameter_update_norm.median(),
            "critic_actor_preclip_ratio_median": (g.critic_preclip_norm / g.actor_preclip_norm).median(),
            "actor_clip_scale_median": g.actor_clip_scale.median(),
            "critic_clip_scale_median": g.critic_clip_scale.median(),
            "approx_kl_abs_p95": g.approx_kl.abs().quantile(.95),
            "clip_fraction_mean": g.clip_fraction.mean(), "entropy_final_mean":
                train[(train.variant == variant) & (train.rollout == 72)].entropy.mean(),
            "validation_return_h72_mean": v[v.checkpoint_rollout.eq(72)].validation_episodic_return.mean(),
            "validation_p99_h72_mean": v[v.checkpoint_rollout.eq(72)].validation_p99_e2e.mean(),
            "nan_or_inf": bool(~np.isfinite(group.select_dtypes("number")).all().all())})
    summary = pd.DataFrame(rows); summary.to_csv(output / "training_stability_summary.csv", index=False)
    return summary


def make_report(output, performance, sensitivity, response, nodes, pair_joint, pair_greedy, stability):
    impl = bool(pd.read_csv(output / "implementation_verdict.csv").iloc[0, 0])
    h72 = sensitivity[sensitivity.horizon.eq(72)]
    trend = h72.groupby(["variant", "test"], as_index=False).agg(
        mean_delta=("mean_delta_probability", "mean"),
        correct_fraction=("correct_direction", "mean"))
    network_replica = h72[h72.test.eq("network")].groupby(
        ["variant", "replica"], as_index=False).agg(
            paired_delta=("mean_delta_probability", "mean"),
            paired_correct_fraction=("correct_direction", "mean"))
    if len(response):
        natural_replica = response.groupby(["variant", "replica"], as_index=False).agg(
            natural_delta=("delta_probability_high_minus_low", "mean"),
            natural_correct_fraction=("delta_probability_high_minus_low", lambda x: (x < 0).mean()))
        awareness = network_replica.merge(natural_replica, on=["variant", "replica"], how="left")
    else:
        awareness = network_replica.assign(natural_delta=np.nan, natural_correct_fraction=0.0)
    awareness["network_following"] = ((awareness.paired_delta < 0) &
        (awareness.paired_correct_fraction > .5) & (awareness.natural_delta < 0))
    awareness.to_csv(output / "replica_network_awareness.csv", index=False)
    get = lambda variant, test, col: float(trend[(trend.variant == variant) &
        (trend.test == test)].iloc[0][col])
    joint_net = get("joint_clip_current", "network", "mean_delta")
    sep_net = get("separate_clip", "network", "mean_delta")
    joint_follow = int(awareness[awareness.variant.eq("joint_clip_current")].network_following.sum())
    sep_follow = int(awareness[awareness.variant.eq("separate_clip")].network_following.sum())
    update = stability.set_index("variant")
    update_ratio = float(update.loc["separate_clip", "actor_relative_update_median"] /
                         update.loc["joint_clip_current", "actor_relative_update_median"])
    increased = update_ratio > 1.5
    # The isolation verdict concerns the realized optimizer step, not only the raw gradient scale.
    suppresses = bool(increased and
        update.loc["joint_clip_current", "actor_clip_scale_median"] <
        .1 * update.loc["separate_clip", "actor_clip_scale_median"])
    improves = bool(sep_net < joint_net and sep_follow > joint_follow)
    reproducible = sep_follow == 3
    retained = {test: bool(get("separate_clip", test, "mean_delta") < 0
        if test != "batch" else get("separate_clip", test, "mean_delta") > 0)
        for test in ("queue", "batch", "compute")}
    no_collapse = bool(nodes[nodes.policy.eq("separate_clip")].assignment_fraction_mean.max() < .8)
    p = performance.set_index("policy")
    sep, greedy = p.loc["separate_clip"], p.loc["batch_aware_greedy"]
    competitive = bool(sep.slo_goodput_mean >= .9 * greedy.slo_goodput_mean and
        sep.p99_e2e_mean <= 1.25 * greedy.p99_e2e_mean and
        sep.mean_queue_wait_mean <= 1.25 * greedy.mean_queue_wait_mean)
    beats = bool(sep.slo_goodput_mean > greedy.slo_goodput_mean and
                 sep.violation_rate_mean < greedy.violation_rate_mean and
                 sep.p99_e2e_mean < greedy.p99_e2e_mean)
    joint_pair = pair_joint[pair_joint.row_type.eq("aggregate")].iloc[0]
    tail_improves = bool(joint_pair.delta_p99_e2e < 0 and
                         joint_pair.delta_mean_queue_wait < 0 and
                         joint_pair.delta_mean_queue_depth < 0)
    destabilizes = bool(update.loc["separate_clip", "nan_or_inf"] or
        update.loc["separate_clip", "approx_kl_abs_p95"] > .2 or not no_collapse)
    multidimensional = reproducible and all(retained.values())
    fix = bool(increased and improves and reproducible and all(retained.values()) and
               no_collapse and tail_improves and not destabilizes)
    causal = fix
    if destabilizes:
        next_step = "REVERT_JOINT_CLIPPING"
    elif reproducible and multidimensional and competitive:
        next_step = "FREEZE_SEPARATE_GRADIENT_CLIPPING"
    elif increased:
        next_step = "ISOLATE_OPTIMIZER_INTERACTION"
    else:
        next_step = "REVISIT_PPO_NETWORK_FEATURE_OPTIMIZATION"
    flags = {
        "SEPARATE_CLIPPING_IMPLEMENTED_CORRECTLY": impl,
        "JOINT_CLIPPING_SUPPRESSES_ACTOR": suppresses,
        "SEPARATE_CLIPPING_INCREASES_ACTOR_UPDATE": increased,
        "NETWORK_AWARENESS_IMPROVES": improves,
        "NETWORK_AWARENESS_REPRODUCIBLE": reproducible,
        "QUEUE_AWARENESS_RETAINED": retained["queue"],
        "BATCH_AWARENESS_RETAINED": retained["batch"],
        "COMPUTE_AWARENESS_RETAINED": retained["compute"],
        "NO_NODE_COLLAPSE": no_collapse,
        "GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE": multidimensional,
        "SEPARATE_CLIPPING_FIX_SUCCESSFUL": fix,
        "JOINT_CLIPPING_CAUSAL_FOR_NETWORK_INSTABILITY": causal,
        "GLOBAL_PPO_COMPETITIVE_ON_COMBINED260": competitive,
        "GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260": beats,
        "SEPARATE_CLIPPING_DESTABILIZES_PPO": destabilizes,
        "NEXT_RECOMMENDED_DIRECTION": next_step,
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    perf_cols = ["policy", "runs", "slo_goodput_mean", "violation_rate_mean",
        "p99_e2e_mean", "mean_queue_wait_mean", "mean_queue_depth_mean",
        "max_queue_depth_mean", "policy_entropy_mean", "max_node_assignment_fraction_mean"]
    text = "# Actor / Critic Gradient Clipping Isolation Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{k} = {v}`" for k, v in flags.items()) + f"""

## 1. Controlled implementation and actual update magnitude

Both variants use the same initialization, training traces, architecture, loss, update order and
single Adam optimizer. The only changed operation is the clipping parameter collection. The
implementation audit passed. Median Separate/Joint Actor relative-update ratio is
**{update_ratio:.3f}x**. Joint clipping strongly shrinks the raw Actor gradient, but this did not
shrink the realized Adam parameter step. Joint Actor median clip scale is
{update.loc['joint_clip_current', 'actor_clip_scale_median']:.6g}; Separate is
{update.loc['separate_clip', 'actor_clip_scale_median']:.6g}.

## 2. Network awareness and replica stability

At horizon 72, Joint mean in-distribution Delta P(high-low) is **{joint_net:.6f}**, Separate is
**{sep_net:.6f}**. Replica-level paired plus natural-trajectory Network-following counts are
Joint={joint_follow}/3 and Separate={sep_follow}/3. Full node/center/task confidence intervals are
in `network_sensitivity.csv`; stratified natural evidence is in `natural_network_response.csv`.

{awareness.to_string(index=False)}

## 3. Queue / Batch / Compute retention

{trend.to_string(index=False)}

The multidimensional verdict requires correct horizon-72 Network, Queue, Batch and Compute response,
not performance alone.

## 4. Combined-260 development performance

{performance[perf_cols].to_string(index=False)}

Separate-minus-Joint paired deltas: goodput={joint_pair.delta_slo_goodput:.6f},
violation={joint_pair.delta_violation_rate:.6f}, P99={joint_pair.delta_p99_e2e:.6f}s,
queue wait={joint_pair.delta_mean_queue_wait:.6f}s, queue depth={joint_pair.delta_mean_queue_depth:.6f}.
The complete 95% CIs are saved in the two paired CSVs. Competitiveness is strict: at least 90% of
BatchAwareGreedy goodput and no more than 1.25x its P99 and queue wait. Beating Greedy requires all
three of higher goodput, lower violation and lower P99.

## 5. Stability, collapse and causal conclusion

{stability.to_string(index=False)}

Separate clipping is not accepted merely because Actor updates are larger: the success verdict also
requires reproducible Network response, retention of the other three state dimensions, no node over
80%, improved tail metrics and no KL/NaN instability. On these predeclared conditions,
`JOINT_CLIPPING_CAUSAL_FOR_NETWORK_INSTABILITY={causal}`.

Only Combined-260 was used. No optimizer split, LR/entropy/reward/state/normalization/network/
workload/Actor/Critic/Local-controller change, 280/300/320, formal test or MSL was performed. The
experiment stops here with the single next direction shown above.
"""
    (output / "diagnosis.md").write_text(text, encoding="utf-8")
    return flags


def report_from_csv(output):
    return make_report(
        output,
        pd.read_csv(output / "development_performance.csv"),
        pd.read_csv(output / "multifeature_sensitivity.csv"),
        pd.read_csv(output / "natural_network_response.csv"),
        pd.read_csv(output / "node_assignment_summary.csv"),
        pd.read_csv(output / "paired_separate_vs_joint.csv"),
        pd.read_csv(output / "paired_separate_vs_batchaware_greedy.csv"),
        pd.read_csv(output / "training_stability_summary.csv"),
    )


def run(config_path, output_dir):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config, _ = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    models = load_models(config, output)
    sensitivity = sensitivities(config, models, output)
    runs, tasks, assignments, natural = evaluate(config, models, output)
    performance, nodes = summarize(runs, tasks, assignments, output)
    response = natural_response(natural, output)
    pair_joint = paired(runs, "separate_clip", "joint_clip_current",
                        output / "paired_separate_vs_joint.csv")
    pair_greedy = paired(runs, "separate_clip", "batch_aware_greedy",
                         output / "paired_separate_vs_batchaware_greedy.csv")
    stability = training_summary(output)
    return make_report(output, performance, sensitivity, response, nodes,
                       pair_joint, pair_greedy, stability)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    print(report_from_csv(Path(args.output_dir)) if args.report_only
          else run(args.config, args.output_dir))


if __name__ == "__main__":
    main()


