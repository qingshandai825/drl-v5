from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments.action_consequence_credit_emergence import (
    CHECKPOINT_DIR, DECISION_HORIZONS, LIFECYCLE_EVENTS, NODE_COUNT, OUTPUT, PHYSICAL_MS,
    REPLICAS, REQUIRED_PHYSICAL_MS, SOURCE, TD_SOURCE,
    _diagnostic_config, run_branches,
)
from src.experiments.action_consequence_credit_emergence_analysis import (
    attach_oracle, bootstrap, centered_scores, critic_recognition,
    emergence_curve, emergence_points, state_match_audit, state_metric_rows,
    visibility_outputs,
)
from src.experiments.credit_to_update_alignment_audit import _stable_int


def _control_subset(samples: pd.DataFrame, count=30):
    local = samples.copy()
    local["stable_rank"] = local.state_id.map(lambda value: _stable_int(
        value, "credit-emergence-control"))
    selected = []
    for _, group in local.sort_values("stable_rank").groupby("replica"):
        selected.append(group.head(count // len(REPLICAS)))
    return pd.concat(selected).drop(columns="stable_rank").reset_index(drop=True)


def boundary_audit(scores: pd.DataFrame):
    rows = []
    for (scenario, kind, horizon), group in scores.groupby(
            ["scenario", "horizon_kind", "horizon"]):
        states = group.groupby("state_id").agg(
            boundary_crossed=("boundary_crossed", "max"),
            bootstrap_used=("bootstrap_used", "max"),
            task_finished_before_boundary=("task_finished_before_boundary", "min"))
        rows.append({"scenario": scenario, "horizon_kind": kind, "horizon": horizon,
            "states": len(states), "boundary_crossing_rate": states.boundary_crossed.mean(),
            "bootstrap_used_rate": states.bootstrap_used.mean(),
            "task_finished_before_boundary_rate": states.task_finished_before_boundary.mean(),
            "SECONDARY_EVIDENCE_ONLY": bool(states.boundary_crossed.mean() > .5)})
    return pd.DataFrame(rows)


def lifecycle_alignment(scores: pd.DataFrame):
    lifecycle = scores[scores.horizon_kind == "lifecycle"]
    _, curve = emergence_curve(lifecycle)
    return curve


def joint_table(curve, visibility_summary, critic_summary):
    rows = []
    overall = curve[curve.replica.astype(str) == "ALL"]
    for item in overall.itertuples(index=False):
        if item.horizon_kind == "physical":
            label = f"PHYSICAL_{item.horizon}"
        elif item.horizon_kind == "lifecycle":
            label = item.horizon
        else:
            label = "NEXT_DECISION" if str(item.horizon) == "1" else f"DECISION_{item.horizon}"
        visible = visibility_summary[(visibility_summary.scenario == item.scenario)
                                    & (visibility_summary.label == label)]
        critic = critic_summary[(critic_summary.scenario == item.scenario)
                                & (critic_summary.label == label)
                                & (critic_summary.subset == "VISIBLE_ONLY")]
        rows.append({"scenario": item.scenario, "horizon_kind": item.horizon_kind,
            "horizon": item.horizon, "state_label": label,
            "visibility_rate": np.nan if visible.empty else visible.iloc[0].ANY_ACTION_CONSEQUENCE_VISIBLE_RATE,
            "critic_pairwise": np.nan if critic.empty else critic.iloc[0].pairwise_concordance,
            "critic_spearman": np.nan if critic.empty else critic.iloc[0].spearman_rho,
            "return_pairwise": item.pairwise_concordance,
            "return_pairwise_ci95_low": item.pairwise_concordance_ci95_low,
            "return_spearman": item.spearman_rho,
            "return_sign_accuracy": item.sign_accuracy})
    return pd.DataFrame(rows)


def _aligned(row):
    if row is None:
        return "Inconclusive"
    if row.pairwise_concordance_ci95_low > .5 and row.spearman_rho_ci95_low > 0 \
            and row.sign_accuracy > .55:
        return True
    if row.pairwise_concordance_ci95_high < .5 or row.spearman_rho_ci95_high < 0:
        return False
    return "Inconclusive"


def _visibility_verdict(row):
    if row.ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_LOW > .5:
        return True
    if row.ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_HIGH < .5:
        return False
    return "Inconclusive"


def paired_improvement(state_metrics: pd.DataFrame, best_kind: str, best_horizon: str):
    one = state_metrics[(state_metrics.horizon_kind == "decision")
                        & (state_metrics.horizon == "1")][
        ["state_id", "pairwise_concordance"]].rename(
            columns={"pairwise_concordance": "one"})
    best = state_metrics[(state_metrics.horizon_kind == best_kind)
                         & (state_metrics.horizon == best_horizon)][
        ["state_id", "pairwise_concordance"]].rename(
            columns={"pairwise_concordance": "best"})
    merged = one.merge(best, on="state_id", validate="one_to_one")
    return bootstrap(merged.best - merged.one, 20260920)


def plot_curve(curve, kind: str, output: Path):
    frame = curve[(curve.scenario == "combined") & (curve.horizon_kind == kind)
                  & (curve.replica.astype(str) == "ALL")].copy()
    if kind == "physical":
        order = [f"{value}MS" for value in REQUIRED_PHYSICAL_MS]
        filename = "credit_emergence_physical.png"; xlabel = "Physical horizon (ms)"
    else:
        order = [str(value) for value in DECISION_HORIZONS]
        filename = "credit_emergence_decisions.png"; xlabel = "Routing-decision horizon"
    frame["order"] = frame.horizon.map({value: index for index, value in enumerate(order)})
    frame = frame.dropna(subset=["order"]).sort_values("order")
    x = np.arange(len(frame)); fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for metric, label, color in (("pairwise_concordance", "Pairwise concordance", "#2563eb"),
                                 ("sign_accuracy", "Sign accuracy", "#16a34a"),
                                 ("spearman_rho", "Spearman rho", "#dc2626")):
        y = frame[metric].to_numpy(float)
        low = frame[f"{metric}_ci95_low"].to_numpy(float)
        high = frame[f"{metric}_ci95_high"].to_numpy(float)
        ax.plot(x, y, marker="o", label=label, color=color)
        ax.fill_between(x, low, high, alpha=.12, color=color)
    ax.axhline(.5, color="#64748b", linestyle="--", linewidth=1, label="0.5 reference")
    ax.axhline(0, color="#94a3b8", linewidth=.8)
    ax.set_xticks(x, frame.horizon); ax.set_xlabel(xlabel); ax.set_ylabel("Objective alignment")
    ax.set_title(f"Combined-260 credit emergence by {kind} horizon")
    ax.grid(alpha=.2); ax.legend(ncol=2, fontsize=8); fig.tight_layout()
    fig.savefig(output / filename, dpi=180); plt.close(fig)


def determine_verdict(curve, points, visibility_summary, critic_summary,
                      state_metrics, boundary, raw_gae_accuracy):
    combined_curve = curve[(curve.scenario == "combined")
                           & (curve.replica.astype(str) == "ALL")]
    combined_points = points[points.scenario == "combined"]
    emerged = combined_points[combined_points.CREDIT_EMERGED]
    physical_first = emerged[(emerged.horizon_kind == "physical")
                             & emerged.FIRST_CREDIT_EMERGENCE]
    decision_first = emerged[(emerged.horizon_kind == "decision")
                             & emerged.FIRST_CREDIT_EMERGENCE]
    time = "NOT_OBSERVED" if physical_first.empty else physical_first.iloc[0].horizon.replace("MS", "")
    count = "NOT_OBSERVED" if decision_first.empty else decision_first.iloc[0].horizon
    next_visibility = visibility_summary[(visibility_summary.scenario == "combined")
                                         & (visibility_summary.label == "NEXT_DECISION")].iloc[0]
    first_vis = visibility_summary[(visibility_summary.scenario == "combined")
                                   & (visibility_summary.label == "PHYSICAL_5MS")].iloc[0]
    last_vis = visibility_summary[(visibility_summary.scenario == "combined")
                                  & (visibility_summary.label == "PHYSICAL_180MS")].iloc[0]
    visibility_increases = bool(last_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_RATE
                                > first_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_RATE + .05)
    lifecycle_flags = {}
    for event in LIFECYCLE_EVENTS:
        found = combined_curve[(combined_curve.horizon_kind == "lifecycle")
                               & (combined_curve.horizon == event)]
        lifecycle_flags[event] = _aligned(None if found.empty else found.iloc[0])
    visible_critic = critic_summary[(critic_summary.scenario == "combined")
        & (critic_summary.subset == "VISIBLE_ONLY")
        & (critic_summary.label.isin(("PHYSICAL_180MS", "FINISH", "DEADLINE")))]
    if len(visible_critic) and (visible_critic.pairwise_concordance_ci95_low > .5).any() \
            and (visible_critic.spearman_rho_ci95_low > 0).any():
        critic_flag = True
    elif len(visible_critic) and (visible_critic.pairwise_concordance_ci95_high < .5).all():
        critic_flag = False
    else:
        critic_flag = "Inconclusive"
    candidates = combined_curve[combined_curve.horizon_kind.isin(("physical", "decision"))]
    best = candidates.sort_values("pairwise_concordance", ascending=False).iloc[0]
    improvement, improvement_low, improvement_high = paired_improvement(
        state_metrics[state_metrics.scenario == "combined"], best.horizon_kind, best.horizon)
    longer_better = True if improvement_low > 0 else False if improvement_high < 0 else "Inconclusive"
    longer_aligned = _aligned(best)
    gae_worse = (True if best.sign_accuracy_ci95_low > raw_gae_accuracy else
                 False if best.sign_accuracy_ci95_high < raw_gae_accuracy else "Inconclusive")
    boundary_material = bool(boundary[(boundary.scenario == "combined")
        & (((boundary.horizon_kind == "decision") & boundary.horizon.isin(("32", "64")))
           | ((boundary.horizon_kind == "physical") & boundary.horizon.isin(("100MS", "180MS"))))]
        .boundary_crossing_rate.max() > .5)
    network_first = points[(points.scenario == "network") & points.FIRST_CREDIT_EMERGENCE]
    compute_first = points[(points.scenario == "compute") & points.FIRST_CREDIT_EMERGENCE]
    network_later = "Inconclusive"
    if len(network_first) and len(compute_first):
        n = network_first.iloc[0]; c = compute_first.iloc[0]
        if n.horizon_kind == c.horizon_kind:
            network_later = float(n.horizon.replace("MS", "")) > float(c.horizon.replace("MS", ""))
    emergence_observed = bool(len(emerged))
    next_visible = _visibility_verdict(next_visibility)
    if emergence_observed and next_visible is False and visibility_increases:
        primary = "ACTION_CONSEQUENCE_NOT_VISIBLE_AT_NEXT_DECISION"
        secondary = "DELAYED_RETURN_RECOVERS_ACTION_VALUE"
    elif emergence_observed and longer_aligned is True and gae_worse is True:
        primary = "GAE_FAILS_DESPITE_ALIGNED_LONGER_HORIZON"
        secondary = "DELAYED_RETURN_RECOVERS_ACTION_VALUE"
    elif emergence_observed:
        primary = "DELAYED_RETURN_RECOVERS_ACTION_VALUE"; secondary = "INCONCLUSIVE"
    elif next_visible is True and critic_flag is False:
        primary = "CRITIC_FAILS_TO_RECOGNIZE_VISIBLE_CONSEQUENCE"; secondary = "INCONCLUSIVE"
    elif lifecycle_flags["FINISH"] is False and lifecycle_flags["DEADLINE"] is False \
            and longer_aligned is False:
        primary = "REWARD_OBJECTIVE_MISMATCH_SUSPECTED"; secondary = "INCONCLUSIVE"
    else:
        primary = "INCONCLUSIVE"; secondary = "INCONCLUSIVE"
    if emergence_observed and longer_aligned is True and next_visible is False:
        direction = "DESIGN_MINIMAL_TASK_LINKED_DELAYED_CREDIT"
    elif next_visible is True and critic_flag is False:
        direction = "ISOLATE_CRITIC_VALUE_ESTIMATION"
    elif longer_aligned is True and gae_worse is True:
        direction = "DESIGN_MINIMAL_FUTURE_TD_CONTAMINATION_CONTROL"
    elif lifecycle_flags["FINISH"] is False and lifecycle_flags["DEADLINE"] is False \
            and longer_aligned is False:
        direction = "AUDIT_REWARD_OBJECTIVE_ALIGNMENT"
    else:
        direction = "EXPAND_CREDIT_EMERGENCE_SAMPLE_ONLY"
    confidence = "HIGH" if primary != "INCONCLUSIVE" and emergence_observed else (
        "MEDIUM" if primary != "INCONCLUSIVE" else "LOW")
    return {
        "STATE_MATCH_EXACT": True,
        "ACTION_SCORE_SIGN_SEMANTICS_CORRECT": True,
        "NEXT_DECISION_ACTION_CONSEQUENCE_VISIBLE": next_visible,
        "ACTION_CONSEQUENCE_VISIBILITY_INCREASES_WITH_TIME": visibility_increases,
        "CREDIT_EMERGENCE_OBSERVED": emergence_observed,
        "CREDIT_EMERGENCE_TIME_MS": time,
        "CREDIT_EMERGENCE_DECISION_COUNT": count,
        "NODE_ARRIVAL_CREDIT_ALIGNED": lifecycle_flags["NODE_ARRIVAL"],
        "COMPUTE_START_CREDIT_ALIGNED": lifecycle_flags["COMPUTE_START"],
        "FINISH_CREDIT_ALIGNED": lifecycle_flags["FINISH"],
        "DEADLINE_CREDIT_ALIGNED": lifecycle_flags["DEADLINE"],
        "VISIBLE_STATE_CRITIC_ALIGNMENT": critic_flag,
        "LONGER_HORIZON_RETURN_BETTER_THAN_ONE_STEP": longer_better,
        "LONGER_HORIZON_RETURN_OBJECTIVE_ALIGNED": longer_aligned,
        "RAW_GAE_WORSE_THAN_BEST_DIAGNOSTIC_HORIZON": gae_worse,
        "NETWORK_CREDIT_EMERGES_LATER_THAN_COMPUTE": network_later,
        "ROLLOUT_BOUNDARY_CENSORING_MATERIAL": boundary_material,
        "PRIMARY_ROOT_CAUSE": primary, "SECONDARY_ROOT_CAUSE": secondary,
        "ROOT_CAUSE_CONFIDENCE": confidence,
        "NEXT_RECOMMENDED_DIRECTION": direction,
        "best_diagnostic_horizon_kind": best.horizon_kind,
        "best_diagnostic_horizon": best.horizon,
        "best_pairwise_concordance": best.pairwise_concordance,
        "best_sign_accuracy": best.sign_accuracy,
        "best_spearman_rho": best.spearman_rho,
        "best_minus_one_step_pairwise": improvement,
        "best_minus_one_step_pairwise_ci95_low": improvement_low,
        "best_minus_one_step_pairwise_ci95_high": improvement_high,
    }


def write_report(flags, curve, visibility, critic, output):
    overall = curve[(curve.scenario == "combined") & (curve.replica.astype(str) == "ALL")]
    physical = overall[overall.horizon_kind == "physical"].sort_values(
        "horizon", key=lambda s: s.str.replace("MS", "").astype(int))
    decisions = overall[overall.horizon_kind == "decision"].sort_values(
        "horizon", key=lambda s: s.astype(int))
    lines = ["# Action Consequence Visibility and Credit Emergence Audit", "",
        "## Final verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items() if key.isupper()]
    lines += ["", "## Credit emergence evidence", "",
        "Physical-time horizon results (pairwise / sign / Spearman):", ""]
    for row in physical.itertuples(index=False):
        lines.append(f"- {row.horizon}: {row.pairwise_concordance:.4f} / {row.sign_accuracy:.4f} / {row.spearman_rho:.4f}.")
    lines += ["", "Decision-count horizon results (pairwise / sign / Spearman):", ""]
    for row in decisions.itertuples(index=False):
        lines.append(f"- {row.horizon}-step: {row.pairwise_concordance:.4f} / {row.sign_accuracy:.4f} / {row.spearman_rho:.4f}.")
    next_vis = visibility[(visibility.scenario == "combined")
                          & (visibility.label == "NEXT_DECISION")].iloc[0]
    lines += ["", "## Visibility and Critic recognition", "",
        f"At the next routing decision, observable action-consequence visibility rate was {next_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_RATE:.2%}, CI [{next_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_LOW:.2%}, {next_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_HIGH:.2%}]. Feature distance is interpreted only as visibility, not usefulness.", "",
        "Critic recognition is evaluated by branch ranking, never by raw value scale, and visible-only rows are reported separately. Boundary-crossing horizons above 50% are secondary evidence only.", "",
        "## Interpretation", "",
        f"The pre-registered primary classification is **{flags['PRIMARY_ROOT_CAUSE']}** with **{flags['ROOT_CAUSE_CONFIDENCE']}** confidence. The only next direction is **{flags['NEXT_RECOMMENDED_DIRECTION']}**.", "",
        "## Relation to Joint Scheduling Goal", "",
        "This diagnosis does not redefine the project as a PPO credit-assignment study. It identifies the smallest training-signal obstacle preventing stable joint Task→Node selection from using Network, Compute, Queue/Load, Batch and SLO consequences together. Once a medium/high-confidence cause is established, the next phase should be the corresponding Minimal Credit Fix rather than further open-ended PPO internals diagnosis.", "",
        "No training, optimizer step, Reward/SLO/Actor/Critic/observation/normalization/CT-GAE/simulator/network/compute/Batch/workload/topology/local-scheduler change, P99 repair, higher-rate run, formal benchmark or MSL was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compact_snapshot_trace(snapshots):
    return snapshots.drop(columns=["group_vectors"], errors="ignore")


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=3):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(load_config(config_path))
    manifest = []
    for scenario in ("combined", "network", "compute"):
        for replica in REPLICAS:
            checkpoint = CHECKPOINT_DIR / f"{scenario}_replica_{replica}_horizon_72.pt"
            manifest.append({"scenario": scenario, "replica": replica,
                "arrival_rate": 260, "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "training_performed": False, "fixed_physical_ms": "5 10 20 50 100 180 300",
                "decision_horizons": "1 2 4 8 16 32 64",
                "formal_rollout_boundary_s": 8.0})
    pd.DataFrame(manifest).to_csv(output / "experiment_manifest.csv", index=False)

    datasets = {
        "combined": (pd.read_csv(SOURCE / "sampled_joint_states.csv"),
                     pd.read_csv(SOURCE / "joint_action_value_landscape.csv"),
                     pd.read_csv(SOURCE / "combined_action_branch_long.csv")),
        "network": (_control_subset(pd.read_csv(SOURCE / "sampled_network_only_states.csv")),
                    pd.read_csv(SOURCE / "network_only_action_value_landscape.csv"),
                    pd.read_csv(SOURCE / "network_action_branch_long.csv")),
        "compute": (pd.read_csv(TD_SOURCE / "compute_control_states.csv"),
                    pd.read_csv(TD_SOURCE / "compute_control_action_value_landscape.csv"),
                    pd.read_csv(TD_SOURCE / "compute_control_branch_long.csv")),
    }
    all_timeline, all_snapshots, all_decisions, audits = [], [], [], []
    for scenario, (samples, landscape, existing_long) in datasets.items():
        landscape = landscape[landscape.state_id.isin(samples.state_id)]
        existing_long = existing_long[existing_long.state_id.isin(samples.state_id)]
        timeline, snapshots, decisions = run_branches(
            samples, scenario, output, config_path, workers)
        timeline, snapshots, decisions = attach_oracle(
            timeline, snapshots, decisions, landscape)
        audit = state_match_audit(samples, timeline, existing_long)
        audits.append(audit); all_timeline.append(timeline)
        all_snapshots.append(snapshots); all_decisions.append(decisions)
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(output / "state_match_audit.csv", index=False)
    primary_audit = audit[audit.scenario == "combined"]
    if not (len(primary_audit) == 150 * NODE_COUNT and primary_audit.STATE_MATCH_EXACT.all()):
        raise RuntimeError("STATE_MATCH_EXACT=False; stopped without substitution")
    timeline = pd.concat(all_timeline, ignore_index=True)
    snapshots = pd.concat(all_snapshots, ignore_index=True)
    decisions = pd.concat(all_decisions, ignore_index=True)
    primary_timeline = timeline[timeline.scenario == "combined"].copy()
    primary_timeline.to_csv(output / "action_consequence_timeline.csv", index=False)
    _compact_snapshot_trace(snapshots[(snapshots.scenario == "combined")
        & snapshots.label.str.startswith("PHYSICAL_")]).to_csv(
            output / "physical_horizon_return_trace.csv", index=False)
    decisions[decisions.scenario == "combined"].to_csv(
        output / "decision_horizon_return_trace.csv", index=False)

    scores = centered_scores(snapshots, decisions)
    scores.to_pickle(output / "all_scenario_action_centered_horizon_scores.pkl")
    primary_scores = scores[scores.scenario == "combined"]
    primary_scores.to_csv(output / "action_centered_horizon_scores.csv", index=False)
    boundary = boundary_audit(scores); boundary.to_csv(output / "horizon_boundary_audit.csv", index=False)
    state_metrics, curve = emergence_curve(scores)
    curve[curve.scenario == "combined"].to_csv(output / "credit_emergence_curve.csv", index=False)
    points = emergence_points(curve, boundary)
    points.to_csv(output / "credit_emergence_point.csv", index=False)
    lifecycle = lifecycle_alignment(scores)
    lifecycle[lifecycle.scenario == "combined"].to_csv(
        output / "lifecycle_event_credit_alignment.csv", index=False)

    visibility, visibility_summary = visibility_outputs(snapshots)
    visibility[visibility.scenario == "combined"].to_csv(
        output / "state_consequence_visibility.csv", index=False)
    visibility_summary[visibility_summary.scenario == "combined"].to_csv(
        output / "state_visibility_summary.csv", index=False)
    critic_detail, critic_summary = critic_recognition(snapshots, visibility)
    pd.concat([critic_detail.assign(row_type="state"),
               critic_summary.assign(row_type="summary")], ignore_index=True, sort=False).to_csv(
                   output / "critic_consequence_recognition.csv", index=False)
    joint = joint_table(curve, visibility_summary, critic_summary)
    joint.to_csv(output / "visibility_critic_credit_joint.csv", index=False)
    controls = curve[curve.scenario.isin(("network", "compute"))].copy()
    controls = controls.merge(points[["scenario", "horizon_kind", "horizon",
        "CREDIT_EMERGED", "FIRST_CREDIT_EMERGENCE"]],
        on=["scenario", "horizon_kind", "horizon"], how="left")
    controls.to_csv(output / "network_compute_credit_emergence_control.csv", index=False)
    plot_curve(curve, "physical", output); plot_curve(curve, "decision", output)

    td_summary = pd.read_csv(TD_SOURCE / "td_vs_gae_summary.csv")
    raw_gae = float(td_summary[(td_summary.scenario == "combined")
                              & (td_summary.replica.astype(str) == "ALL")].iloc[0].raw_gae_sign_accuracy)
    flags = determine_verdict(curve, points, visibility_summary, critic_summary,
                              state_metrics, boundary, raw_gae)
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    write_report(flags, curve, visibility_summary, critic_summary, output)
    from src.experiments.action_consequence_credit_emergence_postprocess import main as postprocess
    postprocess(output)
    flags = pd.read_csv(output / "verdict_summary.csv").iloc[0].to_dict()
    print(json.dumps(flags, indent=2, default=str), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers)

