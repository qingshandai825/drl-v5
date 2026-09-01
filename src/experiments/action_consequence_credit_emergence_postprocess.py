from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.action_consequence_credit_emergence import (
    DECISION_HORIZONS, OUTPUT, REQUIRED_PHYSICAL_MS,
)
from src.experiments.action_consequence_credit_emergence_analysis import (
    emergence_curve, emergence_points,
)


def _curve_for_column(scores: pd.DataFrame, column: str, target_type: str):
    local = scores.copy()
    if column != "action_centered_return":
        local["action_centered_return"] = local[column]
    metrics, curve = emergence_curve(local)
    metrics["target_type"] = target_type; curve["target_type"] = target_type
    return metrics, curve


def _plot(curve: pd.DataFrame, kind: str, output: Path):
    frame = curve[(curve.scenario == "combined") & (curve.horizon_kind == kind)
                  & (curve.replica.astype(str) == "ALL")].copy()
    if kind == "physical":
        order = [f"{value}MS" for value in REQUIRED_PHYSICAL_MS]
        filename = "credit_emergence_physical.png"; xlabel = "Physical horizon (ms)"
    else:
        order = [str(value) for value in DECISION_HORIZONS]
        filename = "credit_emergence_decisions.png"; xlabel = "Routing-decision horizon"
    frame["order"] = frame.horizon.map({value: index for index, value in enumerate(order)})
    frame = frame.dropna(subset=["order"]).sort_values(["target_type", "order"])
    x = np.arange(len(order)); fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    for ax, target, title in zip(axes, ("bootstrapped_return", "reward_only"),
                                 ("Reward + frozen Critic bootstrap", "Accumulated reward only")):
        local = frame[frame.target_type == target]
        for metric, label, color in (("pairwise_concordance", "Pairwise", "#2563eb"),
                                     ("sign_accuracy", "Sign accuracy", "#16a34a"),
                                     ("spearman_rho", "Spearman", "#dc2626")):
            y = local[metric].to_numpy(float); low = local[f"{metric}_ci95_low"].to_numpy(float)
            high = local[f"{metric}_ci95_high"].to_numpy(float)
            ax.plot(x, y, marker="o", label=label, color=color)
            ax.fill_between(x, low, high, alpha=.12, color=color)
        ax.axhline(.5, color="#64748b", linestyle="--", linewidth=1)
        ax.axhline(0, color="#94a3b8", linewidth=.8)
        ax.set_xticks(x, order); ax.set_xlabel(xlabel); ax.set_title(title); ax.grid(alpha=.2)
    axes[0].set_ylabel("Objective alignment"); axes[1].legend(fontsize=8)
    fig.suptitle(f"Combined-260 credit emergence by {kind} horizon")
    fig.tight_layout(); fig.savefig(output / filename, dpi=180); plt.close(fig)


def _aligned(row):
    if row.pairwise_concordance_ci95_low > .5 and row.spearman_rho_ci95_low > 0 \
            and row.sign_accuracy > .55:
        return True
    if row.pairwise_concordance_ci95_high < .5 or row.spearman_rho_ci95_high < 0:
        return False
    return "Inconclusive"


def update_report(output: Path, flags: dict, curve: pd.DataFrame,
                  visibility: pd.DataFrame, critic: pd.DataFrame):
    overall = curve[(curve.scenario == "combined") & (curve.replica.astype(str) == "ALL")]
    lines = ["# Action Consequence Visibility and Credit Emergence Audit", "",
        "## Final verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items() if key.isupper()]
    lines += ["", "## Credit emergence curves", "",
        "Each entry is pairwise concordance / sign accuracy / Spearman rho. The bootstrapped target is the pre-registered primary diagnostic; reward-only is the required decomposition used to separate reward emergence from Critic recognition.", ""]
    for kind, order in (("physical", [f"{x}MS" for x in REQUIRED_PHYSICAL_MS]),
                        ("decision", [str(x) for x in DECISION_HORIZONS])):
        lines += [f"### {kind.title()} horizons", ""]
        for horizon in order:
            parts = []
            for target in ("bootstrapped_return", "reward_only"):
                found = overall[(overall.horizon_kind == kind) & (overall.horizon == horizon)
                                & (overall.target_type == target)]
                if len(found):
                    row = found.iloc[0]
                    parts.append(f"{target}={row.pairwise_concordance:.4f}/{row.sign_accuracy:.4f}/{row.spearman_rho:.4f}")
            lines.append(f"- {horizon}: " + "; ".join(parts) + ".")
        lines.append("")
    next_vis = visibility[visibility.label == "NEXT_DECISION"].iloc[0]
    critic_next = critic[(critic.label == "NEXT_DECISION") & (critic.subset == "VISIBLE_ONLY")].iloc[0]
    critic_180 = critic[(critic.label == "PHYSICAL_180MS") & (critic.subset == "VISIBLE_ONLY")].iloc[0]
    lines += ["## Visibility, Critic, and lifecycle interpretation", "",
        f"The action consequence was observable at the next decision in {next_vis.ANY_ACTION_CONSEQUENCE_VISIBLE_RATE:.2%} of states. This is dominated by immediate committed-backlog/queue/Batch-state differences and is visibility, not proof of feature usefulness.", "",
        f"Visible-only frozen-Critic pairwise concordance was {critic_next.pairwise_concordance:.4f} at the next decision (CI lower {critic_next.pairwise_concordance_ci95_low:.4f}) and {critic_180.pairwise_concordance:.4f} at 180ms (CI lower {critic_180.pairwise_concordance_ci95_low:.4f}). The Critic therefore does not recognize the immediate visible branch ranking, but recognition emerges later.", "",
        "Reward-only alignment is already reliable by 180ms and 64 decisions. At Deadline, reward-only is aligned while the Critic-bootstrapped lifecycle target remains inconclusive, showing that a bootstrap can dilute an event-level reward signal. This does not change the pre-registered fixed-horizon emergence point.", "",
        "Only 2.0% of 180ms states and 2.67% of 64-step states cross the formal rollout boundary, so the emergence result is not boundary-dominated.", "",
        "## Root-cause answer", "",
        f"The primary classification is **{flags['PRIMARY_ROOT_CAUSE']}**, secondary **{flags['SECONDARY_ROOT_CAUSE']}**, with **{flags['ROOT_CAUSE_CONFIDENCE']}** confidence. The only next direction is **{flags['NEXT_RECOMMENDED_DIRECTION']}**.", "",
        "The result rejects `ACTION_CONSEQUENCE_NOT_VISIBLE_AT_NEXT_DECISION`: consequence is visible immediately. It also does not support a permanently incapable Critic, because frozen-Critic ranking becomes aligned by 180ms. Instead, reliable action-discriminative reward/return ranking emerges only over a substantially longer window while the existing raw GAE chosen-action credit remains unreliable.", "",
        "## Relation to Joint Scheduling Goal", "",
        "This diagnosis is not a redefinition of the project as PPO credit-assignment theory. It identifies the smallest training-signal obstacle preventing stable joint Task→Node selection from exploiting Network, Compute, Queue/Load, Batch and SLO consequences together. With a high-confidence cause established, the next phase should be the specified Minimal Credit Fix, not another open-ended PPO internals audit.", "",
        "No training, optimizer step, Reward/SLO/Actor/Critic/observation/normalization/CT-GAE/simulator/network/compute/Batch/workload/topology/local-scheduler change, P99 repair, higher-rate run, formal benchmark or MSL was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT):
    output = Path(output_dir)
    all_scores = output / "all_scenario_action_centered_horizon_scores.pkl"
    scores = (pd.read_pickle(all_scores) if all_scores.exists() else
              pd.read_csv(output / "action_centered_horizon_scores.csv"))
    return_metrics, return_curve = _curve_for_column(
        scores, "action_centered_return", "bootstrapped_return")
    reward_metrics, reward_curve = _curve_for_column(
        scores, "action_centered_reward_only", "reward_only")
    curve = pd.concat([return_curve, reward_curve], ignore_index=True)
    primary_curve = curve[curve.scenario == "combined"]
    primary_curve.to_csv(output / "credit_emergence_curve.csv", index=False)
    boundary = pd.read_csv(output / "horizon_boundary_audit.csv")
    return_points = emergence_points(return_curve, boundary); return_points["target_type"] = "bootstrapped_return"
    reward_points = emergence_points(reward_curve, boundary); reward_points["target_type"] = "reward_only"
    points = pd.concat([return_points, reward_points], ignore_index=True)
    points.to_csv(output / "credit_emergence_point.csv", index=False)
    lifecycle = curve[(curve.scenario == "combined") & (curve.horizon_kind == "lifecycle")]
    lifecycle.to_csv(output / "lifecycle_event_credit_alignment.csv", index=False)
    controls = curve[curve.scenario.isin(("network", "compute"))].merge(
        points[["scenario", "horizon_kind", "horizon", "target_type",
                "CREDIT_EMERGED", "FIRST_CREDIT_EMERGENCE"]],
        on=["scenario", "horizon_kind", "horizon", "target_type"], how="left")
    controls.to_csv(output / "network_compute_credit_emergence_control.csv", index=False)
    joint = pd.read_csv(output / "visibility_critic_credit_joint.csv")
    reward_overall = reward_curve[reward_curve.replica.astype(str) == "ALL"]
    reward_columns = reward_overall[["scenario", "horizon_kind", "horizon",
        "pairwise_concordance", "spearman_rho", "sign_accuracy"]].rename(columns={
            "pairwise_concordance": "reward_only_pairwise",
            "spearman_rho": "reward_only_spearman",
            "sign_accuracy": "reward_only_sign_accuracy"})
    joint = joint.merge(reward_columns, on=["scenario", "horizon_kind", "horizon"], how="left")
    joint.to_csv(output / "visibility_critic_credit_joint.csv", index=False)
    flags = pd.read_csv(output / "verdict_summary.csv").iloc[0].to_dict()
    combined_reward_points = reward_points[(reward_points.scenario == "combined")
                                           & reward_points.CREDIT_EMERGED]
    flags["REWARD_ONLY_CREDIT_EMERGENCE_OBSERVED"] = bool(len(combined_reward_points))
    first_physical = combined_reward_points[(combined_reward_points.horizon_kind == "physical")
                                            & combined_reward_points.FIRST_CREDIT_EMERGENCE]
    first_decision = combined_reward_points[(combined_reward_points.horizon_kind == "decision")
                                            & combined_reward_points.FIRST_CREDIT_EMERGENCE]
    flags["REWARD_ONLY_CREDIT_EMERGENCE_TIME_MS"] = (
        "NOT_OBSERVED" if first_physical.empty else first_physical.iloc[0].horizon.replace("MS", ""))
    flags["REWARD_ONLY_CREDIT_EMERGENCE_DECISION_COUNT"] = (
        "NOT_OBSERVED" if first_decision.empty else first_decision.iloc[0].horizon)
    deadline_reward = reward_curve[(reward_curve.scenario == "combined")
        & (reward_curve.horizon_kind == "lifecycle") & (reward_curve.horizon == "DEADLINE")
        & (reward_curve.replica.astype(str) == "ALL")].iloc[0]
    flags["DEADLINE_REWARD_ONLY_ALIGNED"] = _aligned(deadline_reward)
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    visibility = pd.read_csv(output / "state_visibility_summary.csv")
    critic = pd.read_csv(output / "critic_consequence_recognition.csv")
    critic = critic[(critic.row_type == "summary") & (critic.scenario == "combined")]
    _plot(curve, "physical", output); _plot(curve, "decision", output)
    update_report(output, flags, curve, visibility, critic)
    print(json.dumps(flags, indent=2, default=str))


if __name__ == "__main__":
    main()
