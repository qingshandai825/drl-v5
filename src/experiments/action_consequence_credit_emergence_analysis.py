from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments.action_consequence_credit_emergence import (
    BOOTSTRAPS, DECISION_HORIZONS, FEATURE_GROUPS, LIFECYCLE_EVENTS,
    NODE_COUNT, PHYSICAL_MS, REPLICAS, REQUIRED_PHYSICAL_MS,
    VISIBILITY_EVENTS, VISIBILITY_TOLERANCE,
)
from src.experiments.credit_to_update_alignment_audit import _stable_int


EPS = 1e-12


def attach_oracle(timeline: pd.DataFrame, snapshots: pd.DataFrame,
                  decisions: pd.DataFrame, landscape: pd.DataFrame):
    oracle_rows = []
    for state in landscape.itertuples(index=False):
        probabilities = np.asarray([getattr(state, f"p_N{i + 1}")
                                    for i in range(NODE_COUNT)], float)
        objectives = np.asarray([getattr(state, f"J_N{i + 1}")
                                 for i in range(NODE_COUNT)], float)
        expected = float(probabilities @ objectives)
        for action in range(NODE_COUNT):
            oracle_rows.append({"state_id": state.state_id, "forced_action": action,
                "policy_probability": probabilities[action], "oracle_J": objectives[action],
                "oracle_advantage": expected - objectives[action],
                "objective_tie_tolerance": float(state.objective_tie_tolerance),
                "objective_spread": float(objectives.max() - objectives.min()),
                "oracle_best_action": int(objectives.argmin()),
                "oracle_worst_action": int(objectives.argmax())})
    oracle = pd.DataFrame(oracle_rows)
    return (timeline.merge(oracle, on=["state_id", "forced_action"], validate="one_to_one"),
            snapshots.merge(oracle, on=["state_id", "forced_action"], validate="many_to_one"),
            decisions.merge(oracle, on=["state_id", "forced_action"], validate="many_to_one"))


def state_match_audit(samples, timeline, existing_long):
    expected = samples[["state_id", "replica", "seed", "decision_index", "task_id",
                        "state_digest", "rng_state_digest"]]
    replay = timeline.merge(existing_long[["state_id", "forced_action", "objective_j"]],
        on=["state_id", "forced_action"], how="left", validate="one_to_one")
    replay = replay.merge(expected, on="state_id", suffixes=("", "_expected"),
                          validate="many_to_one")
    columns = ("replica", "seed", "decision_index", "task_id", "state_digest",
               "rng_state_digest")
    for column in columns:
        replay[f"{column}_equal"] = replay[column].astype(str) == replay[
            f"{column}_expected"].astype(str)
    replay["objective_replay_error"] = np.abs(replay.replayed_objective_J - replay.objective_j)
    replay["objective_equal"] = replay.objective_replay_error <= 1e-8
    replay["STATE_MATCH_EXACT"] = replay[[f"{c}_equal" for c in columns]].all(
        axis=1) & replay.objective_equal
    replay["STATE_MATCH_EXACT_ALL"] = bool(
        len(replay) == len(samples) * NODE_COUNT and replay.STATE_MATCH_EXACT.all())
    return replay


def _center_scores(frame: pd.DataFrame, horizon_kind: str, horizon_value: str):
    rows = []
    for state_id, group in frame.groupby("state_id", sort=False):
        if len(group) != NODE_COUNT:
            continue
        group = group.sort_values("forced_action")
        probabilities = group.policy_probability.to_numpy(float)
        returns = group.bootstrapped_return.to_numpy(float)
        rewards = group.cumulative_discounted_reward.to_numpy(float)
        expected_return = float(probabilities @ returns)
        expected_reward = float(probabilities @ rewards)
        for row in group.itertuples(index=False):
            rows.append({"state_id": state_id, "scenario": row.scenario,
                "replica": row.replica, "seed": row.seed,
                "decision_index": row.decision_index, "task_id": row.task_id,
                "forced_action": row.forced_action, "horizon_kind": horizon_kind,
                "horizon": horizon_value, "elapsed_s": row.elapsed_s,
                "cumulative_discounted_reward": row.cumulative_discounted_reward,
                "critic_value": row.critic_value,
                "bootstrapped_return": row.bootstrapped_return,
                "action_centered_return": row.bootstrapped_return - expected_return,
                "action_centered_reward_only": row.cumulative_discounted_reward - expected_reward,
                "oracle_J": row.oracle_J, "oracle_advantage": row.oracle_advantage,
                "objective_tie_tolerance": row.objective_tie_tolerance,
                "objective_spread": row.objective_spread,
                "oracle_best_action": row.oracle_best_action,
                "oracle_worst_action": row.oracle_worst_action,
                "boundary_crossed": bool(row.boundary_crossed),
                "bootstrap_used": bool(row.bootstrap_used),
                "task_finished_before_boundary": bool(row.task_finished_before_boundary)})
    return rows


def centered_scores(snapshots: pd.DataFrame, decisions: pd.DataFrame):
    rows = []
    physical = snapshots[snapshots.label.str.startswith("PHYSICAL_")]
    for label, group in physical.groupby("label"):
        rows.extend(_center_scores(group, "physical", label.replace("PHYSICAL_", "")))
    for label, group in snapshots[snapshots.label.isin(LIFECYCLE_EVENTS)].groupby("label"):
        rows.extend(_center_scores(group, "lifecycle", label))
    for horizon, group in decisions[decisions.available.fillna(False)].groupby("decision_horizon"):
        rows.extend(_center_scores(group, "decision", str(int(horizon))))
    return pd.DataFrame(rows)


def _pairwise_concordance(score, objectives, tolerance):
    values = []
    for left in range(len(score)):
        for right in range(left + 1, len(score)):
            if abs(objectives[left] - objectives[right]) <= tolerance:
                continue
            desired = np.sign(objectives[right] - objectives[left])
            actual = np.sign(score[left] - score[right])
            values.append(1.0 if actual == desired else .5 if actual == 0 else 0.0)
    return float(np.mean(values)) if values else .5


def _correlation(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return 0.0 if np.std(x) <= EPS or np.std(y) <= EPS else float(np.corrcoef(x, y)[0, 1])


def state_metric_rows(scores: pd.DataFrame, score_column="action_centered_return"):
    rows = []
    groups = ["scenario", "state_id", "replica", "horizon_kind", "horizon"]
    for keys, group in scores.groupby(groups, sort=False):
        group = group.sort_values("forced_action")
        score = group[score_column].to_numpy(float)
        oracle = group.oracle_advantage.to_numpy(float)
        objectives = group.oracle_J.to_numpy(float)
        tolerance = float(group.objective_tie_tolerance.iloc[0])
        eligible = np.abs(oracle) > tolerance
        score_sign = np.sign(score[eligible]); oracle_sign = np.sign(oracle[eligible])
        spread = max(float(objectives.max() - objectives.min()), EPS)
        chosen = int(np.argmax(score)); best = int(np.argmin(objectives))
        rows.append(dict(zip(groups, keys)) | {
            "sign_accuracy": float(np.mean(score_sign == oracle_sign)) if eligible.any() else np.nan,
            "false_reinforcement_rate": float(np.mean(
                (score_sign > 0) & (oracle_sign < 0))) if eligible.any() else np.nan,
            "false_suppression_rate": float(np.mean(
                (score_sign < 0) & (oracle_sign > 0))) if eligible.any() else np.nan,
            "pairwise_concordance": _pairwise_concordance(score, objectives, tolerance),
            "spearman_rho": _correlation(pd.Series(score).rank(), pd.Series(-objectives).rank()),
            "pearson_r": _correlation(score, -objectives),
            "normalized_regret": float((objectives[chosen] - objectives[best]) / spread),
            "best_action_agreement": float(chosen == best),
            "boundary_crossed": bool(group.boundary_crossed.any())})
    return pd.DataFrame(rows)


def bootstrap(values, seed):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, (BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))


def emergence_curve(scores: pd.DataFrame):
    state_metrics = state_metric_rows(scores)
    rows = []
    metrics = ("sign_accuracy", "false_reinforcement_rate", "false_suppression_rate",
               "pairwise_concordance", "spearman_rho", "pearson_r", "normalized_regret")
    for (scenario, kind, horizon), frame in state_metrics.groupby(
            ["scenario", "horizon_kind", "horizon"], sort=False):
        for replica in ("ALL", *REPLICAS):
            local = frame if replica == "ALL" else frame[frame.replica == replica]
            row = {"scenario": scenario, "horizon_kind": kind, "horizon": horizon,
                   "replica": replica, "states": len(local)}
            for metric in metrics:
                mean, low, high = bootstrap(local[metric],
                    _stable_int(scenario, kind, horizon, replica, metric) % 2**32)
                row[metric] = mean; row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            rows.append(row)
    return state_metrics, pd.DataFrame(rows)


def emergence_points(curve: pd.DataFrame, boundary: pd.DataFrame):
    rows = []
    for scenario in curve.scenario.unique():
        for kind in ("physical", "decision"):
            local = curve[(curve.scenario == scenario) & (curve.horizon_kind == kind)]
            order = REQUIRED_PHYSICAL_MS if kind == "physical" else DECISION_HORIZONS
            for value in order:
                label = f"{value}MS" if kind == "physical" else str(value)
                overall = local[(local.replica.astype(str) == "ALL") & (local.horizon == label)]
                replicas = local[(local.replica.astype(str) != "ALL") & (local.horizon == label)]
                if overall.empty:
                    continue
                overall = overall.iloc[0]
                consistent = int(np.sum((replicas.pairwise_concordance > .5)
                    & (replicas.spearman_rho > 0) & (replicas.sign_accuracy > .5)))
                audited = boundary[(boundary.scenario == scenario)
                    & (boundary.horizon_kind == kind) & (boundary.horizon == label)]
                secondary = bool(len(audited) and audited.iloc[0].boundary_crossing_rate > .5)
                emerged = bool(overall.pairwise_concordance_ci95_low > .5
                    and overall.spearman_rho_ci95_low > 0
                    and overall.sign_accuracy > .55 and consistent >= 2 and not secondary)
                rows.append({"scenario": scenario, "horizon_kind": kind, "horizon": label,
                    "pairwise_ci_lower_gt_half": overall.pairwise_concordance_ci95_low > .5,
                    "spearman_ci_lower_gt_zero": overall.spearman_rho_ci95_low > 0,
                    "sign_accuracy_gt_055": overall.sign_accuracy > .55,
                    "replicas_direction_consistent": consistent,
                    "boundary_secondary_only": secondary, "CREDIT_EMERGED": emerged})
    result = pd.DataFrame(rows); result["FIRST_CREDIT_EMERGENCE"] = False
    for _, group in result.groupby(["scenario", "horizon_kind"], sort=False):
        emerged = group[group.CREDIT_EMERGED]
        if len(emerged):
            result.loc[emerged.index[0], "FIRST_CREDIT_EMERGENCE"] = True
    return result


def visibility_outputs(snapshots: pd.DataFrame):
    rows = []
    labels = [f"PHYSICAL_{ms}MS" for ms in REQUIRED_PHYSICAL_MS]
    labels += ["NEXT_DECISION", *LIFECYCLE_EVENTS]
    for label in labels:
        for state_id, group in snapshots[snapshots.label == label].groupby("state_id"):
            if len(group) != NODE_COUNT:
                continue
            group = group.sort_values("forced_action")
            best = int(group.oracle_best_action.iloc[0]); worst = int(group.oracle_worst_action.iloc[0])
            for feature_group in FEATURE_GROUPS:
                vectors = np.stack([item[feature_group] for item in group.group_vectors])
                distances = [float(np.linalg.norm(vectors[i] - vectors[j]))
                             for i in range(NODE_COUNT) for j in range(i + 1, NODE_COUNT)]
                rows.append({"state_id": state_id, "scenario": group.scenario.iloc[0],
                    "replica": group.replica.iloc[0], "label": label,
                    "feature_group": feature_group,
                    "branch_dispersion": float(np.mean(np.linalg.norm(
                        vectors - vectors.mean(0), axis=1))),
                    "mean_pairwise_l2": float(np.mean(distances)),
                    "max_pairwise_l2": float(np.max(distances)),
                    "oracle_best_worst_l2": float(np.linalg.norm(vectors[best] - vectors[worst])),
                    "ACTION_CONSEQUENCE_VISIBLE": bool(np.max(distances) > VISIBILITY_TOLERANCE)})
    detail = pd.DataFrame(rows); summary_rows = []
    for (scenario, label), group in detail.groupby(["scenario", "label"]):
        pivot = group.pivot(index="state_id", columns="feature_group",
                            values="ACTION_CONSEQUENCE_VISIBLE")
        row = {"scenario": scenario, "label": label, "states": len(pivot)}
        for feature_group in FEATURE_GROUPS:
            row[f"{feature_group}_VISIBLE_RATE"] = float(pivot[feature_group].mean())
        mean, low, high = bootstrap(pivot.any(axis=1),
            _stable_int(scenario, label, "visibility") % 2**32)
        row["ANY_ACTION_CONSEQUENCE_VISIBLE_RATE"] = mean
        row["ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_LOW"] = low
        row["ANY_ACTION_CONSEQUENCE_VISIBLE_CI95_HIGH"] = high
        summary_rows.append(row)
    return detail, pd.DataFrame(summary_rows)


def critic_recognition(snapshots: pd.DataFrame, visibility: pd.DataFrame):
    labels = [f"PHYSICAL_{ms}MS" for ms in REQUIRED_PHYSICAL_MS]
    labels += ["NEXT_DECISION", *LIFECYCLE_EVENTS]
    visible_any = visibility.groupby(["state_id", "label"]).ACTION_CONSEQUENCE_VISIBLE.any()
    rows = []
    for label in labels:
        for state_id, group in snapshots[snapshots.label == label].groupby("state_id"):
            if len(group) != NODE_COUNT:
                continue
            group = group.sort_values("forced_action")
            values = group.critic_value.to_numpy(float); objectives = group.oracle_J.to_numpy(float)
            tolerance = float(group.objective_tie_tolerance.iloc[0])
            rows.append({"state_id": state_id, "scenario": group.scenario.iloc[0],
                "replica": group.replica.iloc[0], "label": label,
                "ACTION_CONSEQUENCE_VISIBLE": bool(visible_any.get((state_id, label), False)),
                "pairwise_concordance": _pairwise_concordance(values, objectives, tolerance),
                "spearman_rho": _correlation(pd.Series(values).rank(), pd.Series(-objectives).rank()),
                "best_action_agreement": float(np.argmax(values) == np.argmin(objectives))})
    detail = pd.DataFrame(rows); summaries = []
    for (scenario, label), group in detail.groupby(["scenario", "label"]):
        for subset, local in (("ALL", group),
                              ("VISIBLE_ONLY", group[group.ACTION_CONSEQUENCE_VISIBLE])):
            row = {"scenario": scenario, "label": label, "subset": subset, "states": len(local)}
            for metric in ("pairwise_concordance", "spearman_rho", "best_action_agreement"):
                mean, low, high = bootstrap(local[metric],
                    _stable_int(scenario, label, subset, metric) % 2**32)
                row[metric] = mean; row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            summaries.append(row)
    return detail, pd.DataFrame(summaries)

