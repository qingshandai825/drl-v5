from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.local_ppo_sample_sufficiency_report import write_diagnosis
from src.experiments.local_batch_ppo_safety_fix import (
    ALL_METRICS, KEY_COMPARISON_METRICS, PRIMARY_RATES, SCENARIOS,
    TEST_SEEDS, VALIDATION_SEEDS, _run_new, _sensitivity)
from src.experiments.reorder_net_benefit_validation import (
    BYPASS_METRICS, PERFORMANCE_METRICS, QUEUE_METRICS, TASK_TYPE_METRICS,
    _aggregate)
from src.policies.local_batch_ppo import save_local_checkpoint
from src.policies.local_batch_ppo_safety import load_safety_checkpoint
from src.rl.local_batch_ppo_safety_trainer import (
    SafetyLocalBatchPPOTrainer, SafetyRollout)


BUDGETS = (5_000, 20_000, 50_000)
ROLLOUT_TRUE_TARGET = 256
T95_N10 = 2.262
RESERVED_SEEDS = set(VALIDATION_SEEDS) | set(TEST_SEEDS) | set(range(100001, 100011))


def _next_seed(cursor: int) -> int:
    cursor += 1
    while cursor in RESERVED_SEEDS:
        cursor += 1
    return cursor


def _merge_rollouts(rollouts: list[SafetyRollout]) -> SafetyRollout:
    def cat(name):
        return np.concatenate([getattr(rollout, name) for rollout in rollouts], axis=0)
    return SafetyRollout(
        cat("actor_states"), cat("critic_states"), cat("actions"), cat("masks"),
        cat("log_probs"), cat("values"), cat("rewards"), cat("delta_ts"),
        cat("advantages"), cat("returns"), rollouts[-1].next_value,
        [row for rollout in rollouts for row in rollout.transition_rows],
        [row for rollout in rollouts for row in rollout.gpu_ready_rows],
        sum(rollout.holding_cost for rollout in rollouts),
        sum(rollout.deadline_misses for rollout in rollouts))


def _validation(config, model, budget: int, candidate: str) -> dict:
    rows = []
    for scenario in SCENARIOS:
        for index, rate in enumerate(PRIMARY_RATES):
            run, _, _, _, _ = _run_new(
                config, scenario, rate, VALIDATION_SEEDS[index], model,
                72000 + index + (100 if scenario == "combined" else 0))
            rows.append(run)
    frame = pd.DataFrame(rows)
    return {"decision_budget": budget, "candidate": candidate,
        "actual_true_decisions": np.nan,
        "validation_return": float(frame.episodic_return.mean()),
        "validation_slo_goodput": float(frame.slo_goodput.mean()),
        "validation_violation_rate": float(frame.violation_rate.mean()),
        "validation_p99_e2e": float(frame.p99_e2e.mean())}


def _train_budget(config: dict, budget: int, output: Path):
    """Independent training run; only maximum true-decision count differs by budget."""
    trainer = SafetyLocalBatchPPOTrainer(config, seed=61001)
    candidate_thresholds = [int(budget * value) for value in (.90, .95, 1.0)]
    next_candidate = 0
    total_true = total_events = forced = duplicates = episodes = 0
    seed_cursor = 61000
    buffer: list[SafetyRollout] = []
    buffer_true = 0; update_index = 0
    training_rows, validation_rows, seed_rows = [], [], []
    best_return = -np.inf; best_state = None; best_row = None
    scenarios = list(SCENARIOS); rates = list(PRIMARY_RATES)
    while total_true < budget:
        scenario = scenarios[int(trainer.rng.integers(len(scenarios)))]
        rate = rates[int(trainer.rng.integers(len(rates)))]
        seed_cursor = _next_seed(seed_cursor); seed = seed_cursor
        rollout = trainer.collect(
            scenario, rate, seed, seed + 100000, seed + 200000,
            allow_empty=True)
        episodes += 1
        event_frame = pd.DataFrame(rollout.gpu_ready_rows)
        episode_events = len(event_frame); episode_true = len(rollout.actions)
        total_events += episode_events
        forced += int((~event_frame.true_decision).sum())
        duplicates += int(event_frame.semantically_duplicate_action_event.sum())
        seed_rows.append({"decision_budget": budget, "episode": episodes,
            "workload_seed": seed, "disturbance_seed": seed + 100000,
            "policy_sampling_seed": seed + 200000,
            "scenario": scenario, "arrival_rate": rate,
            "gpu_ready_events": episode_events, "true_decisions": episode_true})
        if episode_true:
            buffer.append(rollout); buffer_true += episode_true
        else:
            # A natural trace may contain no policy freedom.  It advances the
            # simulator/event accounting but must not create or update a sample.
            continue
        if buffer_true < ROLLOUT_TRUE_TARGET and total_true + buffer_true < budget:
            continue
        merged = _merge_rollouts(buffer)
        update = trainer.update(merged); update_index += 1
        total_true += len(merged.actions); trainer.total_steps = total_true
        action = merged.actions
        training_rows.append({"decision_budget": budget, "update": update_index,
            "episodes": episodes, "actual_true_decisions": total_true,
            "update_true_decisions": len(action), "total_gpu_ready_events": total_events,
            "forced_single_action_events": forced,
            "semantically_duplicate_action_events": duplicates,
            "true_decision_fraction": total_true / max(total_events, 1),
            "mean_reward": float(merged.rewards.mean()),
            "train_return": float(merged.rewards.sum()),
            "mean_delta_t": float(merged.delta_ts.mean()),
            "fifo_head_rate": float(np.mean(action == 0)),
            "resnet_batch_rate": float(np.mean(action == 1)),
            "bert_batch_rate": float(np.mean(action == 2)),
            "invalid_action_probability_before_mask": float(np.mean([
                row["invalid_action_probability_before_mask"]
                for row in merged.transition_rows])), **update})
        buffer = []; buffer_true = 0
        while (next_candidate < len(candidate_thresholds)
               and total_true >= candidate_thresholds[next_candidate]):
            candidate = f"{int((.90, .95, 1.0)[next_candidate] * 100)}pct"
            row = _validation(config, trainer.model, budget, candidate)
            row["actual_true_decisions"] = total_true
            row["episodes"] = episodes
            validation_rows.append(row)
            save_local_checkpoint(trainer.model,
                output / f"candidate_{budget}_{candidate}.pt", {
                    "decision_budget": budget, "candidate": candidate,
                    "actual_true_decisions": total_true,
                    "validation_return": row["validation_return"],
                    "actor_input_size": trainer.encoder.actor_size,
                    "critic_input_size": trainer.encoder.critic_size})
            if row["validation_return"] > best_return:
                best_return = row["validation_return"]
                best_state = deepcopy(trainer.model.state_dict())
                best_row = row.copy()
            next_candidate += 1
        if update_index % 10 == 0 or total_true >= budget:
            print(f"Budget {budget}: true={total_true} events={total_events} "
                  f"episodes={episodes} updates={update_index}", flush=True)
    trainer.model.load_state_dict(best_state)
    save_local_checkpoint(trainer.model, output / f"checkpoint_{budget // 1000}k.pt", {
        "decision_budget": budget, "selected_candidate": best_row["candidate"],
        "actual_true_decisions": best_row["actual_true_decisions"],
        "validation_return": best_return, "actor_input_size": trainer.encoder.actor_size,
        "critic_input_size": trainer.encoder.critic_size})
    for row in validation_rows:
        row["selected"] = bool(row["candidate"] == best_row["candidate"])
    summary = {"decision_budget": budget,
        "training_actual_true_decisions": total_true,
        "selected_checkpoint_true_decisions": int(best_row["actual_true_decisions"]),
        "episodes": episodes, "simulation_gpu_ready_events": total_events,
        "forced_single_action_events": forced,
        "semantically_duplicate_action_events": duplicates,
        "true_decision_fraction": total_true / max(total_events, 1),
        "first_train_seed": int(seed_rows[0]["workload_seed"]),
        "last_train_seed": int(seed_rows[-1]["workload_seed"]),
        "train_seed_count": len(seed_rows),
        "selected_candidate": best_row["candidate"],
        "selected_validation_return": best_return}
    return (pd.DataFrame(training_rows), pd.DataFrame(validation_rows),
            pd.DataFrame(seed_rows), summary)


def _paired_budget(runs: pd.DataFrame, baseline: str) -> pd.DataFrame:
    budget_policies = [f"ppo_{budget // 1000}k" for budget in BUDGETS]
    keys = ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]
    indexed = runs.set_index(keys + ["policy"]); raw = []
    base_rows = runs[runs.policy == baseline]
    for policy in budget_policies:
        for key in base_rows[keys].drop_duplicates().itertuples(index=False, name=None):
            new = indexed.loc[key + (policy,)]; base = indexed.loc[key + (baseline,)]
            for metric in KEY_COMPARISON_METRICS:
                raw.append({"decision_budget": int(policy.split("_")[1][:-1]) * 1000,
                    "policy": policy, **dict(zip(keys, key)), "metric": metric,
                    "paired_difference": float(new[metric] - base[metric])})
    rows = []
    for key, group in pd.DataFrame(raw).groupby(
            ["decision_budget", "policy", "scenario",
             "arrival_rate_tasks_per_second", "metric"], sort=False):
        mean = float(group.paired_difference.mean())
        std = float(group.paired_difference.std(ddof=1)); ci = T95_N10 * std / np.sqrt(10)
        rows.append({"decision_budget": key[0], "policy": key[1],
            "scenario": key[2], "arrival_rate_tasks_per_second": key[3],
            "metric": key[4], "pairs": len(group),
            "mean_paired_difference": mean, "ci95_paired_difference": ci,
            "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _trend_table(sensitivity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for budget, group in sensitivity.groupby("decision_budget"):
        values = group.set_index("test")
        rows.append({"decision_budget": budget,
            "resnet_delta_p_batch": float(
                values.loc["A_B_resnet_slack_0.18", "resnet_probability"] -
                values.loc["A_B_resnet_slack_0.01", "resnet_probability"]),
            "negative_margin_fifo_probability": float(
                values.loc["A_B_resnet_slack_0.01", "fifo_probability"]),
            "negative_margin_batch_probability": float(
                values.loc["A_B_resnet_slack_0.01", "resnet_probability"]),
            "multi_bypass_delta_p_batch": float(
                values.loc["C_multi_safe", "resnet_probability"] -
                values.loc["C_multi_one_risky", "resnet_probability"]),
            "bert_delta_p_batch": float(
                values.loc["D_bert_safe", "bert_probability"] -
                values.loc["D_bert_risky", "bert_probability"]),
            "t4_minus_a100_batch_probability": float(
                values.loc["E_gpu_T4", "resnet_probability"] -
                values.loc["E_gpu_A100", "resnet_probability"])})
    return pd.DataFrame(rows)


def _budget_metric(summary, metric):
    return summary[summary.metric == metric].groupby(
        "decision_budget").mean_paired_difference.mean().sort_index()


def _flags(trends, paired_safe, paired_fifo):
    resnet = trends.set_index("decision_budget").resnet_delta_p_batch
    neg_fifo = trends.set_index("decision_budget").negative_margin_fifo_probability
    bypass = _budget_metric(paired_safe, "bypassed_task_violation_rate")
    max_wait = _budget_metric(paired_safe, "max_task_wait")
    sensitivity_improves = bool(resnet.loc[50000] > resnet.loc[5000] + .03)
    negative_improves = bool(neg_fifo.loc[50000] > neg_fifo.loc[5000] + .05)
    safety_trend = bool(bypass.loc[50000] < bypass.loc[5000]
                        and max_wait.loc[50000] < max_wait.loc[5000])
    final_safe_rows = paired_safe[paired_safe.decision_budget == 50000]
    final_tail_bad = int(((final_safe_rows.metric == "max_task_wait") &
                          (final_safe_rows.ci95_lower > 0)).sum())
    final_bypass_bad = int(((final_safe_rows.metric == "bypassed_task_violation_rate") &
                            (final_safe_rows.ci95_lower > 0)).sum())
    safe = bool(final_tail_bad < 2 and final_bypass_bad < 2
                and neg_fifo.loc[50000] > .5)
    directions = {"slo_goodput": 1, "violation_rate": -1,
                  "p99_e2e": -1, "mean_queue_length": -1}
    final_fifo = paired_fifo[paired_fifo.decision_budget == 50000]
    retained = True
    for metric, direction in directions.items():
        cells = final_fifo[final_fifo.metric == metric]
        retained &= bool((direction * cells.mean_paired_difference > 0).sum() >= 4)
    scarcity = bool(sensitivity_improves and negative_improves and safety_trend
                    and safe and retained)
    temporal = bool(not scarcity and not safe
                    and trends.set_index("decision_budget").loc[
                        50000, "negative_margin_batch_probability"] > .5)
    return {"TRUE_DECISION_SAMPLE_SCARCITY_CONFIRMED": scarcity,
            "LOCAL_PPO_SAFE_AFTER_MORE_SAMPLES": safe,
            "LOCAL_PPO_RETAINS_NET_BENEFIT": bool(retained),
            "TEMPORAL_CREDIT_ASSIGNMENT_LIMITATION_SUPPORTED": temporal,
            "READY_FOR_JOINT_ROUTING_QUEUE_RL": bool(scarcity and safe and retained)}


def _markdown(frame, columns):
    selected = frame[columns]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in values) + " |")
    return "\n".join(lines)


def run_experiment(config, output_dir="outputs/local_ppo_true_decision_sample_sufficiency"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0; cfg["experiment"]["measurement_s"] = 20.0
    curves, validations, seeds, budget_rows = [], [], [], []
    for budget in BUDGETS:
        curve, validation, seed_frame, summary = _train_budget(cfg, budget, output)
        curves.append(curve); validations.append(validation); seeds.append(seed_frame)
        budget_rows.append(summary)
    training = pd.concat(curves, ignore_index=True)
    validation = pd.concat(validations, ignore_index=True)
    seed_manifest = pd.concat(seeds, ignore_index=True)
    budget_summary = pd.DataFrame(budget_rows)

    prior_output = Path("outputs/local_batch_ppo_safety_fix")
    prior_runs = pd.read_csv(prior_output / "evaluation_runs.csv")
    prior_runs["policy"] = prior_runs.policy.replace({"safety_ppo": "ppo_742"})
    prior_runs = prior_runs[
        prior_runs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)].copy()
    prior_tasks = pd.read_csv(prior_output / "task_type_summary.csv")
    prior_tasks["policy"] = prior_tasks.policy.replace({"safety_ppo": "ppo_742"})
    prior_tasks = prior_tasks[
        prior_tasks.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)].copy()
    run_rows, task_rows, action_rows, sensitivity_rows = [], [], [], []
    for budget in BUDGETS:
        label = f"ppo_{budget // 1000}k"
        model = load_safety_checkpoint(cfg, output / f"checkpoint_{budget // 1000}k.pt")
        sensitivity = _sensitivity(cfg, model); sensitivity.insert(0, "decision_budget", budget)
        sensitivity_rows.append(sensitivity)
        for scenario in SCENARIOS:
            for rate in PRIMARY_RATES:
                for seed in TEST_SEEDS:
                    run, tasks, actions, _, _ = _run_new(
                        cfg, scenario, rate, seed, model, seed + 300000)
                    run["policy"] = label
                    for row in tasks: row["policy"] = label
                    for row in actions:
                        row["policy"] = label; row["decision_budget"] = budget
                    run_rows.append(run); task_rows.extend(tasks); action_rows.extend(actions)
                print(f"Sample sufficiency {label} {scenario}/{rate} complete", flush=True)
    new_runs = pd.DataFrame(run_rows); runs = pd.concat(
        [prior_runs, new_runs], ignore_index=True, sort=False)
    actions = pd.DataFrame(action_rows); sensitivity = pd.concat(
        sensitivity_rows, ignore_index=True)
    performance = _aggregate(runs,
        ["scenario", "arrival_rate_tasks_per_second", "policy"], ALL_METRICS)
    new_task_summary = _aggregate(pd.DataFrame(task_rows),
        ["scenario", "arrival_rate_tasks_per_second", "policy", "task_type"],
        TASK_TYPE_METRICS + ("reorder_selected_count",))
    task_summary = pd.concat([prior_tasks, new_task_summary], ignore_index=True)
    paired_safe = _paired_budget(runs, "safe_heuristic")
    paired_fifo = _paired_budget(runs, "fifo")
    action_distribution = actions.groupby(
        ["decision_budget", "scenario", "arrival_rate_tasks_per_second", "gpu_type"],
        as_index=False).agg(decisions=("action", "size"),
        fifo_rate=("action", lambda x: (x == 0).mean()),
        resnet_batch_rate=("action", lambda x: (x == 1).mean()),
        bert_batch_rate=("action", lambda x: (x == 2).mean()),
        cross_barrier_reorder_rate=("action", lambda x: (x != 0).mean()),
        invalid_action_probability_before_mask=(
            "invalid_action_probability_before_mask", "mean"))
    trends = _trend_table(sensitivity)
    safety_metrics = ("bypassed_task_violation_rate", "p95_bypassed_wait",
                      "max_bypassed_wait", "max_task_wait", "starvation_count")
    performance_metrics = ("slo_goodput", "violation_rate", "p99_e2e",
                           "mean_queue_length")
    safety_by_budget = performance[performance.policy.str.startswith("ppo_")][
        ["scenario", "arrival_rate_tasks_per_second", "policy", "runs"] +
        [column for metric in safety_metrics for column in
         (f"{metric}_mean", f"{metric}_ci95")]]
    performance_by_budget = performance[performance.policy.str.startswith("ppo_")][
        ["scenario", "arrival_rate_tasks_per_second", "policy", "runs"] +
        [column for metric in performance_metrics for column in
         (f"{metric}_mean", f"{metric}_ci95")]]
    critic = training[["decision_budget", "update", "actual_true_decisions",
        "value_loss", "explained_variance", "entropy", "approx_kl",
        "clip_fraction", "gradient_norm"]]
    flags = _flags(trends, paired_safe, paired_fifo)

    budget_join = budget_summary.merge(
        validation[validation.selected][["decision_budget", "actual_true_decisions",
            "validation_return", "validation_slo_goodput", "validation_violation_rate",
            "validation_p99_e2e"]], on="decision_budget", suffixes=("", "_selected"))
    report = "# True-Decision Sample Sufficiency Experiment\n\n## Verdict\n\n"
    report += "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    report += f"""

Only the number of naturally occurring true canonical decisions changes. Reward, observation,
normalization, Actor/Critic, PPO hyperparameters, action mask, simulator, workload and Global
`BatchAwareGreedyFIFO` are frozen. Each budget is trained independently from the same
initialization and natural uniform scenario/rate sampler. Candidates at 90/95/100% of the
budget are selected solely by mean validation episodic return.

## A-B. Samples, events, episodes and validation

{_markdown(budget_join, list(budget_join.columns))}

Every workload seed used by every episode is recorded in `train_seed_manifest.csv`. Reserved
validation `62001-62003`, development-test `63001-63010`, and formal frozen-test
`100001-100010` seeds are excluded.

## C. Critic diagnostics

See `critic_diagnostics.csv`. Diagnosis compares value loss and explained variance at matched
decision budgets without changing Critic structure or loss.

## D-E. Risk sensitivity trend

{_markdown(trends, list(trends.columns))}

The 742-decision reference ResNet delta-P was 1.03 percentage points. Negative-margin FIFO
probability and A100/T4 direction show whether more natural samples teach action-specific risk.

## F-H. Safety and retained performance

`safety_by_budget.csv`, `performance_by_budget.csv`, `paired_safe_heuristic.csv`, and
`paired_fifo.csv` contain all static/combined x 260/280/300 paired results with 95% CIs.
No Batch-ratio target is used in the verdict.

## I-J. Diminishing returns and bottleneck

The final verdict jointly requires improving risk sensitivity, rising FIFO probability at
negative safety margin, decreasing bypass/max-wait gaps, and retaining FIFO net benefit.
If 20k/50k remain unsafe with high negative-margin Reorder, temporal/action-specific credit
is supported rather than automatically changing Reward.

## Stop

No Reward, observation, architecture, mask, simulator, workload, profile, Global Routing,
counterfactual/constrained RL, joint PPO, MSL, or formal test change was made.
"""
    budget_summary.to_csv(output / "decision_budget_summary.csv", index=False)
    training.to_csv(output / "training_curve.csv", index=False)
    critic.to_csv(output / "critic_diagnostics.csv", index=False)
    validation.to_csv(output / "validation_summary.csv", index=False)
    seed_manifest.to_csv(output / "train_seed_manifest.csv", index=False)
    action_distribution.to_csv(output / "action_distribution.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_by_budget.csv", index=False)
    trends.to_csv(output / "sensitivity_trend.csv", index=False)
    safety_by_budget.to_csv(output / "safety_by_budget.csv", index=False)
    performance_by_budget.to_csv(output / "performance_by_budget.csv", index=False)
    paired_safe.to_csv(output / "paired_safe_heuristic.csv", index=False)
    paired_fifo.to_csv(output / "paired_fifo.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    runs.to_csv(output / "evaluation_runs.csv", index=False)
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    write_diagnosis(output)
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
        default="outputs/local_ppo_true_decision_sample_sufficiency")
    args = parser.parse_args(); run_experiment(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
