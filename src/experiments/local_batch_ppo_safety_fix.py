from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.core.queue_control import LocalBatchAction
from src.core.task import Task
from src.experiments.local_batch_ppo_diagnosis import _run_one as run_previous_arm
from src.experiments.reorder_net_benefit_validation import (
    BATCH_METRICS, BYPASS_METRICS, PERFORMANCE_METRICS, QUEUE_METRICS,
    TASK_TYPE_METRICS, PairedQueueSamplingSimulator, _aggregate,
    _measured_action_counts, _queue_metrics, _task_type_rows)
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.local_batch_ppo_safety import (
    SafetyAwareLocalBatchPPOController, SafetyAwareLocalObservationEncoder,
    canonical_action_mask, load_safety_checkpoint)
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.rl.local_batch_ppo_safety_trainer import SafetyLocalBatchPPOTrainer
from src.workload.generator import generate_workload_trace


SCENARIOS = ("static", "combined")
PRIMARY_RATES = (260, 280, 300)
ARRIVAL_RATES = PRIMARY_RATES + (320,)
VALIDATION_SEEDS = (62001, 62002, 62003)
TEST_SEEDS = tuple(range(63001, 63011))
T95_N10 = 2.262
ALL_METRICS = tuple(dict.fromkeys(
    PERFORMANCE_METRICS + BATCH_METRICS + QUEUE_METRICS + BYPASS_METRICS))
KEY_COMPARISON_METRICS = (
    "slo_goodput", "violation_rate", "p99_e2e", "mean_queue_length",
    "bypassed_task_violation_rate", "max_task_wait", "p95_bypassed_wait",
    "max_bypassed_wait", "starvation_count")


def _run_new(config, scenario, rate, seed, model, sampling_seed):
    duration = float(config["experiment"]["warmup_s"] +
                     config["experiment"]["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], seed)
    network, compute = build_scenario(
        config, scenario, seed + 200000,
        {"network": [8.0, 16.0], "compute": [8.0, 16.0]})[:2]
    controller = SafetyAwareLocalBatchPPOController(
        config, model, deterministic=False, sampling_seed=sampling_seed,
        episode_horizon_s=duration)
    simulator = PairedQueueSamplingSimulator(
        config, workload, BatchAwareGreedyFIFO(), network, compute,
        queue_control_mode="batch_reorder", heuristic=controller)
    result = simulator.run(rate, None, 180.0, scenario)
    audit = pd.DataFrame(simulator.audit_rows)
    measured_audit = audit[audit.measurement_relevant].copy()
    samples = pd.DataFrame(simulator.queue_samples)
    action = _measured_action_counts(simulator, measured_audit)
    queue = _queue_metrics(measured_audit, samples)
    metadata = {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
                "environment_seed": seed, "policy": "safety_ppo",
                "condition": "STRESS_POINT" if rate == 320 else "PRIMARY"}
    run = {**result.summary, **metadata, **action, **queue,
           "batch4_count": result.summary["batchB_count"],
           "episodic_return": (-float(config["reward"]["alpha"]) * result.holding_cost
                               -float(config["reward"]["beta"]) * result.deadline_misses)}
    task_rows = _task_type_rows(
        result, metadata, float(config["experiment"]["measurement_s"]))
    measured_ids = {task.task_id for task in simulator.tasks if task.measurement_eligible}
    selected = {"resnet": 0, "bert": 0}
    for trace in simulator.local_decision_trace:
        if not any(task_id in measured_ids for task_id in trace["execution_unit"]):
            continue
        if trace["action"] == "RESNET_BATCH": selected["resnet"] += 1
        if trace["action"] == "BERT_BATCH": selected["bert"] += 1
    for row in task_rows:
        row["reorder_selected_count"] = selected[row["task_type"]]

    action_rows, risk_rows = [], []
    for record, audit_row in zip(controller.records, simulator.audit_rows):
        if not audit_row["measurement_relevant"]:
            continue
        if record.true_decision:
            action_rows.append({**metadata, "node_id": record.node_id,
                "gpu_type": record.gpu_type, "action": record.action,
                "fifo_probability": record.probabilities[0],
                "resnet_probability": record.probabilities[1],
                "bert_probability": record.probabilities[2],
                "invalid_action_probability_before_mask":
                    record.invalid_action_probability_before_mask,
                "cross_barrier": bool(audit_row["cross_barrier_batch_available"])})
            risk_rows.append({**metadata, "time": record.time,
                "node_id": record.node_id, "gpu_type": record.gpu_type,
                "action": record.action,
                **{f"{kind}_{key}": value for kind, block in record.risks.items()
                   for key, value in block.items()
                   if key not in ("selected_task_ids", "bypassed_task_ids", "action", "task_type")}})
    measured_records = [record for record, row in zip(controller.records, simulator.audit_rows)
                        if row["measurement_relevant"]]
    true_count = sum(record.true_decision for record in measured_records)
    epoch = {**metadata, "total_gpu_ready_events": len(measured_records),
             "forced_single_action_events": len(measured_records) - true_count,
             "semantically_duplicate_action_events": sum(
                 record.semantically_duplicate_action_event for record in measured_records),
             "true_local_ppo_decision_events": true_count,
             "true_decision_fraction": true_count / max(len(measured_records), 1)}
    return run, task_rows, action_rows, risk_rows, epoch


def _paired(runs: pd.DataFrame, baseline: str) -> pd.DataFrame:
    keys = ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]
    indexed = runs.set_index(keys + ["policy"]); raw = []
    for key in runs[keys].drop_duplicates().itertuples(index=False, name=None):
        new = indexed.loc[key + ("safety_ppo",)]
        base = indexed.loc[key + (baseline,)]
        for metric in KEY_COMPARISON_METRICS:
            raw.append({**dict(zip(keys, key)), "metric": metric,
                        "new_value": float(new[metric]),
                        "baseline_value": float(base[metric]),
                        "paired_difference": float(new[metric] - base[metric])})
    rows = []
    for key, group in pd.DataFrame(raw).groupby(
            ["scenario", "arrival_rate_tasks_per_second", "metric"], sort=False):
        mean = float(group.paired_difference.mean())
        std = float(group.paired_difference.std(ddof=1)); ci = T95_N10 * std / np.sqrt(10)
        rows.append({"scenario": key[0], "arrival_rate_tasks_per_second": key[1],
            "metric": key[2], "pairs": len(group),
            "baseline_mean": float(group.baseline_value.mean()),
            "new_mean": float(group.new_value.mean()),
            "mean_paired_difference": mean, "ci95_paired_difference": ci,
            "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _validation_fn(config, output):
    distributions = []
    def evaluate(model, checkpoint_rollout):
        rows = []
        for scenario in SCENARIOS:
            for index, rate in enumerate(PRIMARY_RATES):
                run, _, actions, _, _ = _run_new(
                    config, scenario, rate, VALIDATION_SEEDS[index], model,
                    72000 + index + (100 if scenario == "combined" else 0))
                rows.append(run)
                frame = pd.DataFrame(actions)
                if len(frame):
                    distributions.append({"checkpoint_rollout": checkpoint_rollout,
                        "scenario": scenario, "arrival_rate_tasks_per_second": rate,
                        "decisions": len(frame), "fifo_rate": float((frame.action == 0).mean()),
                        "resnet_batch_rate": float((frame.action == 1).mean()),
                        "bert_batch_rate": float((frame.action == 2).mean()),
                        "invalid_action_probability_before_mask": float(
                            frame.invalid_action_probability_before_mask.mean())})
        pd.DataFrame(distributions).to_csv(
            output / "validation_true_decision_distribution.csv", index=False)
        frame = pd.DataFrame(rows)
        return {"checkpoint_rollout": checkpoint_rollout,
            "validation_return": float(frame.episodic_return.mean()),
            "validation_slo_goodput": float(frame.slo_goodput.mean()),
            "validation_violation_rate": float(frame.violation_rate.mean()),
            "validation_p99_e2e": float(frame.p99_e2e.mean())}
    return evaluate


def _task(task_id, kind, sequence, now, slack, wait=.02):
    slo = .15 if kind == "resnet" else .25
    value = Task(task_id, kind, now + slack - slo, slo)
    value.node_arrival_time = now - wait; value.queue_enter_time = now - wait
    value.original_fifo_sequence_number = sequence
    return value


def _controlled(config, model, pattern, slacks, gpu="A100", name="case"):
    simulator = PairedQueueSamplingSimulator(
        config, [], BatchAwareGreedyFIFO(), [], [], queue_control_mode="batch_reorder",
        heuristic=None)
    index = next(i for i, node in enumerate(simulator.nodes) if node.gpu_type == gpu)
    simulator.env.run(until=1.0); now = float(simulator.env.now)
    simulator.nodes[index].queue = deque(_task(
        f"{kind[0].upper()}{position}", kind, position, now, slacks[position])
        for position, kind in enumerate(pattern))
    encoder = SafetyAwareLocalObservationEncoder(config)
    observation = simulator.local_observation(index)
    state, risks = encoder.encode_actor(observation, simulator, index, 25.0)
    canonical, info = canonical_action_mask(simulator, index)
    with torch.no_grad():
        raw = torch.softmax(model.actor(torch.as_tensor(state).unsqueeze(0)), -1).squeeze(0)
        probs = model.distribution(torch.as_tensor(state).unsqueeze(0),
            torch.as_tensor(canonical).unsqueeze(0)).probs.squeeze(0)
    row = {"test": name, "gpu_type": gpu,
        "physical_action_mask": str(info["physical_action_mask"]),
        "canonical_action_mask": str(info["canonical_action_mask"]),
        "fifo_probability": float(probs[0]), "resnet_probability": float(probs[1]),
        "bert_probability": float(probs[2]),
        "invalid_action_probability_before_mask": float(
            raw[~torch.as_tensor(canonical)].sum()),
        "executed_action": int(probs.argmax())}
    for kind, block in risks.items():
        for key, value in block.items():
            if key not in ("selected_task_ids", "bypassed_task_ids", "action", "task_type"):
                row[f"{kind}_{key}"] = value
    return row


def _sensitivity(config, model):
    rows = []
    pattern = ["resnet", "bert", "resnet", "resnet", "resnet"]
    for slack in (.18, .10, .06, .03, .01):
        rows.append(_controlled(config, model, pattern,
            [.18, slack, .18, .18, .18], name=f"A_B_resnet_slack_{slack:.2f}"))
    multi = ["resnet", "bert", "bert", "resnet", "resnet", "resnet"]
    rows.append(_controlled(config, model, multi, [.18] * 6,
                            name="C_multi_safe"))
    rows.append(_controlled(config, model, multi, [.18, .18, .01, .18, .18, .18],
                            name="C_multi_one_risky"))
    bert = ["bert", "resnet", "bert", "bert", "bert"]
    rows.append(_controlled(config, model, bert, [.18] * 5, name="D_bert_safe"))
    rows.append(_controlled(config, model, bert, [.18, .01, .18, .18, .18],
                            name="D_bert_risky"))
    rows.append(_controlled(config, model, pattern, [.18] * 5,
                            gpu="A100", name="E_gpu_A100"))
    rows.append(_controlled(config, model, pattern, [.18] * 5,
                            gpu="T4", name="E_gpu_T4"))
    both = ["resnet", "bert"] * 4
    rows.append(_controlled(config, model, both, [.18] * 8,
                            name="F_both_batches"))
    return pd.DataFrame(rows)


def _flags(previous, fifo, safe, sensitivity, task_summary, action_distribution):
    primary_prev = previous[previous.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    primary_fifo = fifo[fifo.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    primary_safe = safe[safe.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    slack = sensitivity[sensitivity.test.str.startswith("A_B_")].sort_values(
        "resnet_min_post_action_slack", ascending=False)
    slack_drop = float(slack.resnet_probability.iloc[0] - slack.resnet_probability.iloc[-1])
    multi = sensitivity[sensitivity.test.str.startswith("C_")].set_index("test")
    bert = sensitivity[sensitivity.test.str.startswith("D_")].set_index("test")
    gpu = sensitivity[sensitivity.test.str.startswith("E_")].set_index("test")
    representation = bool(
        slack_drop > .02
        and multi.loc["C_multi_one_risky", "resnet_probability"] <
            multi.loc["C_multi_safe", "resnet_probability"]
        and bert.loc["D_bert_risky", "bert_probability"] <
            bert.loc["D_bert_safe", "bert_probability"]
        and gpu.loc["E_gpu_T4", "resnet_probability"] <
            gpu.loc["E_gpu_A100", "resnet_probability"])
    tail_bad = primary_safe[(primary_safe.metric == "max_task_wait") &
                            (primary_safe.ci95_lower > 0)]
    starvation_bad = primary_safe[(primary_safe.metric == "starvation_count") &
                                  (primary_safe.ci95_lower > 0)]
    bypass_prev = primary_prev[primary_prev.metric == "bypassed_task_violation_rate"]
    bypass_improved = bool((bypass_prev.mean_paired_difference < 0).sum() >= 4 and
                           (bypass_prev.ci95_upper < 0).any())
    reorder_rate = 1.0 - float(action_distribution.fifo_head_rate.mean())
    current_tasks = task_summary[(task_summary.policy == "safety_ppo") &
        task_summary.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    fifo_tasks = task_summary[(task_summary.policy == "fifo") &
        task_summary.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    task = current_tasks.merge(fifo_tasks,
        on=["scenario", "arrival_rate_tasks_per_second", "task_type"],
        suffixes=("_new", "_fifo"))
    sacrifice = bool((task.violation_rate_mean_new > task.violation_rate_mean_fifo).sum() >= 3)
    safe_flag = bool(len(tail_bad) < 2 and bypass_improved and reorder_rate > .05
                     and not sacrifice and len(starvation_bad) < 2
                     and representation)
    directions = {"slo_goodput": 1, "violation_rate": -1,
                  "p99_e2e": -1, "mean_queue_length": -1}
    good = []
    for metric, direction in directions.items():
        cells = primary_fifo[primary_fifo.metric == metric]
        signed = direction * cells.mean_paired_difference
        good.append((signed > 0).sum() >= 4 and
                    ((signed - cells.ci95_paired_difference) > 0).any())
    retains = bool(all(good))
    harms = 0
    for metric, direction in {**directions, "max_task_wait": -1,
                              "starvation_count": -1}.items():
        cells = primary_safe[primary_safe.metric == metric]
        harms += int(((direction * cells.mean_paired_difference
                      + cells.ci95_paired_difference) < 0).sum())
    competitive = harms <= 2
    high_risk_reorder = bool(slack.resnet_probability.iloc[-1] > 0.5)
    possible_credit = bool(not safe_flag and high_risk_reorder and len(tail_bad) >= 2)
    return {"LOCAL_PPO_SAFETY_REPRESENTATION_WORKS": representation,
            "LOCAL_PPO_SAFE": safe_flag,
            "LOCAL_PPO_RETAINS_NET_BENEFIT": retains,
            "LOCAL_PPO_COMPETITIVE_WITH_SAFE_HEURISTIC": competitive,
            "POSSIBLE_TEMPORAL_CREDIT_ASSIGNMENT_LIMITATION": possible_credit,
            "READY_FOR_JOINT_ROUTING_QUEUE_RL": bool(
                representation and safe_flag and retains and competitive)}


def _markdown(frame, columns):
    selected = frame[columns]
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in values) + " |")
    return "\n".join(lines)


def run_experiment(config, output_dir="outputs/local_batch_ppo_safety_fix"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0
    cfg["experiment"]["measurement_s"] = 20.0
    trainer = SafetyLocalBatchPPOTrainer(cfg)
    trainer.train(output, _validation_fn(cfg, output))
    model = load_safety_checkpoint(cfg, output / "best_validation.pt")

    previous_output = Path("outputs/local_batch_ppo_diagnosis")
    old_runs = pd.read_csv(previous_output / "evaluation_runs.csv")
    old_runs["policy"] = old_runs.policy.replace({"local_ppo": "previous_ppo"})
    old_task_summary = pd.read_csv(previous_output / "task_type_summary.csv")
    old_task_summary["policy"] = old_task_summary.policy.replace({"local_ppo": "previous_ppo"})
    new_runs, new_tasks, actions, risks, epochs = [], [], [], [], []
    for scenario in SCENARIOS:
        for rate in ARRIVAL_RATES:
            for seed in TEST_SEEDS:
                run, task, action, risk, epoch = _run_new(
                    cfg, scenario, rate, seed, model, seed + 300000)
                new_runs.append(run); new_tasks.extend(task); actions.extend(action)
                risks.extend(risk); epochs.append(epoch)
            print(f"Safety Local PPO evaluation {scenario}/{rate} complete", flush=True)
    new_runs = pd.DataFrame(new_runs); new_tasks = pd.DataFrame(new_tasks)
    actions = pd.DataFrame(actions); risks = pd.DataFrame(risks); epochs = pd.DataFrame(epochs)
    runs = pd.concat([old_runs, new_runs], ignore_index=True, sort=False)
    policy_summary = _aggregate(
        runs, ["scenario", "arrival_rate_tasks_per_second", "policy"], ALL_METRICS)
    new_task_summary = _aggregate(new_tasks,
        ["scenario", "arrival_rate_tasks_per_second", "policy", "task_type"],
        TASK_TYPE_METRICS + ("reorder_selected_count",))
    task_summary = pd.concat([old_task_summary, new_task_summary], ignore_index=True)
    previous_pairs = _paired(runs, "previous_ppo")
    fifo_pairs = _paired(runs, "fifo")
    safe_pairs = _paired(runs, "safe_heuristic")
    action_distribution = actions.groupby(
        ["scenario", "arrival_rate_tasks_per_second", "gpu_type"], as_index=False).agg(
        decisions=("action", "size"), fifo_head_rate=("action", lambda x: (x == 0).mean()),
        resnet_batch_rate=("action", lambda x: (x == 1).mean()),
        bert_batch_rate=("action", lambda x: (x == 2).mean()),
        invalid_action_probability_before_mask=(
            "invalid_action_probability_before_mask", "mean"))
    cross = actions[actions.cross_barrier].groupby(
        ["scenario", "arrival_rate_tasks_per_second", "gpu_type"], as_index=False).agg(
        decisions=("action", "size"), fifo_rate=("action", lambda x: (x == 0).mean()),
        reorder_rate=("action", lambda x: (x != 0).mean()))
    previous_transitions = len(pd.read_csv(
        previous_output / "training_local_decisions.csv.gz"))
    training = pd.read_csv(output / "training_curve.csv")
    decision_summary = _aggregate(epochs,
        ["scenario", "arrival_rate_tasks_per_second"],
        ("total_gpu_ready_events", "forced_single_action_events",
         "semantically_duplicate_action_events", "true_local_ppo_decision_events",
         "true_decision_fraction"))
    decision_summary["previous_training_transition_count"] = previous_transitions
    decision_summary["new_training_transition_count"] = int(training.rollout_steps.sum())
    sensitivity = _sensitivity(cfg, model)
    flags = _flags(previous_pairs, fifo_pairs, safe_pairs, sensitivity,
                   task_summary, action_distribution)
    safety_summary = policy_summary[[column for column in policy_summary.columns
        if any(key in column for key in ("bypass", "starvation", "max_task_wait"))
        or column in ("scenario", "arrival_rate_tasks_per_second", "policy", "runs")]]
    primary_prev = previous_pairs[previous_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    primary_safe = safe_pairs[safe_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    slack = sensitivity[sensitivity.test.str.startswith("A_B_")].sort_values(
        "resnet_min_post_action_slack", ascending=False)
    report = "# Local PPO Safety Representation + Decision-Epoch Fix\n\n## Verdict\n\n"
    report += "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    report += f"""

## What changed

Global routing, physical actions/executor, Reward, CT-GAE, profiles, workload, SLO and
topology are frozen. Actor input is 40 values: the prior 24 plus two eight-value candidate
risk blocks. Time-like risk features use seconds divided by max SLO and clip to [-3, 3];
wait/service clip to [0, 3]. No-bypass slack uses the documented +3 safe sentinel.

Train seeds are `61001-61024`, validation seeds `{list(VALIDATION_SEEDS)}`, and development
test seeds `63001-63010`. Checkpoint selection remains mean validation episodic return.

## A-B. Decision cleanup and invalid mass

{_markdown(decision_summary, list(decision_summary.columns))}

Previous training transitions: {previous_transitions}. New true training transitions:
{int(training.rollout_steps.sum())}. Forced and semantically duplicate GPU-ready events
never called Actor and never created policy transitions; their reward remained in the interval
between consecutive true decisions.

Mean pre-mask invalid mass over true evaluation decisions is
{action_distribution.invalid_action_probability_before_mask.mean():.2%}, versus 94.67% in
the previous all-event policy.

## C-E. Controlled risk sensitivity

{_markdown(sensitivity, list(sensitivity.columns))}

Across the ResNet slack sweep, Batch probability changes by
{(slack.resnet_probability.iloc[0] - slack.resnet_probability.iloc[-1]):.2%}; the previous
change was about 1 percentage point. Multi-bypass, BERT symmetry, A100/T4 and dual-action
rows above expose the action-specific service, saving and post-action safety margins directly.

## F-I. New PPO minus Previous PPO (paired mean +/- 95% CI)

{_markdown(primary_prev, ['scenario','arrival_rate_tasks_per_second','metric',
'mean_paired_difference','ci95_paired_difference'])}

## H. New PPO minus Safe Heuristic

{_markdown(primary_safe, ['scenario','arrival_rate_tasks_per_second','metric',
'mean_paired_difference','ci95_paired_difference'])}

## J. Net-benefit interpretation

See `paired_fifo.csv` for all primary and stress cells. Success is based on paired effects,
continuous 260/280/300 trends, task-type results and controlled sensitivity, not a fixed
bypass-violation threshold or Batch ratio.

## Stop

This round stops here. No Reward or mask safety rule was added, and no Global PPO, joint
training, counterfactual credit, constrained RL, MSL, or formal frozen-test evaluation ran.
"""
    epochs.to_csv(output / "decision_epoch_runs.csv", index=False)
    decision_summary.to_csv(output / "decision_epoch_summary.csv", index=False)
    action_distribution.to_csv(output / "true_decision_action_distribution.csv", index=False)
    cross.to_csv(output / "cross_barrier_true_decision_distribution.csv", index=False)
    risks.to_csv(output / "risk_feature_examples.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_tests.csv", index=False)
    policy_summary.to_csv(output / "policy_summary.csv", index=False)
    previous_pairs.to_csv(output / "paired_previous_ppo.csv", index=False)
    fifo_pairs.to_csv(output / "paired_fifo.csv", index=False)
    safe_pairs.to_csv(output / "paired_safe_heuristic.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    safety_summary.to_csv(output / "bypass_safety_summary.csv", index=False)
    runs.to_csv(output / "evaluation_runs.csv", index=False)
    actions.to_csv(output / "true_decision_actions.csv.gz", index=False, compression="gzip")
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/local_batch_ppo_safety_fix")
    args = parser.parse_args(); run_experiment(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
