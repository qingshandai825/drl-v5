from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.reorder_net_benefit_validation import (
    ARRIVAL_RATES, PRIMARY_RATES, SCENARIOS, BYPASS_METRICS, BATCH_METRICS,
    PERFORMANCE_METRICS, QUEUE_METRICS, PairedQueueSamplingSimulator,
    _aggregate, _measured_action_counts, _queue_metrics, _task_type_rows,
)
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.local_batch_ppo import (
    LocalBatchPPOController, LocalObservationEncoder, load_local_checkpoint,
)
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic
from src.rl.local_batch_ppo_trainer import LocalBatchPPOTrainer
from src.workload.trace import generate_workload_trace


VALIDATION_SEEDS = (62001, 62002, 62003)
TEST_SEEDS = tuple(range(63001, 63011))
CONTROLLERS = ("fifo", "safe_heuristic", "local_ppo")


def _run_one(config, scenario, rate, seed, controller_name, model=None,
             sampling_seed=0):
    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"], config["workload"]["slo_s"], seed)
    network, compute = build_scenario(
        config, scenario, seed + 200000,
        {"network": [8.0, 16.0], "compute": [8.0, 16.0]})[:2]
    if controller_name == "fifo":
        local, mode = None, "fifo"
    elif controller_name == "safe_heuristic":
        local, mode = SafeBatchReorderHeuristic(), "batch_reorder"
    else:
        local, mode = LocalBatchPPOController(
            config, model, deterministic=False, sampling_seed=sampling_seed,
            episode_horizon_s=duration), "batch_reorder"
    simulator = PairedQueueSamplingSimulator(
        config, workload, BatchAwareGreedyFIFO(), network, compute,
        queue_control_mode=mode, heuristic=local)
    result = simulator.run(rate, None, 180.0, scenario)
    decisions = pd.DataFrame(simulator.audit_rows)
    decisions = decisions[decisions.measurement_relevant].copy()
    samples = pd.DataFrame(simulator.queue_samples)
    action = _measured_action_counts(simulator, decisions)
    queue = _queue_metrics(decisions, samples)
    metadata = {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
                "environment_seed": seed, "policy": controller_name,
                "condition": "STRESS_POINT" if rate == 320 else "PRIMARY"}
    run = {**result.summary, **metadata, **action, **queue,
           "batch4_count": result.summary["batchB_count"],
           "episodic_return": (-float(config["reward"]["alpha"]) * result.holding_cost
                               -float(config["reward"]["beta"]) * result.deadline_misses)}
    task_rows = _task_type_rows(result, metadata, float(config["experiment"]["measurement_s"]))
    measured_ids = {task.task_id for task in simulator.tasks if task.measurement_eligible}
    selected = {"resnet": 0, "bert": 0}
    for trace in simulator.local_decision_trace:
        if not any(task_id in measured_ids for task_id in trace["execution_unit"]):
            continue
        if trace["action"] == "RESNET_BATCH": selected["resnet"] += 1
        if trace["action"] == "BERT_BATCH": selected["bert"] += 1
    for row in task_rows:
        row["reorder_selected_count"] = selected[row["task_type"]]
    action_rows = []
    if controller_name == "local_ppo":
        records = local.records
        for index, record in enumerate(records):
            if index >= len(simulator.audit_rows): break
            audit = simulator.audit_rows[index]
            if not audit["measurement_relevant"]: continue
            action_rows.append({**metadata, "gpu_type": record.gpu_type,
                "cross_barrier": bool(audit["cross_barrier_batch_available"]),
                "action": record.action, "fifo_probability": record.probabilities[0],
                "resnet_probability": record.probabilities[1],
                "bert_probability": record.probabilities[2],
                "invalid_action_probability_before_mask":
                    record.invalid_action_probability_before_mask})
    return run, task_rows, action_rows


def _paired(frame: pd.DataFrame, baseline: str, metrics) -> pd.DataFrame:
    keys = ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]
    indexed = frame.set_index(keys + ["policy"]); raw = []
    for key in frame[keys].drop_duplicates().itertuples(index=False, name=None):
        ppo = indexed.loc[key + ("local_ppo",)]; base = indexed.loc[key + (baseline,)]
        for metric in metrics:
            raw.append({**dict(zip(keys, key)), "metric": metric,
                        "paired_difference": float(ppo[metric] - base[metric])})
    raw = pd.DataFrame(raw); rows = []
    for keys_value, group in raw.groupby(
            ["scenario", "arrival_rate_tasks_per_second", "metric"], sort=False):
        mean = float(group.paired_difference.mean())
        std = float(group.paired_difference.std(ddof=1)); ci = 2.262 * std / np.sqrt(10)
        rows.append({"scenario": keys_value[0], "arrival_rate_tasks_per_second": keys_value[1],
                     "metric": keys_value[2], "pairs": len(group),
                     "mean_paired_difference": mean, "ci95_paired_difference": ci,
                     "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _validation_fn(config, output):
    distribution_rows = []
    def evaluate(model, checkpoint_rollout):
        rows, actions = [], []
        for scenario in SCENARIOS:
            for index, rate in enumerate(PRIMARY_RATES):
                run, _, local_actions = _run_one(
                    config, scenario, rate, VALIDATION_SEEDS[index], "local_ppo", model,
                    sampling_seed=72000 + index + (100 if scenario == "combined" else 0))
                rows.append(run); actions.extend(local_actions)
        action_frame = pd.DataFrame(actions)
        grouped = action_frame.groupby(
            ["scenario", "arrival_rate_tasks_per_second", "gpu_type"], dropna=False)
        for keys, group in grouped:
            distribution_rows.append({
                "checkpoint_rollout": checkpoint_rollout,
                "scenario": keys[0], "arrival_rate_tasks_per_second": keys[1],
                "gpu_type": keys[2], "decisions": len(group),
                "fifo_rate": float((group.action == 0).mean()),
                "resnet_batch_rate": float((group.action == 1).mean()),
                "bert_batch_rate": float((group.action == 2).mean()),
                "cross_barrier_rate": float(group.cross_barrier.mean()),
                "invalid_action_probability_before_mask": float(
                    group.invalid_action_probability_before_mask.mean())})
        pd.DataFrame(distribution_rows).to_csv(
            output / "validation_action_distribution.csv", index=False)
        frame = pd.DataFrame(rows)
        return {"checkpoint_rollout": checkpoint_rollout,
                "validation_return": float(frame.episodic_return.mean()),
                "validation_slo_goodput": float(frame.slo_goodput.mean()),
                "validation_violation_rate": float(frame.violation_rate.mean()),
                "validation_p99_e2e": float(frame.p99_e2e.mean())}
    return evaluate


def _probabilities(model, encoder, simulator, observation, mask):
    state = torch.as_tensor(encoder.encode_actor(
        observation, simulator, 0, 25.0)).unsqueeze(0)
    with torch.no_grad():
        logits = model.actor(state); raw = torch.softmax(logits, -1).squeeze(0)
        masked = model.distribution(state, torch.as_tensor(mask).unsqueeze(0)).probs.squeeze(0)
    return raw.numpy(), masked.numpy()


def _sensitivity(config, model):
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    simulator = PairedQueueSamplingSimulator(
        cfg, [], BatchAwareGreedyFIFO(), [], [], queue_control_mode="batch_reorder",
        heuristic=None)
    encoder = LocalObservationEncoder(cfg)
    base = {"waiting_resnet_count": 2, "waiting_bert_count": 1,
            "oldest_resnet_wait": .02, "oldest_bert_wait": .02,
            "minimum_resnet_slack": .08, "minimum_bert_slack": .12,
            "fifo_head_type": "resnet", "fifo_head_wait": .02,
            "fifo_head_slack": .08, "resnet_batch_available": False,
            "bert_batch_available": False, "gpu_type": "A100",
            "slowdown_factor": 1.0, "current_time": 10.0}
    cases = [("A_no_opportunity", base, [True, False, False])]
    safe = {**base, "waiting_resnet_count": 4,
            "resnet_batch_available": True, "minimum_bert_slack": .18}
    cases.append(("B_safe_resnet", safe, [True, True, False]))
    for slack in (.18, .10, .06, .03, .01):
        cases.append((f"C_resnet_bypass_risk_{slack:.2f}",
                      {**safe, "minimum_bert_slack": slack}, [True, True, False]))
    bert = {**base, "waiting_resnet_count": 1, "waiting_bert_count": 4,
            "bert_batch_available": True, "fifo_head_type": "bert",
            "minimum_resnet_slack": .18}
    cases.append(("D_safe_bert", bert, [True, False, True]))
    cases.extend([("E_gpu_A100", safe, [True, True, False]),
                  ("E_gpu_T4", {**safe, "gpu_type": "T4"}, [True, True, False])])
    rows = []
    for name, observation, mask in cases:
        raw, masked = _probabilities(model, encoder, simulator, observation, mask)
        rows.append({"test": name, "gpu_type": observation["gpu_type"],
                     "minimum_bypassed_slack": observation.get("minimum_bert_slack"),
                     "fifo_probability": masked[0], "resnet_probability": masked[1],
                     "bert_probability": masked[2], "raw_fifo_probability": raw[0],
                     "raw_resnet_probability": raw[1], "raw_bert_probability": raw[2],
                     "executed_action": int(masked.argmax()),
                     "invalid_action_probability_before_mask": float(raw[~np.asarray(mask)].sum())})
    return pd.DataFrame(rows)


def _decision_flags(fifo_pairs, heuristic_pairs, actions, sensitivity, task_summary):
    primary_fifo = fifo_pairs[fifo_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    def benefit(frame, metric, direction):
        cells = frame[frame.metric == metric]
        signed = direction * cells.mean_paired_difference
        return bool((signed > 0).sum() >= 4 and
                    ((signed - cells.ci95_paired_difference) > 0).any())
    beats_fifo = any(benefit(primary_fifo, metric, direction) for metric, direction in
                     (("slo_goodput", 1), ("violation_rate", -1),
                      ("p99_e2e", -1), ("mean_queue_length", -1)))
    primary_h = heuristic_pairs[heuristic_pairs.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    harm = 0
    for metric, direction in (("slo_goodput", 1), ("violation_rate", -1),
                              ("p99_e2e", -1), ("mean_queue_length", -1)):
        cells = primary_h[primary_h.metric == metric]
        harm += int(((direction * cells.mean_paired_difference
                      + cells.ci95_paired_difference) < 0).sum())
    competitive = harm <= 2
    ppo = task_summary[task_summary.policy == "local_ppo"]
    starvation = primary_fifo[primary_fifo.metric == "starvation_count"]
    safe = bool(len(starvation) and (starvation.ci95_upper <= 0).all())
    task_primary = task_summary[
        task_summary.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    violation = task_primary.pivot_table(
        index=["scenario", "arrival_rate_tasks_per_second", "task_type"],
        columns="policy", values="violation_rate_mean")
    safe = safe and bool((violation["local_ppo"] <= violation["fifo"]).all())
    tail_wait = primary_h[primary_h.metric == "max_task_wait"]
    safe = safe and bool(len(tail_wait) and not (tail_wait.ci95_lower > 0).any())
    cross = actions[actions.cross_barrier]
    action_learning = bool(len(cross) and (cross.action != 0).mean() > 0.05)
    b = sensitivity[sensitivity.test == "B_safe_resnet"].iloc[0]
    d = sensitivity[sensitivity.test == "D_safe_bert"].iloc[0]
    risks = sensitivity[sensitivity.test.str.startswith("C_")].sort_values(
        "minimum_bypassed_slack", ascending=False)
    risk_response = bool(risks.resnet_probability.iloc[-1] <= risks.resnet_probability.iloc[0])
    learns = bool(action_learning and b.resnet_probability > 0 and
                  d.bert_probability > 0 and risk_response)
    return {"LOCAL_PPO_LEARNS_REORDER": learns, "LOCAL_PPO_SAFE": safe,
            "LOCAL_PPO_BEATS_FIFO": beats_fifo,
            "LOCAL_PPO_COMPETITIVE_WITH_SAFE_HEURISTIC": competitive,
            "READY_FOR_JOINT_ROUTING_QUEUE_RL": bool(learns and safe and beats_fifo and competitive)}


def _markdown(frame, columns):
    selected = frame[columns]; lines = ["| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in selected.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in values) + " |")
    return "\n".join(lines)


def run_diagnosis(config, output_dir="outputs/local_batch_ppo_diagnosis"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True; cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0; cfg["experiment"]["measurement_s"] = 20.0
    trainer = LocalBatchPPOTrainer(cfg)
    trainer.train(output, _validation_fn(cfg, output))
    model = load_local_checkpoint(cfg, output / "best_validation.pt")
    runs, task_rows, action_rows = [], [], []
    for scenario in SCENARIOS:
        for rate in ARRIVAL_RATES:
            for seed in TEST_SEEDS:
                for controller in CONTROLLERS:
                    run, tasks, actions = _run_one(
                        cfg, scenario, rate, seed, controller, model,
                        sampling_seed=seed + 300000)
                    runs.append(run); task_rows.extend(tasks); action_rows.extend(actions)
            print(f"Local PPO evaluation {scenario}/{rate} complete", flush=True)
    runs = pd.DataFrame(runs); tasks = pd.DataFrame(task_rows); actions = pd.DataFrame(action_rows)
    metrics = tuple(dict.fromkeys(PERFORMANCE_METRICS + QUEUE_METRICS +
                                  BATCH_METRICS + BYPASS_METRICS))
    policy = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second", "policy"], metrics)
    task_summary = _aggregate(tasks, ["scenario", "arrival_rate_tasks_per_second",
                                      "policy", "task_type"],
        ["completed_tasks", "violation_rate", "slo_goodput", "p95_e2e", "p99_e2e",
         "tasks_processed_in_batch_ratio", "bypassed_task_count",
         "bypassed_task_violation_rate", "mean_waiting_time", "reorder_selected_count"])
    fifo_pairs = _paired(runs, "fifo", metrics)
    heuristic_pairs = _paired(runs, "safe_heuristic", metrics)
    action_distribution = actions.groupby(
        ["scenario", "arrival_rate_tasks_per_second", "gpu_type"], as_index=False).agg(
        decisions=("action", "size"), fifo_head_rate=("action", lambda x: (x == 0).mean()),
        resnet_batch_rate=("action", lambda x: (x == 1).mean()),
        bert_batch_rate=("action", lambda x: (x == 2).mean()),
        invalid_action_probability_before_mask=("invalid_action_probability_before_mask", "mean"))
    cross_actions = actions[actions.cross_barrier].groupby(
        ["scenario", "arrival_rate_tasks_per_second", "gpu_type"], as_index=False).agg(
        decisions=("action", "size"), fifo_head_rate=("action", lambda x: (x == 0).mean()),
        resnet_batch_rate=("action", lambda x: (x == 1).mean()),
        bert_batch_rate=("action", lambda x: (x == 2).mean()),
        mean_fifo_probability=("fifo_probability", "mean"),
        mean_resnet_probability=("resnet_probability", "mean"),
        mean_bert_probability=("bert_probability", "mean"))
    sensitivity = _sensitivity(cfg, model)
    flags = _decision_flags(fifo_pairs, heuristic_pairs, actions, sensitivity, task_summary)
    safety = policy[[column for column in policy.columns if any(
        key in column for key in ("bypass", "starvation", "max_task_wait"))
        or column in ("scenario", "arrival_rate_tasks_per_second", "policy", "runs")]]
    key_pairs = fifo_pairs[fifo_pairs.metric.isin(
        ["slo_goodput", "violation_rate", "p99_e2e", "mean_queue_length",
         "starvation_count"])]
    key_h = heuristic_pairs[heuristic_pairs.metric.isin(
        ["slo_goodput", "violation_rate", "p99_e2e", "mean_queue_length",
         "starvation_count"])]
    report = f"""# Local Batch-Reorder PPO Training Diagnosis

## Verdict

""" + "\n".join(f"- `{key} = {value}`" for key, value in flags.items()) + f"""

Global routing is frozen to `BatchAwareGreedyFIFO`; only the three-action local controller
is learned. Reward remains Holding Cost + Deadline Miss with continuous-time GAE.

Seed split is strict and disjoint: train `61001-61024`, validation `{list(VALIDATION_SEEDS)}`,
development-test `63001-63010`. Checkpoint selection uses mean validation episodic return only.

## PPO minus FIFO (paired mean ± 95% CI)

{_markdown(key_pairs, ['scenario','arrival_rate_tasks_per_second','metric','mean_paired_difference','ci95_paired_difference'])}

## PPO minus Safe Heuristic

{_markdown(key_h, ['scenario','arrival_rate_tasks_per_second','metric','mean_paired_difference','ci95_paired_difference'])}

## Learned action and sensitivity diagnosis

{_markdown(sensitivity, list(sensitivity.columns))}

The no-opportunity case is forced to FIFO by the unchanged mask. Safe ResNet/BERT and
decreasing-slack cases diagnose opportunity use, symmetry, and bypass-risk response without
hard-coded monotonic actions. Invalid probability is recorded before masking but never executes.

## Stop

This round stops here. No Global PPO, joint training, Reward/profile/simulator change, MSL,
attention, sequence model, or counterfactual reward is introduced.
"""
    actions.to_csv(output / "local_action_runs.csv.gz", index=False, compression="gzip")
    action_distribution.to_csv(output / "action_distribution.csv", index=False)
    cross_actions.to_csv(output / "cross_barrier_action_distribution.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_tests.csv", index=False)
    policy.to_csv(output / "policy_summary.csv", index=False)
    fifo_pairs.to_csv(output / "paired_fifo_comparison.csv", index=False)
    heuristic_pairs.to_csv(output / "paired_heuristic_comparison.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    safety.to_csv(output / "bypass_starvation_summary.csv", index=False)
    runs.to_csv(output / "evaluation_runs.csv", index=False)
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/local_batch_ppo_diagnosis")
    args = parser.parse_args(); run_diagnosis(load_config(args.config), args.output_dir)


if __name__ == "__main__": main()
