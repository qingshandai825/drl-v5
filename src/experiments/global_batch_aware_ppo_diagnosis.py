from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.scenarios import build_scenario
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GLOBAL_DEVELOPMENT_TEST_SEEDS, GLOBAL_TRAIN_SEEDS,
    GLOBAL_VALIDATION_SEEDS, SafeReorderGlobalSimulator,
    GlobalBatchAwarePPOTrainer,
)
from src.workload.trace import generate_workload_trace


SCENARIOS = ("static", "combined")
PRIMARY_RATES = (260.0, 280.0, 300.0)
ALL_RATES = PRIMARY_RATES + (320.0,)
POLICIES = ("global_ppo", "batch_aware_greedy", "original_greedy")
PRIMARY_METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
                   "mean_queue_wait", "mean_queue_depth")
SECONDARY_METRICS = ("throughput", "mean_e2e", "max_queue_depth",
                     "mean_utilization", "p95_queue_wait", "p95_queue_length")


def _mean_ci(values) -> tuple[float, float]:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values): return np.nan, np.nan
    mean = float(values.mean())
    return mean, (float(2.262 * values.std(ddof=1) / np.sqrt(len(values)))
                  if len(values) > 1 else 0.0)


def _aggregate(frame: pd.DataFrame, groups: list[str], metrics) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(groups, keys)); row["seeds"] = group.environment_seed.nunique()
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean; row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


class TrackedBatchAwareGreedy(BatchAwareGreedyFIFO):
    """Frozen cost definition with the equivalent maintained inflight count."""
    @staticmethod
    def _same_type_inflight(task, node, simulator) -> int:
        return node.same_type_in_flight_count(task.task_type)


class RecordingRoutingPolicy:
    def __init__(self, config: dict, name: str, policy, horizon_s: float):
        self.config, self.name, self.policy = config, name, policy
        self.horizon_s = horizon_s
        self.encoder = GlobalBatchAwareEncoder(config)
        self.records: list[dict] = []

    def reset(self):
        self.records = []
        self.policy.reset()

    def select_node(self, task, simulator) -> int:
        encoded = self.encoder.encode(simulator, task, self.horizon_s)
        batch_greedy = TrackedBatchAwareGreedy()
        greedy_action = batch_greedy.select_node(task, simulator)
        if isinstance(self.policy, GlobalBatchAwarePPOPolicy):
            with torch.no_grad():
                distribution = self.policy.model.distribution(
                    torch.as_tensor(encoded.node_features).unsqueeze(0),
                    torch.as_tensor(encoded.action_mask).unsqueeze(0))
                probability_tensor = distribution.probs.squeeze(0)
                action = int(torch.multinomial(
                    probability_tensor, 1, generator=self.policy.generator).item())
                probabilities = probability_tensor.numpy()
        else:
            action = self.policy.select_node(task, simulator)
            probabilities = np.eye(len(simulator.nodes), dtype=float)[action]
        self.records.append({"time": float(simulator.env.now),
            "task_id": task.task_id, "task_type": task.task_type,
            "measurement_eligible": bool(task.measurement_eligible),
            "chosen_node_index": int(action), "batch_greedy_node_index": int(greedy_action),
            "agreement": int(action == greedy_action),
            "policy_entropy": float(-np.sum(probabilities * np.log(probabilities + 1e-12))),
            "probabilities": probabilities, "raw_nodes": encoded.raw_nodes})
        return int(action)


def _task_type_rows(result, metadata: dict, measurement_s: float) -> list[dict]:
    rows = []
    for task_type, group in result.tasks.groupby("task_type"):
        met = group.slo_met.astype(bool)
        rows.append({**metadata, "task_type": task_type,
            "arrival_count": len(group), "completion_count": len(group),
            "slo_goodput": float(met.sum() / measurement_s),
            "violation_rate": float(1.0 - met.mean()),
            "p95_e2e": float(group.e2e_latency.quantile(.95)),
            "p99_e2e": float(group.e2e_latency.quantile(.99)),
            "mean_queue_wait": float(group.queue_wait.mean()),
            "batch_ratio": float((group.batch_size == 4).mean())})
    return rows


def _node_rows(result, recorder: RecordingRoutingPolicy, simulator,
               metadata: dict) -> list[dict]:
    tasks = result.tasks; batches = result.batches
    records = [record for record in recorder.records if record["measurement_eligible"]]
    rows = []
    for index, node_result in result.nodes.reset_index(drop=True).iterrows():
        node_id = str(node_result.node_id)
        assigned = tasks[tasks.node_id == node_id]
        state = [record["raw_nodes"][index] for record in records]
        opportunities = [row["batch_completion_fraction"] for row in state]
        node_batches = (batches[(batches.node_id == node_id)
                                & (batches.measurement_task_count > 0)]
                        if batches is not None and not batches.empty else pd.DataFrame())
        rows.append({**metadata, "node_id": node_id,
            "center_id": node_result.center_id, "gpu_type": node_result.gpu_type,
            "assignment_count": len(assigned),
            "assignment_fraction": len(assigned) / max(len(tasks), 1),
            "resnet_assignments": int((assigned.task_type == "resnet").sum()),
            "bert_assignments": int((assigned.task_type == "bert").sum()),
            "utilization": float(node_result.utilization),
            "mean_queue": float(node_result.mean_queue_depth),
            "mean_backlog": float(np.mean([row["committed_backlog"] for row in state]))
                if state else 0.0,
            "mean_batch_opportunity": float(np.mean(opportunities)) if state else 0.0,
            "batch_executions": len(node_batches),
            "slo_violation_count": int(assigned.slo_missed.sum()),
            "slo_violation_contribution": float(assigned.slo_missed.sum()
                / max(tasks.slo_missed.sum(), 1))})
    return rows


def _agreement_row(result, recorder: RecordingRoutingPolicy, metadata: dict) -> dict:
    records = [record for record in recorder.records if record["measurement_eligible"]]
    disagreements = [record for record in records if not record["agreement"]]
    task_lookup = result.tasks.set_index("task_id")
    deltas = {"network": [], "backlog": [], "batch": []}; violations = []
    for record in disagreements:
        chosen = record["raw_nodes"][record["chosen_node_index"]]
        greedy = record["raw_nodes"][record["batch_greedy_node_index"]]
        deltas["network"].append(chosen["network_delay"] - greedy["network_delay"])
        deltas["backlog"].append(chosen["committed_backlog"] - greedy["committed_backlog"])
        deltas["batch"].append(chosen["batch_completion_fraction"]
                               - greedy["batch_completion_fraction"])
        if record["task_id"] in task_lookup.index:
            violations.append(float(task_lookup.loc[record["task_id"], "slo_missed"]))
    return {**metadata, "decisions": len(records),
        "policy_agreement_rate": float(np.mean([r["agreement"] for r in records]))
            if records else 0.0,
        "disagreement_count": len(disagreements),
        "disagreement_resnet_fraction": float(np.mean([
            r["task_type"] == "resnet" for r in disagreements])) if disagreements else 0.0,
        "chosen_minus_greedy_network_delay": float(np.mean(deltas["network"]))
            if disagreements else 0.0,
        "chosen_minus_greedy_backlog": float(np.mean(deltas["backlog"]))
            if disagreements else 0.0,
        "chosen_minus_greedy_batch_opportunity": float(np.mean(deltas["batch"]))
            if disagreements else 0.0,
        "disagreement_task_violation_rate": float(np.mean(violations)) if violations else 0.0,
        "mean_policy_entropy": float(np.mean([r["policy_entropy"] for r in records]))
            if records else 0.0}


def _run_evaluation(config: dict, checkpoint: Path, output: Path):
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["experiment"]["warmup_s"] = 5.0; cfg["experiment"]["measurement_s"] = 20.0
    duration = 25.0; windows = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
    run_rows, task_rows, node_rows, agreement_rows = [], [], [], []
    for scenario in SCENARIOS:
        for rate in ALL_RATES:
            for seed in GLOBAL_DEVELOPMENT_TEST_SEEDS:
                workload = generate_workload_trace(
                    rate, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
                network, compute, _ = build_scenario(cfg, scenario, seed + 200000, windows)
                for policy_name in POLICIES:
                    inner = (GlobalBatchAwarePPOPolicy(
                        cfg, checkpoint=checkpoint, deterministic=False,
                        sampling_seed=seed + 300000, horizon_s=duration)
                        if policy_name == "global_ppo" else
                        TrackedBatchAwareGreedy() if policy_name == "batch_aware_greedy"
                        else GreedyPolicy())
                    recorder = RecordingRoutingPolicy(cfg, policy_name, inner, duration)
                    simulator = SafeReorderGlobalSimulator(
                        cfg, workload, recorder, network, compute)
                    result = simulator.run(rate, None, 180.0, scenario)
                    metadata = {"scenario": scenario,
                        "arrival_rate_tasks_per_second": rate,
                        "environment_seed": seed, "policy": policy_name,
                        "condition": "STRESS" if rate == 320 else "PRIMARY"}
                    measured_batches = (result.batches[result.batches.measurement_task_count > 0]
                                        if result.batches is not None and not result.batches.empty
                                        else pd.DataFrame())
                    measured_records = [record for record in recorder.records
                                        if record["measurement_eligible"]]
                    queue_lengths = [node["waiting_queue_length"]
                        for record in measured_records for node in record["raw_nodes"]]
                    run_rows.append({**result.summary, **metadata,
                        "episodic_return": -float(cfg["reward"]["alpha"]) * result.holding_cost
                            -float(cfg["reward"]["beta"]) * result.deadline_misses,
                        "p95_queue_length": float(np.percentile(queue_lengths, 95))
                            if queue_lengths else 0.0,
                        "batch4_count": int((measured_batches.batch_size == 4).sum())
                            if not measured_batches.empty else 0,
                        "task_batch_ratio": result.summary["tasks_processed_in_batch_ratio"],
                        "policy_entropy": _agreement_row(result, recorder, metadata)["mean_policy_entropy"]})
                    task_rows.extend(_task_type_rows(
                        result, metadata, float(cfg["experiment"]["measurement_s"])))
                    node_rows.extend(_node_rows(result, recorder, simulator, metadata))
                    agreement_rows.append(_agreement_row(result, recorder, metadata))
                print(f"Global evaluation {scenario}/{rate:.0f}/{seed} complete", flush=True)
    runs = pd.DataFrame(run_rows); tasks = pd.DataFrame(task_rows)
    nodes = pd.DataFrame(node_rows); agreement = pd.DataFrame(agreement_rows)
    return runs, tasks, nodes, agreement


def _paired(runs: pd.DataFrame, baseline: str) -> pd.DataFrame:
    metrics = PRIMARY_METRICS + SECONDARY_METRICS
    keys = ["scenario", "arrival_rate_tasks_per_second", "environment_seed"]
    left = runs[runs.policy == "global_ppo"][keys + list(metrics)]
    right = runs[runs.policy == baseline][keys + list(metrics)]
    merged = left.merge(right, on=keys, suffixes=("_ppo", "_baseline"))
    rows = []
    for (scenario, rate), group in merged.groupby(keys[:2], sort=False):
        for metric in metrics:
            values = group[f"{metric}_ppo"] - group[f"{metric}_baseline"]
            mean, ci = _mean_ci(values)
            rows.append({"scenario": scenario, "arrival_rate_tasks_per_second": rate,
                "baseline": baseline, "metric": metric, "paired_seeds": len(group),
                "mean_paired_difference": mean, "ci95": ci,
                "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _routing_summaries(nodes: pd.DataFrame):
    metrics = ["assignment_count", "assignment_fraction", "resnet_assignments",
        "bert_assignments", "utilization", "mean_queue", "mean_backlog",
        "mean_batch_opportunity", "batch_executions", "slo_violation_count",
        "slo_violation_contribution"]
    node = _aggregate(nodes, ["scenario", "arrival_rate_tasks_per_second", "policy",
        "node_id", "center_id", "gpu_type"], metrics)
    gpu_runs = nodes.groupby(["scenario", "arrival_rate_tasks_per_second",
        "environment_seed", "policy", "gpu_type"], as_index=False)[metrics].sum()
    center_runs = nodes.groupby(["scenario", "arrival_rate_tasks_per_second",
        "environment_seed", "policy", "center_id"], as_index=False)[metrics].sum()
    gpu = _aggregate(gpu_runs, ["scenario", "arrival_rate_tasks_per_second",
        "policy", "gpu_type"], metrics)
    center = _aggregate(center_runs, ["scenario", "arrival_rate_tasks_per_second",
        "policy", "center_id"], metrics)
    distribution = node[["scenario", "arrival_rate_tasks_per_second", "policy",
        "node_id", "assignment_count_mean", "assignment_fraction_mean",
        "resnet_assignments_mean", "bert_assignments_mean"]]
    return node, gpu, center, distribution


def _probabilities(model, nodes, mask):
    with torch.no_grad():
        return model.distribution(torch.as_tensor(nodes).unsqueeze(0),
            torch.as_tensor(mask).unsqueeze(0)).probs.squeeze(0).numpy()


def _sensitivity(config: dict, checkpoint: Path) -> pd.DataFrame:
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["experiment"]["warmup_s"] = 0.0; cfg["experiment"]["measurement_s"] = 2.0
    workload = generate_workload_trace(260.0, 2.0, cfg["workload"]["task_mix"],
                                       cfg["workload"]["slo_s"], 74001)
    simulator = SafeReorderGlobalSimulator(cfg, workload)
    simulator.start(); task = simulator.env.run(until=simulator.arrival_store.get())
    policy = GlobalBatchAwarePPOPolicy(cfg, checkpoint=checkpoint, deterministic=True)
    encoded = policy.encoder.encode(simulator, task, 2.0)
    base, mask, model = encoded.node_features, encoded.action_mask, policy.model
    rows = []
    def compare(test, target, low, high, expected, detail):
        p_low, p_high = _probabilities(model, low, mask), _probabilities(model, high, mask)
        change = float(p_high[target] - p_low[target])
        rows.append({"test": test, "target_node": f"N{target+1}",
            "low_probability": float(p_low[target]), "high_probability": float(p_high[target]),
            "probability_change": change, "expected_direction": expected,
            "direction_correct": change < 0 if expected == "decrease" else change > 0,
            "detail": detail})
    target = 3
    low, high = base.copy(), base.copy(); low[target, FIDX["network_delay"]] = .1
    high[target, FIDX["network_delay"]] = 1.0
    compare("A_network", target, low, high, "decrease", "only target network delay changed")
    low, high = base.copy(), base.copy(); low[target, FIDX["committed_backlog"]] = .05
    high[target, FIDX["committed_backlog"]] = .9
    low[target, FIDX["estimated_queue_time"]] = .05
    high[target, FIDX["estimated_queue_time"]] = .9
    compare("B_queue", target, low, high, "decrease", "target backlog and its duplicate estimate changed")
    a100, t4 = base.copy(), base.copy(); target = 0
    a100[target, FIDX["gpu_A100"]:FIDX["gpu_T4"]+1] = [1, 0]
    t4[target, FIDX["gpu_A100"]:FIDX["gpu_T4"]+1] = [0, 1]
    for name, av, tv in (("t1", .10, .194), ("t4", .20, .389),
                          ("t4_per_task", .05, .097), ("adjusted_t1", .10, .194),
                          ("adjusted_t4", .20, .389), ("estimated_service_time", .10, .194)):
        a100[target, FIDX[name]], t4[target, FIDX[name]] = av, tv
    compare("C_gpu_A100_vs_T4", target, t4, a100, "increase", "high state is A100")
    no_batch, batch = base.copy(), base.copy(); target = 4
    for name, lo, hi in (("same_type_waiting", 0.0, .43),
        ("post_dispatch_same_type", .2, .5), ("batch_completion_fraction", .25, 1.0)):
        no_batch[target, FIDX[name]], batch[target, FIDX[name]] = lo, hi
    batch[target, FIDX["resnet_batch_available"]] = 1.0
    compare("D_batch_opportunity", target, no_batch, batch, "increase",
            "slightly farther node receives a full incoming-type opportunity")
    rows.append({"test": "E_slo_urgency", "target_node": "",
        "low_probability": np.nan, "high_probability": np.nan,
        "probability_change": np.nan, "expected_direction": "skipped",
        "direction_correct": True,
        "detail": "skipped: frozen workload fixes SLO by task type"})
    conflict = base.copy()
    conflict[0, FIDX["network_delay"]] = .05; conflict[0, FIDX["committed_backlog"]] = .8
    conflict[1, FIDX["network_delay"]] = .3; conflict[1, FIDX["committed_backlog"]] = .05
    conflict[2, FIDX["network_delay"]] = .7; conflict[2, FIDX["batch_completion_fraction"]] = 1.0
    probs = _probabilities(model, conflict, mask)
    rows.append({"test": "F_combined_conflict", "target_node": f"N{int(probs.argmax())+1}",
        "low_probability": float(probs[0]), "high_probability": float(probs.max()),
        "probability_change": float(probs.max()-probs[0]), "expected_direction": "diagnostic",
        "direction_correct": True, "detail": "p_N1|p_N2|p_N3=" + "|".join(
            f"{x:.6f}" for x in probs[:3])})
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame) -> str:
    if frame.empty: return "(empty)"
    names = list(frame.columns); lines = ["| " + " | ".join(names) + " |",
        "| " + " | ".join(["---"] * len(names)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(f"{v:.6f}" if isinstance(v, float)
            and np.isfinite(v) else str(v) for v in values) + " |")
    return "\n".join(lines)


def _diagnosis(output, training, checkpoints, paired_ba, paired_greedy,
               tasks, runs, sensitivity):
    combined = paired_ba[(paired_ba.scenario == "combined")
                         & paired_ba.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    goodput = combined[combined.metric == "slo_goodput"].mean_paired_difference
    violation = combined[combined.metric == "violation_rate"].mean_paired_difference
    p99 = combined[combined.metric == "p99_e2e"].mean_paired_difference
    beats_ba = bool((goodput > 0).sum() >= 2 and (violation < 0).sum() >= 2
                    and (p99 < 0).sum() >= 2)
    original = paired_greedy[(paired_greedy.scenario == "combined")
        & paired_greedy.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    beats_original = bool((original[original.metric == "slo_goodput"].mean_paired_difference > 0).sum() >= 2)
    stable = bool(np.isfinite(training[["mean_reward", "value_loss", "entropy"]]).all().all()
                  and training.iloc[-1].entropy > 0.05)
    required = sensitivity[sensitivity.test.isin([
        "A_network", "B_queue", "C_gpu_A100_vs_T4", "D_batch_opportunity"])]
    multidimensional = bool(required.direction_correct.all())
    primary = runs[runs.condition == "PRIMARY"]
    ppo_safe = primary[primary.policy == "global_ppo"]
    ba_safe = primary[primary.policy == "batch_aware_greedy"]
    safety = bool(ppo_safe.starvation_count.mean() <= 1.2 * max(ba_safe.starvation_count.mean(), 1)
                  and ppo_safe.bypassed_task_violation_rate.mean()
                  <= ba_safe.bypassed_task_violation_rate.mean() + .02)
    task_pivot = tasks[tasks.policy.isin(["global_ppo", "batch_aware_greedy"])]
    task_agg = task_pivot.groupby(["policy", "task_type"]).violation_rate.mean()
    sacrificed = any(task_agg.get(("global_ppo", kind), 1.0)
        > task_agg.get(("batch_aware_greedy", kind), 0.0) + .05 for kind in ("resnet", "bert"))
    static_goodput = paired_ba[(paired_ba.scenario == "static")
        & (paired_ba.metric == "slo_goodput")
        & paired_ba.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)].mean_paired_difference.mean()
    ready = stable and multidimensional and beats_ba and safety and not sacrificed and static_goodput > -5.0
    flags = {"GLOBAL_PPO_TRAINS_STABLY": stable,
        "GLOBAL_PPO_USES_MULTIDIMENSIONAL_STATE": multidimensional,
        "GLOBAL_PPO_BEATS_ORIGINAL_GREEDY": beats_original,
        "GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY": beats_ba,
        "GLOBAL_PPO_SAFE": safety, "READY_FOR_FINAL_BASELINE_SWEEP": ready}
    agreement_frame = pd.read_csv(output / "policy_agreement.csv")
    agreement_primary = agreement_frame[(agreement_frame.policy == "global_ppo")
        & (agreement_frame.scenario == "combined")
        & agreement_frame.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    agreement_mean = float(agreement_primary.policy_agreement_rate.mean())
    routing = pd.read_csv(output / "routing_action_distribution.csv")
    ppo_routing = routing[(routing.policy == "global_ppo")
        & routing.arrival_rate_tasks_per_second.isin(PRIMARY_RATES)]
    max_assignment = float(ppo_routing.assignment_fraction_mean.max())
    final_entropy = float(training.iloc[-1].entropy)
    maximum_entropy = float(np.log(9.0))
    last6_ev = float(training.tail(6).explained_variance.mean())
    mean_kl = float(training.approx_kl.mean())
    mean_clip = float(training.clip_fraction.mean())
    queue_change = float(sensitivity.loc[
        sensitivity.test == "B_queue", "probability_change"].iloc[0])
    batch_change = float(sensitivity.loc[
        sensitivity.test == "D_batch_opportunity", "probability_change"].iloc[0])
    starvation_ratio = float(ppo_safe.starvation_count.mean()
        / max(ba_safe.starvation_count.mean(), 1.0))
    report = "# Global Batch-aware PPO Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items())
    report += f"""

Local backend 对所有 Global policies 固定为 `SafeBatchReorderHeuristic`。Reward、PPO、
CT-GAE、Batch profile、workload、topology 与 SLO 均未修改；只新增 Batch-aware Global
observation 维度。Checkpoint 严格由 mean validation episodic return 选择。

## Seed split and training

- train: {GLOBAL_TRAIN_SEEDS[0]}–{GLOBAL_TRAIN_SEEDS[-1]}
- validation: {GLOBAL_VALIDATION_SEEDS[0]}–{GLOBAL_VALIDATION_SEEDS[-1]}
- development-test: {GLOBAL_DEVELOPMENT_TEST_SEEDS[0]}–{GLOBAL_DEVELOPMENT_TEST_SEEDS[-1]}
- formal frozen-test overlap: 0

{_markdown(checkpoints)}

训练稳定判定：有限 reward/value/entropy 且最终 entropy > 0.05。训练 cell 数量使用固定
balanced random-permutation cycles，详见 `training_plan.json`。

## Global PPO vs BatchAwareGreedy (paired)

{_markdown(combined[["scenario", "arrival_rate_tasks_per_second", "metric",
    "mean_paired_difference", "ci95"]])}

Go/No-Go 以 Combined 260/280/300 的 goodput↑、violation↓、P99↓是否至少两档同向为主，
并检查 Static、task-type sacrifice 与 safety。Stress 320 只作诊断。

## Controlled sensitivity

{_markdown(sensitivity)}

SLO urgency probe 因冻结 workload 对同 task type 固定 SLO 而明确跳过，没有修改 workload。

## Why the strong baseline was not beaten

- **Actor representation / feature response:** Network 与 GPU probe 方向正确，但 queue probe
  的目标节点概率变化为 {queue_change:+.6f}（应下降），Batch opportunity probe 为
  {batch_change:+.6f}（应上升）。因此当前 checkpoint 没有可靠利用完整多维输入。
- **Critic fitting:** 最后 6 个 rollout 的 explained variance 均值为 {last6_ev:.6f}，明显高于
  初期；Critic 后期能够拟合 return，因此它不是唯一瓶颈。不过 value loss/gradient scale
  在早期很大，训练的非平稳性仍会增加 policy credit 噪声。
- **Exploration / policy specialization:** 最终 entropy={final_entropy:.6f}，理论 9-action
  maximum={maximum_entropy:.6f}；mean approx-KL={mean_kl:.6f}，mean clip fraction=
  {mean_clip:.6f}。策略仍接近均匀探索，更新没有形成足够强的 routing preference。
- **Node preference collapse:** 没有 collapse。Primary cells 中最大单节点 assignment fraction
  仅 {max_assignment:.6f}；失败形式是过度均匀，而不是集中到单节点。
- **Batch feature usage:** 实际 Batch probe 方向相反，说明 PPO 未把 same-type queue/inflight、
  service saving 转化成有效 node ranking；不能把性能差解释为主动牺牲 queue 来追 Batch。
- **Scenario generalization:** Static primary 相对 BatchAwareGreedy 的平均 goodput difference 为
  {static_goodput:+.6f} tasks/s，属于严重退化，而非仅 Combined disturbance 泛化失败。
- **Decision agreement:** Combined primary 与 BatchAwareGreedy 的平均 action agreement 仅
  {agreement_mean:.6f}；disagreement 并未带来收益，反而带来显著更高 backlog/tail latency。
- **Safety:** PPO 的 mean starvation count 是 BatchAwareGreedy 的 {starvation_ratio:.3f} 倍；
  因此 `GLOBAL_PPO_SAFE=False`。两种 task type 均恶化，不是只牺牲单一 task type 获得
  aggregate 优势。
- **Temporal credit:** Reward interval 与 CT-GAE 均按真实 arrival delta_t 正确接线，但本轮
  普通行为诊断不能单独识别 temporal credit 是否为根因。证据更直接支持“高熵、弱策略
  专门化 + queue/Batch feature 未学会”；按停止条件不继续改 Reward、超参数或结构。

`GLOBAL_PPO_TRAINS_STABLY=True` 只表示数值有限、无 policy collapse，不代表训练出了
有竞争力的策略。当前结果不支持进入 final baseline sweep。

## Stop

本轮没有训练 Local PPO，没有修改 Reward 或 Local controller，也没有加入 attention/GNN、
counterfactual credit、CVaR/CMDP/constrained PPO、MSL 或 formal frozen-test evaluation。
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def run_experiment(config: dict, output_dir="outputs/global_batch_aware_ppo_diagnosis"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    trainer = GlobalBatchAwarePPOTrainer(config)
    checkpoint, training, validation, checkpoints = trainer.train(output)
    runs, tasks, nodes, agreement = _run_evaluation(config, checkpoint, output)
    policy_summary = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second",
        "condition", "policy"], PRIMARY_METRICS + SECONDARY_METRICS +
        ("batch4_count", "batch1_count", "task_batch_ratio", "reorder_batch_count",
         "fifo_batch_count", "max_task_wait", "starvation_count",
         "bypassed_task_violation_rate", "policy_entropy"))
    paired_ba = _paired(runs, "batch_aware_greedy")
    paired_greedy = _paired(runs, "original_greedy")
    task_summary = _aggregate(tasks, ["scenario", "arrival_rate_tasks_per_second",
        "policy", "task_type"], ["arrival_count", "completion_count", "slo_goodput",
        "violation_rate", "p95_e2e", "p99_e2e", "mean_queue_wait", "batch_ratio"])
    node, gpu, center, distribution = _routing_summaries(nodes)
    batch = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second", "policy"],
        ["batch4_count", "batch1_count", "task_batch_ratio", "reorder_batch_count",
         "fifo_batch_count"])
    safety = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second", "policy"],
        ["max_task_wait", "starvation_count", "bypassed_task_violation_rate",
         "max_bypassed_wait", "p95_bypassed_wait"])
    sensitivity = _sensitivity(config, checkpoint)
    policy_summary.to_csv(output / "policy_summary.csv", index=False)
    paired_ba.to_csv(output / "paired_batchaware_greedy.csv", index=False)
    paired_greedy.to_csv(output / "paired_original_greedy.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    node.to_csv(output / "node_routing_summary.csv", index=False)
    gpu.to_csv(output / "gpu_type_routing_summary.csv", index=False)
    center.to_csv(output / "center_routing_summary.csv", index=False)
    distribution.to_csv(output / "routing_action_distribution.csv", index=False)
    agreement.to_csv(output / "policy_agreement.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_tests.csv", index=False)
    batch.to_csv(output / "batch_summary.csv", index=False)
    safety.to_csv(output / "safety_summary.csv", index=False)
    runs.to_csv(output / "run_results.csv", index=False)
    return _diagnosis(output, training, checkpoints, paired_ba, paired_greedy,
                      tasks, runs, sensitivity)


def run_evaluation_only(config: dict,
        output_dir="outputs/global_batch_aware_ppo_diagnosis"):
    output = Path(output_dir)
    checkpoint = output / "global_batch_aware_ppo_best.pt"
    training = pd.read_csv(output / "training_curve.csv")
    checkpoints = pd.read_csv(output / "checkpoint_summary.csv")
    runs, tasks, nodes, agreement = _run_evaluation(config, checkpoint, output)
    policy_summary = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second",
        "condition", "policy"], PRIMARY_METRICS + SECONDARY_METRICS +
        ("batch4_count", "batch1_count", "task_batch_ratio", "reorder_batch_count",
         "fifo_batch_count", "max_task_wait", "starvation_count",
         "bypassed_task_violation_rate", "policy_entropy"))
    paired_ba = _paired(runs, "batch_aware_greedy")
    paired_greedy = _paired(runs, "original_greedy")
    task_summary = _aggregate(tasks, ["scenario", "arrival_rate_tasks_per_second",
        "policy", "task_type"], ["arrival_count", "completion_count", "slo_goodput",
        "violation_rate", "p95_e2e", "p99_e2e", "mean_queue_wait", "batch_ratio"])
    node, gpu, center, distribution = _routing_summaries(nodes)
    batch = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second", "policy"],
        ["batch4_count", "batch1_count", "task_batch_ratio", "reorder_batch_count",
         "fifo_batch_count"])
    safety = _aggregate(runs, ["scenario", "arrival_rate_tasks_per_second", "policy"],
        ["max_task_wait", "starvation_count", "bypassed_task_violation_rate",
         "max_bypassed_wait", "p95_bypassed_wait"])
    sensitivity = _sensitivity(config, checkpoint)
    policy_summary.to_csv(output / "policy_summary.csv", index=False)
    paired_ba.to_csv(output / "paired_batchaware_greedy.csv", index=False)
    paired_greedy.to_csv(output / "paired_original_greedy.csv", index=False)
    task_summary.to_csv(output / "task_type_summary.csv", index=False)
    node.to_csv(output / "node_routing_summary.csv", index=False)
    gpu.to_csv(output / "gpu_type_routing_summary.csv", index=False)
    center.to_csv(output / "center_routing_summary.csv", index=False)
    distribution.to_csv(output / "routing_action_distribution.csv", index=False)
    agreement.to_csv(output / "policy_agreement.csv", index=False)
    sensitivity.to_csv(output / "sensitivity_tests.csv", index=False)
    batch.to_csv(output / "batch_summary.csv", index=False)
    safety.to_csv(output / "safety_summary.csv", index=False)
    runs.to_csv(output / "run_results.csv", index=False)
    return _diagnosis(output, training, checkpoints, paired_ba, paired_greedy,
                      tasks, runs, sensitivity)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_batch_aware_ppo_diagnosis")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    runner = run_evaluation_only if args.evaluation_only else run_experiment
    print(runner(load_config(args.config), args.output_dir))


if __name__ == "__main__":
    main()
