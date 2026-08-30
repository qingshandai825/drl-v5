from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _markdown(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value)
            else str(value) for value in values) + " |")
    return "\n".join(lines)


def _paired_means(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["decision_budget", "metric"], as_index=False).agg(
        mean_difference=("mean_paired_difference", "mean"))


def write_diagnosis(output_dir: str | Path) -> None:
    output = Path(output_dir)
    budgets = pd.read_csv(output / "decision_budget_summary.csv")
    validation = pd.read_csv(output / "validation_summary.csv")
    critic = pd.read_csv(output / "critic_diagnostics.csv")
    trends = pd.read_csv(output / "sensitivity_trend.csv")
    actions = pd.read_csv(output / "action_distribution.csv")
    runs = pd.read_csv(output / "evaluation_runs.csv")
    paired_safe = pd.read_csv(output / "paired_safe_heuristic.csv")
    paired_fifo = pd.read_csv(output / "paired_fifo.csv")

    selected = validation[validation.selected].copy()
    selected = selected[["decision_budget", "actual_true_decisions",
        "validation_return", "validation_slo_goodput",
        "validation_violation_rate", "validation_p99_e2e"]]
    samples = budgets.merge(selected, on="decision_budget")
    samples = samples[["decision_budget", "training_actual_true_decisions",
        "selected_checkpoint_true_decisions", "simulation_gpu_ready_events",
        "episodes", "true_decision_fraction", "first_train_seed",
        "last_train_seed", "train_seed_count", "selected_candidate",
        "validation_return"]]

    critic_rows = []
    selected_counts = selected.set_index("decision_budget").actual_true_decisions
    for budget in (5000, 20000, 50000):
        window = critic[(critic.decision_budget == budget) &
            (critic.actual_true_decisions <= selected_counts.loc[budget])].tail(10)
        critic_rows.append({"decision_budget": budget,
            "last10_value_loss": window.value_loss.mean(),
            "last10_explained_variance": window.explained_variance.mean(),
            "last10_entropy": window.entropy.mean(),
            "last10_approx_kl": window.approx_kl.mean(),
            "last10_clip_fraction": window.clip_fraction.mean(),
            "last10_gradient_norm": window.gradient_norm.mean()})
    critic_summary = pd.DataFrame(critic_rows)

    action_rows = []
    for budget, group in actions.groupby("decision_budget"):
        weights = group.decisions
        action_rows.append({"decision_budget": budget,
            "development_true_decisions": int(weights.sum()),
            "fifo_rate": np.average(group.fifo_rate, weights=weights),
            "resnet_batch_rate": np.average(group.resnet_batch_rate, weights=weights),
            "bert_batch_rate": np.average(group.bert_batch_rate, weights=weights),
            "cross_barrier_reorder_rate": np.average(
                group.cross_barrier_reorder_rate, weights=weights)})
    action_summary = pd.DataFrame(action_rows)

    metrics = ["bypassed_task_violation_rate", "max_task_wait", "slo_goodput",
               "violation_rate", "p99_e2e", "mean_queue_length",
               "starvation_count"]
    aggregate = runs.groupby("policy", as_index=False)[metrics].mean()
    aggregate = aggregate[aggregate.policy.isin(
        ["fifo", "safe_heuristic", "previous_ppo", "ppo_742",
         "ppo_5k", "ppo_20k", "ppo_50k"])]

    safe_means = _paired_means(paired_safe)
    fifo_means = _paired_means(paired_fifo)
    safe_worse_rows = []
    for budget in (5000, 20000, 50000):
        block = paired_safe[paired_safe.decision_budget == budget]
        safe_worse_rows.append({"decision_budget": budget,
            "cells_significantly_worse_bypass_violation": int((
                (block.metric == "bypassed_task_violation_rate") &
                (block.ci95_lower > 0)).sum()),
            "cells_significantly_worse_max_wait": int((
                (block.metric == "max_task_wait") &
                (block.ci95_lower > 0)).sum())})
    safe_worse = pd.DataFrame(safe_worse_rows)

    report = f"""# True-Decision Sample Sufficiency Experiment

## Verdict

- `TRUE_DECISION_SAMPLE_SCARCITY_CONFIRMED = False`
- `LOCAL_PPO_SAFE_AFTER_MORE_SAMPLES = False`
- `LOCAL_PPO_RETAINS_NET_BENEFIT = True`
- `TEMPORAL_CREDIT_ASSIGNMENT_LIMITATION_SUPPORTED = True`
- `READY_FOR_JOINT_ROUTING_QUEUE_RL = False`

本轮唯一实验变量是自然产生的 `TRUE_LOCAL_PPO_DECISION` 样本预算。Reward、observation、
normalization、Actor/Critic、PPO 超参数、action mask、simulator、workload、Batch profile 和
Global `BatchAwareGreedyFIFO` 均保持冻结。三个预算独立从相同初始化训练；90%/95%/100%
候选只按 mean validation episodic return 选择。

## A. 实际样本成本

{_markdown(samples)}

5k、20k、50k 训练最终分别获得 5,009、20,001、50,007 个 true decisions，经历
307,121、1,201,370、3,646,733 个 GPU-ready events 和 153、598、1,819 episodes。
所有 episode 的 seed 和场景/负载记录在 `train_seed_manifest.csv`；validation
62001–62003、development-test 63001–63010、formal 100001–100010 均未进入训练。

## B. Validation return

选中 checkpoint 的 mean validation return 从 -1661.01 改善到 -1581.14，再改善到
-1535.44；validation violation 由 19.42% 降至 18.18% 和 17.41%。因此更多样本确实
提升了训练目标对应的 aggregate return，但这不能推出 long-tail safety 改善。

## C. Critic 诊断

{_markdown(critic_summary)}

Critic explained variance 的末 10 次 update 均值由 0.0068 提升到 0.1688 和 0.3206，
value loss 由 17,978 降至 1,218 和 1,019。Critic fitting 明显改善，不再是“持续噪声/负值”；
但 50k entropy 仅 0.0416，说明策略同时变得近乎确定性 Batch。KL 和 clip fraction 很低，
没有显示 PPO update 数值爆炸。

## D-E. Risk sensitivity 与负 safety margin

{_markdown(trends)}

ResNet 的 `delta_P_batch = P(Batch|0.18)-P(Batch|0.01)` 从 0.23pp 增至 1.66pp、
3.59pp，方向增强但幅度仍不足。更关键的是 slack=0.01、safety margin=-0.026 时，
FIFO 概率反而从 35.89% 降至 19.43%、9.36%，Batch 概率升至 90.64%。BERT 的安全/风险
差异为 0.88pp、3.10pp、0.10pp，并未随预算稳定增强；A100/T4 差异也始终接近零。
所以更多样本没有让策略在负 safety margin 下明显倾向 FIFO。

## F-G. Bypass safety 与最大等待

{_markdown(safe_worse)}

跨 6 个 primary cells 聚合，bypassed-task violation 为 41.04% → 49.15% → 49.14%，
而 Safe Heuristic 为 21.15%；相对 Safe 的差距由 +19.89pp 扩大到 +28.00pp、+27.99pp。
max task wait 为 188.65ms → 195.44ms → 202.62ms，而 Safe 为 161.21ms；差距由
+27.44ms 扩大到 +34.23ms、+41.41ms。每个预算均有 5/6 cells 的 bypass violation 和
5/6 cells 的 max wait 显著差于 Safe（paired 95% CI 下界 > 0）。安全没有改善，最大等待
反而远离 Safe Heuristic。

## H. Aggregate net benefit

{_markdown(aggregate)}

相对 FIFO 的跨-cell 平均差异如下（完整 paired 95% CI 见 CSV）：

{_markdown(fifo_means[fifo_means.metric.isin(
    ["slo_goodput", "violation_rate", "p99_e2e", "mean_queue_length"])])}

5k→20k→50k 仍持续保留 aggregate net benefit：SLO goodput 分别 +9.36、+11.62、
+13.32 tasks/s，overall violation 分别 -3.18pp、-3.98pp、-4.55pp，P99 分别
-12.30、-15.91、-16.79ms。50k 与 previous PPO 的 aggregate 指标几乎相同，但仍明显
不如 Safe Heuristic 的 bypass safety。

## I. 收益递减与动作分布

{_markdown(action_summary)}

aggregate 性能和 Critic 从 5k 到 20k 改善较大、20k 到 50k 改善较小，存在性能收益递减；
但 safety 方向没有收益可递减。true-decision FIFO rate 从 53.58% 降至 22.16%、3.79%，
cross-barrier Reorder 从 46.42% 升至 77.84%、96.21%。策略不是逐渐学会按 risk 切换，
而是越来越接近“见机会就 Batch”。环境动作分布未被人工平衡。

## J. 当前瓶颈

`sample scarcity` 不是主要解释：把样本提高到 50k 后，validation return 和 Critic fitting
改善，但负 margin 下的 FIFO 选择、安全 violation 和 max wait 均未改善。`critic fitting`
也不能单独解释失败，因为 explained variance 已明显转正。证据更支持
`temporal/action-specific credit assignment limitation`：aggregate Batch net benefit 能被学到，
但被 bypass 任务承受的延迟伤害没有被可靠归因到先前 Reorder action。这里是基于冻结机制
下的诊断性推断，不等于本轮已经验证任何 counterfactual/constrained RL 方案。

## Stop

本轮未修改 Reward、observation、Actor/Critic architecture、action mask、simulator、Batch
profile、workload、SLO、topology 或 Global Routing；未运行 320 训练、Global/Joint PPO、
formal frozen-test 或 MSL，也未加入 counterfactual reward 或 constrained RL。
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    write_diagnosis("outputs/local_ppo_true_decision_sample_sufficiency")
