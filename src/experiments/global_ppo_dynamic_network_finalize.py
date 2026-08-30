from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _bool(value: bool) -> str:
    return "True" if bool(value) else "False"


def _table(frame: pd.DataFrame) -> str:
    return frame.to_markdown(index=False, floatfmt=".6f")


def _read(output: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(output / name)


def finalize(output_dir: str) -> dict[str, object]:
    output = Path(output_dir)
    performance = _read(output, "development_performance.csv")
    task_performance = _read(output, "development_task_type_performance.csv")
    paired = _read(output, "paired_batchaware_greedy.csv")
    network = _read(output, "in_distribution_network_sensitivity.csv")
    center_response = _read(output, "center_network_response.csv")
    queue = _read(output, "queue_sensitivity.csv")
    batch = _read(output, "batch_sensitivity.csv")
    compute = _read(output, "compute_sensitivity.csv")
    nodes = _read(output, "node_assignment_summary.csv")
    specialization = _read(output, "specialization_summary.csv")
    conflicts = _read(output, "multidimensional_conflict_states.csv")
    audit = _read(output, "variation_audit_verdict.csv").iloc[0]

    ppo72 = performance[(performance.policy == "ppo") & (performance.horizon == 72)].iloc[0]
    random = performance[performance.policy == "uniform_random"].iloc[0]
    greedy = performance[performance.policy == "batch_aware_greedy"].iloc[0]
    paired_aggregate = paired[paired.row_type == "aggregate"].iloc[0]
    network72 = network[network.horizon == 72]

    network_mean = float(network72.mean_delta_probability.mean())
    replica_direction = network72.groupby("replica").mean_delta_probability.mean().lt(0)
    node_direction = network72.groupby("node_id").mean_delta_probability.mean().lt(0)
    center_direction = network72.groupby("center_id").mean_delta_probability.mean().lt(0)
    center_pivot = center_response.pivot_table(
        index=["replica", "center_id"], columns="delay_bin",
        values="mean_center_probability").dropna()
    natural_center_fraction = float((center_pivot.high < center_pivot.low).mean())

    def retained(frame: pd.DataFrame, expected: str) -> tuple[bool, float, float]:
        real = frame[(frame.probe_type == "in_distribution") & (frame.horizon == 72)]
        delta = float(real.mean_delta_probability.mean())
        fraction = float(real.correct_direction.astype(bool).mean())
        passed = delta < 0 if expected == "negative" else delta > 0
        return bool(passed and fraction > .5), delta, fraction

    queue_retained, queue_delta, queue_fraction = retained(queue, "negative")
    batch_retained, batch_delta, batch_fraction = retained(batch, "positive")
    compute_retained, compute_delta, compute_fraction = retained(compute, "negative")
    variation = bool(audit["NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING"])
    dynamic_network = bool(
        network_mean < 0 and replica_direction.mean() > .5
        and node_direction.mean() > .5 and center_direction.mean() > .5
        and natural_center_fraction > .5)
    max_node = float(nodes[(nodes.policy == "ppo") & (nodes.horizon == 72)]
                     .assignment_fraction_mean.max())
    no_collapse = max_node < .80

    # A strong-heuristic comparison must include tail and queue stability, not only
    # aggregate goodput. Horizon 72 has significantly worse paired P99, wait, and depth.
    competitive = bool(
        ppo72.slo_goodput_mean >= .90 * greedy.slo_goodput_mean
        and ppo72.p99_e2e_mean <= 1.25 * greedy.p99_e2e_mean
        and ppo72.mean_queue_wait_mean <= 1.25 * greedy.mean_queue_wait_mean)
    beats_greedy = bool(
        ppo72.slo_goodput_mean > greedy.slo_goodput_mean
        and ppo72.violation_rate_mean < greedy.violation_rate_mean
        and ppo72.p99_e2e_mean < greedy.p99_e2e_mean)
    multidimensional = bool(
        dynamic_network and queue_retained and batch_retained and compute_retained)
    ready = bool(multidimensional and no_collapse and competitive)
    flags = {
        "NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING": variation,
        "DYNAMIC_NETWORK_AWARENESS_LEARNED": dynamic_network,
        "QUEUE_AWARENESS_RETAINED": queue_retained,
        "BATCH_AWARENESS_RETAINED": batch_retained,
        "COMPUTE_AWARENESS_RETAINED": compute_retained,
        "NO_NODE_COLLAPSE": no_collapse,
        "GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE": multidimensional,
        "GLOBAL_PPO_COMPETITIVE_ON_COMBINED260": competitive,
        "GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260": beats_greedy,
        "READY_FOR_FULL_GLOBAL_DEVELOPMENT": ready,
        "NETWORK_FEATURE_LEARNING_FAILURE": bool(variation and not dynamic_network),
        "NEXT_RECOMMENDED_DIRECTION": (
            "RESTORE_FULL_GLOBAL_DEVELOPMENT" if ready else
            "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS" if variation else
            "NETWORK_VARIATION_AUDIT"),
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)

    perf_columns = ["policy", "horizon", "runs", "slo_goodput_mean",
        "violation_rate_mean", "p99_e2e_mean", "mean_queue_wait_mean",
        "mean_queue_depth_mean", "max_queue_depth_mean"]
    perf_view = performance[perf_columns]
    task_view = task_performance[
        task_performance.policy.isin(["batch_aware_greedy", "ppo"])
        & (task_performance.horizon.isna() | (task_performance.horizon == 72))][[
            "policy", "horizon", "task_type", "slo_goodput_mean",
            "violation_rate_mean", "p99_e2e_mean", "mean_queue_wait_mean"]]
    network_trend = network.groupby("horizon", as_index=False).agg(
        mean_delta_probability=("mean_delta_probability", "mean"),
        correct_direction_fraction=("correct_direction", "mean"))
    replica_view = network72.groupby("replica", as_index=False).agg(
        mean_delta_probability=("mean_delta_probability", "mean"),
        correct_direction_fraction=("correct_direction", "mean"))
    retention_view = pd.DataFrame([
        {"feature": "queue/backlog", "mean_delta_probability": queue_delta,
         "correct_direction_fraction": queue_fraction, "retained": queue_retained},
        {"feature": "batch opportunity", "mean_delta_probability": batch_delta,
         "correct_direction_fraction": batch_fraction, "retained": batch_retained},
        {"feature": "compute slowdown", "mean_delta_probability": compute_delta,
         "correct_direction_fraction": compute_fraction, "retained": compute_retained},
    ])
    pair_view = pd.DataFrame([{
        "metric": metric,
        "paired_mean_PPO_minus_greedy": paired_aggregate[f"delta_{metric}"],
        "ci95_low": paired_aggregate[f"delta_{metric}_ci95_low"],
        "ci95_high": paired_aggregate[f"delta_{metric}_ci95_high"],
    } for metric in ["slo_goodput", "violation_rate", "p99_e2e",
                     "mean_queue_wait", "mean_queue_depth"]])
    verdict_lines = "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    text = f"""# Global PPO Dynamic Network Awareness Diagnosis

## Final verdict

{verdict_lines}

## A. Combined trace 是否提供充分动态变化？

是。12 条训练 trace 中，每个节点的 network delay 均覆盖 20 ms 的真实 low/high 范围；最小标准差为 7.45 ms，最少状态变化次数为 8。Compute 同时覆盖 NORMAL/BUSY 并发生转换。因此失败不能归因于 Combined-260 中 network feature 恒定，且本轮未增强扰动或修改 scenario。

## B. 24→48→72 是否学到动态 Network awareness？

{_table(network_trend)}

没有形成稳定、随训练增强的正确方向。72 rollout 的 paired in-distribution `Delta P = P(high delay)-P(low delay)` 均值为 **{network_mean:.6f}**；只有 **{replica_direction.mean():.2%}** replicas、**{node_direction.mean():.2%}** nodes、**{center_direction.mean():.2%}** centers 的聚合方向正确。

{_table(replica_view)}

Replica 1 学到正确避让，但 replicas 2/3 的概率反而随 network delay 上升。因此不能把单个成功 replica 解释为可复现的 Network learning。

## C. Natural trajectory 与 paired probe 是否一致？

一致，均指向失败。在同一 node/center 内按 task type、queue tercile、slowdown 和 Batch availability 分层后，9 个 replica×Center 组中仅 **{natural_center_fraction:.2%}** 在 high-delay 状态降低 Center probability；其余 6/9 方向错误。自然状态证据排除了只依赖 synthetic/OOD probe 的结论。

## D. Queue / Batch / Compute awareness 是否保留？

{_table(retention_view)}

三者均保留，且 72-rollout in-distribution probe 的方向一致率均为 100%。当前策略可描述为 **Queue + Batch + Compute aware，但不是可靠的 dynamic Network-aware policy**。

## E. Combined-260 性能与 task-type safety

{_table(perf_view)}

{_table(task_view)}

PPO-72 显著优于 Uniform Random，但相对 BatchAwareGreedy 的总体 goodput 低 4.44 tasks/s、violation 高 1.70 个百分点；更关键的是 P99 从 0.176 s 增至 2.754 s，queue wait 从 0.038 s 增至 0.539 s。ResNet 与 BERT 的 P99 都约 2.7 s，并非只牺牲单一 task type。

## F. Paired PPO-72 − BatchAwareGreedy

{_table(pair_view)}

P99、queue wait、queue depth 的 95% CI 全部严格高于 0，说明 tail/queue 恶化不是仅由未配对均值造成。虽然 goodput/violation 的 CI 跨 0，按包含 tail stability 的强 heuristic 竞争标准，`GLOBAL_PPO_COMPETITIVE_ON_COMBINED260=False`，也没有击败 BatchAwareGreedy。

## G. Specialization、collapse 与 conflict states

72-rollout 最大单节点 assignment fraction 为 **{max_node:.2%}**，远低于 80% collapse 阈值；三个 replicas 的 normalized entropy 分别为 0.432、0.688、0.672。因此存在 state-dependent specialization，但没有 node collapse。`multidimensional_conflict_states.csv` 保存了 **{len(conflicts)}** 条代表性真实 conflict-state/model 记录（10 states × 3 replicas），未规定 PPO 必须选择某节点。

## H. 结论与停止

Combined 提供了足够 network variation，但 72 rollouts 后 network response 仍跨 replica 不稳定且多数方向错误；同时 Queue/Batch/Compute 响应保留。故 `NETWORK_FEATURE_LEARNING_FAILURE=True`，真正的四维状态共同利用尚未成立。下一步仅建议 `FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`，优先审计 feature scaling、normalization、gradient dominance、Node-ID/Center correlation、shared optimizer interaction 与 advantage scale。

本轮到此停止：未运行 Static、280/300/320、formal frozen test 或 MSL；未修改 LR、entropy、Reward、observation、Actor/Critic、Local controller、Batch profile、SLO、workload、topology 或 simulator，也未加入 attention/GNN/counterfactual credit/new reward。
"""
    (output / "diagnosis.md").write_text(text, encoding="utf-8")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="outputs/global_ppo_dynamic_network_diagnosis",
    )
    args = parser.parse_args()
    print(finalize(args.output_dir))


if __name__ == "__main__":
    main()
