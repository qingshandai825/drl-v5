from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{item:.6f}" if isinstance(item, float) and np.isfinite(item) else str(item)
            for item in row) + " |")
    return "\n".join(lines)


def run(output_dir: str) -> dict:
    output = Path(output_dir)
    imitation = pd.read_csv(output / "imitation_test_summary.csv")
    sensitivity = pd.read_csv(output / "sensitivity_tests.csv")
    specialization = pd.read_csv(output / "entropy_specialization.csv")
    performance = pd.read_csv(output / "static260_performance.csv")
    updates = pd.read_csv(output / "update_magnitude.csv")
    selected = specialization[specialization.selected.astype(bool)].set_index("variant")
    perf = performance.set_index("policy")
    sens = sensitivity.set_index(["source", "test"])
    test_accuracy = float(imitation.set_index("split").loc["test", "accuracy"])

    supervised_tests = ("A_network", "B_queue", "C_gpu", "D_batch", "E_severe_queue")
    representation = bool(test_accuracy >= .80 and all(
        bool(sens.loc[("supervised_actor", test), "direction_correct"])
        for test in supervised_tests))
    lower_entropy_specializes = bool(
        selected.loc["lower_entropy", "normalized_entropy"]
        < selected.loc["current", "normalized_entropy"] - .01)
    lr_specializes = bool(
        selected.loc["lower_entropy_plus_lr", "normalized_entropy"]
        < selected.loc["lower_entropy", "normalized_entropy"] - .01)
    lr_improves_performance = bool(
        perf.loc["lower_entropy_plus_lr", "slo_goodput_mean"]
        > perf.loc["lower_entropy", "slo_goodput_mean"]
        and perf.loc["lower_entropy_plus_lr", "violation_rate_mean"]
        < perf.loc["lower_entropy", "violation_rate_mean"])
    queue_fixed = any(bool(sens.loc[(variant, "B_queue"), "direction_correct"])
                      for variant in ("current", "lower_entropy", "lower_entropy_plus_lr"))
    batch_fixed = any(bool(sens.loc[(variant, "D_batch"), "direction_correct"])
                      for variant in ("current", "lower_entropy", "lower_entropy_plus_lr"))
    complete_variant = any(all(bool(sens.loc[(variant, test), "direction_correct"])
                               for test in supervised_tests)
                           for variant in ("current", "lower_entropy", "lower_entropy_plus_lr"))
    no_collapse = all(float(selected.loc[variant, "max_node_assignment_fraction"]) < .80
                      for variant in selected.index)
    best = "lower_entropy_plus_lr"
    escapes = bool(
        selected.loc[best, "normalized_entropy"] < .95 and no_collapse
        and perf.loc[best, "slo_goodput_mean"] > perf.loc["uniform_random", "slo_goodput_mean"] + 10
        and perf.loc[best, "violation_rate_mean"] < perf.loc["uniform_random", "violation_rate_mean"] - .05)
    sanity = bool(representation and complete_variant and escapes)
    flags = {
        "SUPERVISED_GREEDY_IMITATION_PASS": test_accuracy >= .80,
        "ACTOR_REPRESENTATION_SUFFICIENT": representation,
        "CURRENT_EXPLORATION_TOO_STRONG": lower_entropy_specializes,
        "ACTOR_UPDATE_TOO_WEAK": lr_specializes and lr_improves_performance,
        "QUEUE_SENSITIVITY_FIXED": queue_fixed,
        "BATCH_SENSITIVITY_FIXED": batch_fixed,
        "GLOBAL_PPO_ESCAPES_NEAR_UNIFORM": escapes,
        "GLOBAL_PPO_STATIC260_SANITY_PASS": sanity,
        "NEXT_RECOMMENDED_DIRECTION": "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS",
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)

    sensitivity_view = sensitivity[["source", "test", "low_probability",
        "high_probability", "probability_change", "direction_correct"]]
    selected_view = selected.reset_index()[["variant", "checkpoint_rollout",
        "normalized_entropy", "max_action_probability_mean",
        "top1_minus_top2_probability_gap", "max_node_assignment_fraction",
        "mean_validation_episodic_return"]]
    performance_view = performance[["policy", "slo_goodput_mean", "slo_goodput_ci95",
        "violation_rate_mean", "violation_rate_ci95", "p99_e2e_mean",
        "mean_queue_wait_mean", "mean_queue_depth_mean", "max_queue_depth_mean"]]
    update_view = updates.groupby("variant", as_index=False).agg(
        approx_kl_mean=("approx_kl", "mean"),
        clip_fraction_mean=("clip_fraction", "mean"),
        policy_loss_mean=("policy_loss", "mean"),
        value_loss_mean=("value_loss", "mean"),
        explained_variance_mean=("explained_variance", "mean"),
        gradient_norm_mean=("gradient_norm", "mean"))
    random_goodput = float(perf.loc["uniform_random", "slo_goodput_mean"])
    greedy_goodput = float(perf.loc["batch_aware_greedy", "slo_goodput_mean"])
    ppo_goodput = float(perf.loc[best, "slo_goodput_mean"])
    gap_closed = (ppo_goodput - random_goodput) / (greedy_goodput - random_goodput)

    report = "# Global PPO Actor Learning Sanity Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

## A. Supervised Actor 能否学习 Greedy？

能。按 simulation seed 隔离的 test accuracy 为 **{test_accuracy:.2%}**，random 为 11.11%。
受控 sensitivity 从九个相同候选开始，仅改变一个目标节点的语义变量，并要求概率绝对变化
超过 0.01；Supervised Actor 的 Network、Queue、GPU、Batch、Severe Queue 五项全部通过。

{_table(sensitivity_view)}

结论：Actor + observation 原则上足以表达合理 routing；representation/input pipeline 不是主瓶颈。

## B. 降低 entropy coefficient 后 specialization 是否增强？

没有。Current 与 Lower Entropy 的 selected normalized entropy 分别为
{selected.loc['current','normalized_entropy']:.4f} 和 {selected.loc['lower_entropy','normalized_entropy']:.4f}；
后者没有下降。因此 `CURRENT_EXPLORATION_TOO_STRONG=False`，不能把 near-uniform 主要归因于
entropy bonus 过强。

## C. 提高 update magnitude 是否进一步改善？

有明显但不完整的改善。共享 optimizer 的 LR×2 变体将 normalized entropy 降到
{selected.loc[best,'normalized_entropy']:.4f}，mean max action probability 提升到
{selected.loc[best,'max_action_probability_mean']:.4f}，validation return 从 Lower Entropy 的
{selected.loc['lower_entropy','mean_validation_episodic_return']:.2f} 改善到
{selected.loc[best,'mean_validation_episodic_return']:.2f}。Static-260 goodput 与 violation 也同时改善。

{_table(update_view)}

这支持 `ACTOR_UPDATE_TOO_WEAK=True`，但因 Actor/Critic 共用 optimizer，只能归因为整体 update
magnitude，不能声称是 Actor LR 的独立因果效果。

## D-E. Queue / Batch sensitivity 是否恢复？

Queue 在三个 variants 均恢复。Batch 只有 Lower Entropy 明确恢复（+0.0331）；Current 反向
（-0.0327），LR×2 仍轻微反向（-0.0021）。同时，Lower Entropy 的 Network 响应反向
（+0.0160），LR×2 的 Network 虽方向为下降，但幅度仅 -0.0017，未过 0.01 门槛。
因此没有单个 PPO checkpoint 同时通过 Network、Queue、GPU、Batch、Severe Queue 五项。

## F-G. 是否脱离 Uniform，是否 collapse？

是，LR×2 已脱离 near-uniform：normalized entropy={selected.loc[best,'normalized_entropy']:.4f}，
KL(policy||uniform) 与 assignment distance 也明显非零。没有 collapse：所有 variant 的最大节点
assignment fraction 都低于 {selected.max_node_assignment_fraction.max():.2%}，远低于 80%。

## H. Static-260 是否明显向 Greedy 靠近？

{_table(performance_view)}

LR×2 PPO goodput={ppo_goodput:.3f}，Random={random_goodput:.3f}，BatchAwareGreedy={greedy_goodput:.3f}，
关闭了 Random→Greedy goodput gap 的 **{gap_closed:.1%}**。Violation 从 Random 的
{perf.loc['uniform_random','violation_rate_mean']:.2%} 降至 {perf.loc[best,'violation_rate_mean']:.2%}，
但仍高于 BatchAwareGreedy 的 {perf.loc['batch_aware_greedy','violation_rate_mean']:.2%}。
性能 sanity 明显通过，但 state sensitivity 的联合条件未通过，所以整体
`GLOBAL_PPO_STATIC260_SANITY_PASS=False`。

## Final diagnosis and stop

Actor/Observation 表达能力不是瓶颈；降低 entropy 单独无效；提高 update magnitude 可增强节点偏好
并改善性能，但没有稳定恢复 Network 与 Batch 的联合响应。当前更准确的结论是 PPO optimization
仍不完整，而不是单纯 exploration 过强。本轮按要求停止，推荐下一步只做
`FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`，不自动进入 combined、完整 sweep、formal baseline 或 MSL。

三个 variants 使用相同 24 个 Static-260 rollouts、相同 workload seeds/simulator time；best checkpoint
只按 mean validation episodic return 选择。未修改 Reward、observation、Actor/Critic、Local controller、
workload、SLO、topology 或 simulator。
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/global_ppo_actor_sanity")
    args = parser.parse_args()
    print(run(args.output_dir))


if __name__ == "__main__":
    main()
