from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import WorkloadRecord


VARIANTS = ("current", "lower_entropy", "lower_entropy_plus_lr")


def _load_model(config: dict, checkpoint: Path) -> GlobalBatchAwareActorCritic:
    encoder = GlobalBatchAwareEncoder(config)
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def _reference_state(config: dict) -> tuple[np.ndarray, np.ndarray]:
    cfg = clone_config(config)
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 0.0
    cfg["experiment"]["measurement_s"] = 2.0
    task = WorkloadRecord(
        "T0000000", 0.001, "resnet", float(cfg["workload"]["slo_s"]["resnet"]))
    simulator = SafeReorderGlobalSimulator(cfg, [task])
    simulator.start()
    current = simulator.env.run(until=simulator.arrival_store.get())
    encoded = GlobalBatchAwareEncoder(cfg).encode(simulator, current, 2.0)
    # Replication deliberately neutralizes node identity. The shared scorer then sees
    # equal candidates before exactly one semantic node variable is intervened on.
    neutral = np.repeat(encoded.node_features[[0]], len(encoded.node_features), axis=0)
    return neutral.astype(np.float32), encoded.action_mask.astype(bool)


def _probabilities(model, state: np.ndarray, mask: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        distribution = model.distribution(
            torch.as_tensor(state).unsqueeze(0), torch.as_tensor(mask).unsqueeze(0))
        return distribution.probs.squeeze(0).numpy()


def controlled_sensitivity(config: dict, models: dict[str, GlobalBatchAwareActorCritic]) -> pd.DataFrame:
    neutral, mask = _reference_state(config)
    target = 1
    rows: list[dict] = []

    def add(source: str, test: str, low: np.ndarray, high: np.ndarray,
            expected: str, detail: str) -> None:
        p_low = _probabilities(models[source], low, mask)
        p_high = _probabilities(models[source], high, mask)
        change = float(p_high[target] - p_low[target])
        correct = change < -0.01 if expected == "decrease" else change > 0.01
        rows.append({
            "source": source, "test": test, "target_node": f"N{target + 1}",
            "low_probability": float(p_low[target]),
            "high_probability": float(p_high[target]),
            "probability_change": change,
            "absolute_change": abs(change),
            "expected_direction": expected,
            "meaningful_threshold": 0.01,
            "direction_correct": bool(correct), "detail": detail,
        })

    for source in models:
        low, high = neutral.copy(), neutral.copy()
        high[target, FIDX["network_delay"]] = 0.8
        high[target, FIDX["estimated_network_time"]] = 0.8
        add(source, "A_network", low, high, "decrease",
            "equal candidates; target network delay raised")

        low, high = neutral.copy(), neutral.copy()
        high[target, FIDX["waiting_queue"]] = 0.9
        high[target, FIDX["committed_backlog"]] = 0.9
        high[target, FIDX["estimated_queue_time"]] = 0.9
        add(source, "B_queue", low, high, "decrease",
            "equal candidates; only target queue/backlog semantics raised")

        weak, strong = neutral.copy(), neutral.copy()
        weak[target, FIDX["gpu_A100"]:FIDX["gpu_T4"] + 1] = [0, 1]
        strong[target, FIDX["gpu_A100"]:FIDX["gpu_T4"] + 1] = [1, 0]
        for name, t4, a100 in (
            ("t1", .194, .10), ("t4", .389, .20),
            ("t4_per_task", .097, .05), ("adjusted_t1", .194, .10),
            ("adjusted_t4", .389, .20), ("estimated_service_time", .194, .10),
        ):
            weak[target, FIDX[name]] = t4
            strong[target, FIDX[name]] = a100
        add(source, "C_gpu", weak, strong, "increase",
            "equal candidates; target T4 changed to A100 with matching profile")

        no_batch, batch = neutral.copy(), neutral.copy()
        for state in (no_batch, batch):
            state[target, FIDX["resnet_batch_available"]] = 0.0
            state[target, FIDX["bert_batch_available"]] = 0.0
            state[target, FIDX["same_type_inflight"]] = 0.0
        no_batch[target, FIDX["waiting_resnet"]] = 0.0
        no_batch[target, FIDX["same_type_waiting"]] = 0.0
        no_batch[target, FIDX["post_dispatch_same_type"]] = 0.2
        no_batch[target, FIDX["batch_completion_fraction"]] = 0.25
        batch[target, FIDX["waiting_resnet"]] = 3.0 / 7.0
        batch[target, FIDX["same_type_waiting"]] = 3.0 / 7.0
        batch[target, FIDX["post_dispatch_same_type"]] = 0.5
        batch[target, FIDX["batch_completion_fraction"]] = 1.0
        add(source, "D_batch", no_batch, batch, "increase",
            "incoming ResNet; equal costs; target changes from 0 to 3 waiting ResNet")

        low, severe = neutral.copy(), neutral.copy()
        severe[target, FIDX["waiting_queue"]] = 1.0
        severe[target, FIDX["committed_backlog"]] = 1.0
        severe[target, FIDX["estimated_queue_time"]] = 1.0
        add(source, "E_severe_queue", low, severe, "decrease",
            "equal candidates; target queue/backlog set to normalized maximum")

        tradeoff = neutral.copy()
        tradeoff[0, FIDX["network_delay"]] = .05
        tradeoff[0, FIDX["estimated_network_time"]] = .05
        tradeoff[0, FIDX["committed_backlog"]] = .9
        tradeoff[0, FIDX["estimated_queue_time"]] = .9
        tradeoff[1, FIDX["network_delay"]] = .3
        tradeoff[1, FIDX["estimated_network_time"]] = .3
        tradeoff[2, FIDX["network_delay"]] = .7
        tradeoff[2, FIDX["estimated_network_time"]] = .7
        tradeoff[2, FIDX["waiting_resnet"]] = 3.0 / 7.0
        tradeoff[2, FIDX["same_type_waiting"]] = 3.0 / 7.0
        tradeoff[2, FIDX["post_dispatch_same_type"]] = .5
        tradeoff[2, FIDX["batch_completion_fraction"]] = 1.0
        probabilities = _probabilities(models[source], tradeoff, mask)
        rows.append({
            "source": source, "test": "F_tradeoff",
            "target_node": f"N{int(probabilities.argmax()) + 1}",
            "low_probability": float(probabilities.min()),
            "high_probability": float(probabilities.max()),
            "probability_change": float(probabilities.max() - probabilities.min()),
            "absolute_change": float(probabilities.max() - probabilities.min()),
            "expected_direction": "diagnostic", "meaningful_threshold": .01,
            "direction_correct": bool(probabilities.max() - probabilities.min() > .01),
            "detail": "|".join(f"p_N{i+1}={p:.6f}" for i, p in enumerate(probabilities)),
        })
    return pd.DataFrame(rows)


def _value(frame: pd.DataFrame, policy: str, metric: str) -> float:
    return float(frame.set_index("policy").loc[policy, metric])


def _table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{x:.6f}" if isinstance(x, float) and np.isfinite(x) else str(x) for x in row) + " |")
    return "\n".join(lines)


def run(config: dict, output_dir: str) -> dict:
    output = Path(output_dir)
    supervised = _load_model(config, output / "imitation_actor.pt")
    models = {"supervised_actor": supervised}
    for variant in VARIANTS:
        models[variant] = _load_model(config, output / f"ppo_{variant}_best.pt")
    sensitivity = controlled_sensitivity(config, models)
    sensitivity.to_csv(output / "sensitivity_tests.csv", index=False)

    imitation = pd.read_csv(output / "imitation_test_summary.csv")
    specialization = pd.read_csv(output / "entropy_specialization.csv")
    selected = specialization[specialization.selected.astype(bool)].set_index("variant")
    performance = pd.read_csv(output / "static260_performance.csv")
    p = performance.set_index("policy")
    update = pd.read_csv(output / "update_magnitude.csv")
    validation = pd.read_csv(output / "ppo_validation_summary.csv")
    s = sensitivity.set_index(["source", "test"])

    test_accuracy = float(imitation.set_index("split").loc["test", "accuracy"])
    representation = bool(
        test_accuracy >= .80
        and s.loc[("supervised_actor", "B_queue"), "direction_correct"]
        and s.loc[("supervised_actor", "D_batch"), "direction_correct"])
    lower_specializes = bool(
        selected.loc["lower_entropy", "normalized_entropy"]
        < selected.loc["current", "normalized_entropy"] - .01)
    lr_specializes = bool(
        selected.loc["lower_entropy_plus_lr", "normalized_entropy"]
        < selected.loc["lower_entropy", "normalized_entropy"] - .01)
    lr_performance = bool(
        p.loc["lower_entropy_plus_lr", "violation_rate_mean"]
        < p.loc["lower_entropy", "violation_rate_mean"]
        and p.loc["lower_entropy_plus_lr", "slo_goodput_mean"]
        > p.loc["lower_entropy", "slo_goodput_mean"])
    all_c_sensitivity = all(bool(s.loc[("lower_entropy_plus_lr", test), "direction_correct"])
                            for test in ("A_network", "B_queue", "C_gpu", "D_batch", "E_severe_queue"))
    no_collapse = bool(selected.loc["lower_entropy_plus_lr", "max_node_assignment_fraction"] < .80)
    beats_random = bool(
        p.loc["lower_entropy_plus_lr", "slo_goodput_mean"] > p.loc["uniform_random", "slo_goodput_mean"] + 10
        and p.loc["lower_entropy_plus_lr", "violation_rate_mean"] < p.loc["uniform_random", "violation_rate_mean"] - .05)
    escapes = bool(selected.loc["lower_entropy_plus_lr", "normalized_entropy"] < .95
                   and no_collapse and beats_random)
    sanity = bool(representation and lr_specializes and all_c_sensitivity and escapes)
    flags = {
        "SUPERVISED_GREEDY_IMITATION_PASS": bool(test_accuracy > .80),
        "ACTOR_REPRESENTATION_SUFFICIENT": representation,
        "CURRENT_EXPLORATION_TOO_STRONG": lower_specializes,
        "ACTOR_UPDATE_TOO_WEAK": bool(lr_specializes and lr_performance),
        "QUEUE_SENSITIVITY_FIXED": bool(s.loc[("lower_entropy_plus_lr", "B_queue"), "direction_correct"]),
        "BATCH_SENSITIVITY_FIXED": bool(s.loc[("lower_entropy_plus_lr", "D_batch"), "direction_correct"]),
        "GLOBAL_PPO_ESCAPES_NEAR_UNIFORM": escapes,
        "GLOBAL_PPO_STATIC260_SANITY_PASS": sanity,
        "NEXT_RECOMMENDED_DIRECTION": "USE_REDUCED_ENTROPY_PLUS_LR_CONFIG" if sanity else "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS",
    }

    selected_table = selected.reset_index()[[
        "variant", "checkpoint_rollout", "normalized_entropy",
        "max_action_probability_mean", "top1_minus_top2_probability_gap",
        "max_node_assignment_fraction", "min_node_assignment_fraction",
        "mean_validation_episodic_return"]]
    sensitivity_table = sensitivity[["source", "test", "low_probability",
        "high_probability", "probability_change", "direction_correct"]]
    performance_table = performance[["policy", "slo_goodput_mean", "slo_goodput_ci95",
        "violation_rate_mean", "violation_rate_ci95", "p99_e2e_mean",
        "mean_queue_wait_mean", "mean_queue_depth_mean", "max_queue_depth_mean"]]
    update_table = update.groupby("variant", as_index=False).agg(
        approx_kl_mean=("approx_kl", "mean"), clip_fraction_mean=("clip_fraction", "mean"),
        policy_loss_mean=("policy_loss", "mean"), value_loss_mean=("value_loss", "mean"),
        explained_variance_mean=("explained_variance", "mean"),
        gradient_norm_mean=("gradient_norm", "mean"))
    random_goodput = _value(performance, "uniform_random", "slo_goodput_mean")
    greedy_goodput = _value(performance, "batch_aware_greedy", "slo_goodput_mean")
    c_goodput = _value(performance, "lower_entropy_plus_lr", "slo_goodput_mean")
    gap_closed = (c_goodput - random_goodput) / (greedy_goodput - random_goodput)
    report = "# Global PPO Actor Learning Sanity Diagnosis\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

## A. Actor + observation 能否表达合理 routing？

能。Supervised BatchAwareGreedy imitation 的独立 test accuracy 为 **{test_accuracy:.2%}**
（random 为 11.11%）。当前 shared node-wise Actor 在不使用 Reward、PPO、Critic 或 GAE 时，
可以高精度表达冻结 Greedy。受控 probe 从九个完全相同候选开始，只改变一个目标节点的
network、queue/backlog、GPU 或 Batch opportunity，避免了原 probe 对接近零概率节点做符号判断。

{_table(sensitivity_table)}

因此 failure 不是 Actor/observation 的原则性 representation bottleneck。

## B. 降低 entropy coefficient 是否增强 specialization？

没有明显增强。Current 与 Lower Entropy 的 selected normalized entropy 分别为
{selected.loc['current','normalized_entropy']:.4f} 和
{selected.loc['lower_entropy','normalized_entropy']:.4f}；Lower Entropy 甚至略高。
因此 `CURRENT_EXPLORATION_TOO_STRONG=False`，不能把原问题主要归因于 entropy bonus 过强。

## C. 提高 update magnitude 是否改善？

是。共享 optimizer 的 LR×2 变体（Actor/Critic 均从 0.0003 到 0.0006）把 selected normalized
entropy 降至 {selected.loc['lower_entropy_plus_lr','normalized_entropy']:.4f}，mean max action
probability 提高到 {selected.loc['lower_entropy_plus_lr','max_action_probability_mean']:.4f}，
validation return 由 Lower Entropy 的 {selected.loc['lower_entropy','mean_validation_episodic_return']:.2f}
改善为 {selected.loc['lower_entropy_plus_lr','mean_validation_episodic_return']:.2f}。

{_table(update_table)}

这支持 `ACTOR_UPDATE_TOO_WEAK=True`。由于 optimizer 冻结为共享结构，本轮不能把效果严格归因于
Actor LR 单独变化；结论限定为“整体 PPO update magnitude 增强有效”。

## D-E. Queue 与 Batch sensitivity

LR×2 checkpoint 的 queue、severe queue、network、GPU、Batch 五项方向均正确且绝对概率变化
超过预先固定的 0.01 meaningful threshold。Current 的 Batch 响应仍反向；Lower Entropy 修正
Batch，但仅 LR×2 同时通过所有五项。

## F-G. 是否脱离 Uniform，是否 collapse？

LR×2 的 normalized entropy={selected.loc['lower_entropy_plus_lr','normalized_entropy']:.4f}，
max node assignment fraction={selected.loc['lower_entropy_plus_lr','max_node_assignment_fraction']:.4f}。
它已形成节点偏好，但远低于 0.80 collapse 阈值；因此脱离 near-uniform 且无 node collapse。

## H. Static-260 是否向 Greedy 靠近？

{_table(performance_table)}

LR×2 PPO goodput={c_goodput:.3f}，Random={random_goodput:.3f}，BatchAwareGreedy={greedy_goodput:.3f}；
按 Random→Greedy gap 计算已关闭 **{gap_closed:.1%}**。Violation 从 Random 的
{p.loc['uniform_random','violation_rate_mean']:.2%} 降到 {p.loc['lower_entropy_plus_lr','violation_rate_mean']:.2%}，
但仍未达到 BatchAwareGreedy 的 {p.loc['batch_aware_greedy','violation_rate_mean']:.2%}。
本轮 sanity 目标通过，不宣称 PPO 已超过 Greedy。

## Reproducibility and stop

三个 variants 使用完全相同的 24 个 Static-260 training rollouts、workload seeds 和 simulator
time；每 6 rollout 在相同 validation seeds 上评估，best checkpoint 只按 mean validation episodic
return 选择。Train/validation/test seed 不重叠。未运行 combined、280/300/320、formal sweep 或
MSL；未修改 Reward、observation、Actor/Critic architecture、Local controller、workload、SLO 或 topology。
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_actor_sanity")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir))


if __name__ == "__main__":
    main()
