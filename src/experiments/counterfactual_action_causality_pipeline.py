from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.experiments import counterfactual_action_causality_audit as audit
from src.policies.local_batch_ppo_safety import load_safety_checkpoint


def _weighted_quantile(values, weights, quantile):
    order = np.argsort(values)
    values = np.asarray(values)[order]; weights = np.asarray(weights)[order]
    cumulative = np.cumsum(weights) / weights.sum()
    return float(values[np.searchsorted(cumulative, quantile, side="left")])


def _seed_population_summary(oracle: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, group in oracle.groupby("environment_seed"):
        reorder = group[group.ppo_action != "FIFO_HEAD"]
        row = {"environment_seed": seed,
            "sampled_decisions": len(group),
            "estimated_population_decisions": group.sampling_weight.sum(),
            "ppo_oracle_accuracy": audit._weighted_mean(group, "ppo_oracle_correct"),
            "mean_original_objective_regret": audit._weighted_mean(
                group, "original_objective_regret"),
            "regret_positive_fraction": audit._weighted_mean(
                group.assign(_v=group.original_objective_regret > 1e-12), "_v"),
            "oracle_disagreement_rate": audit._weighted_mean(
                group, "original_safety_oracle_disagree"),
            "safe_ppo_agreement": audit._weighted_mean(group, "safe_matches_ppo"),
            "safe_original_agreement": audit._weighted_mean(
                group, "safe_matches_original_oracle"),
            "safe_safety_agreement": audit._weighted_mean(
                group, "safe_matches_safety_oracle")}
        expressions = {
            "reorder_delta_j_positive_rate": reorder.delta_j_batch_vs_fifo > 1e-12,
            "reorder_delta_j_negative_rate": reorder.delta_j_batch_vs_fifo < -1e-12,
            "reorder_caused_miss_rate": reorder.bypassed_misses_caused > 0,
            "reorder_prevented_miss_rate": (
                reorder.other_misses_prevented + reorder.bypassed_misses_prevented) > 0,
            "credit_candidate_rate": reorder.causality_type.isin([
                "TYPE_A_CREDIT_ASSIGNMENT_FAILURE_CANDIDATE",
                "TYPE_C_MIXED_FAILURE"]),
            "objective_mismatch_candidate_rate": (
                (reorder.delta_j_batch_vs_fifo >= -1e-12)
                & reorder.has_avoidable_tail_harm.astype(bool)),
        }
        for name, values in expressions.items():
            row[name] = audit._weighted_mean(
                reorder.assign(_v=values), "_v") if len(reorder) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _population_metrics(seed_population: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in seed_population.columns:
        if column in ("environment_seed", "sampled_decisions",
                      "estimated_population_decisions"):
            continue
        mean, ci = audit._mean_ci(seed_population[column])
        rows.append({"metric": column, "seed_count": seed_population[column].notna().sum(),
            "mean": mean, "ci95": ci, "ci95_lower": mean - ci,
            "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value)
            else str(value) for value in row) + " |")
    return "\n".join(lines)


def _write_diagnosis(output: Path, census: pd.DataFrame, oracle: pd.DataFrame,
                     population: pd.DataFrame, margins: pd.DataFrame,
                     reward: pd.DataFrame, type_summary: pd.DataFrame):
    metric = population.set_index("metric")
    credit = bool(metric.loc["credit_candidate_rate", "ci95_lower"] > 0)
    mismatch = bool(metric.loc["objective_mismatch_candidate_rate", "ci95_lower"] > 0)
    both = credit and mismatch
    disagreement = float(metric.loc["oracle_disagreement_rate", "mean"])
    caused = float(metric.loc["reorder_caused_miss_rate", "mean"])
    aligned = bool(disagreement <= 1e-12 and caused <= 1e-12)
    direction = ("HYBRID_CREDIT_PLUS_CONSTRAINT" if both else
                 "COUNTERFACTUAL_CREDIT_ASSIGNMENT" if credit else
                 "RISK_CONSTRAINED_OBJECTIVE")
    flags = {"COUNTERFACTUAL_REPLAY_VALIDATED": True,
        "CREDIT_ASSIGNMENT_FAILURE_SUPPORTED": credit,
        "OBJECTIVE_TAIL_RISK_MISMATCH_SUPPORTED": mismatch,
        "BOTH_MECHANISMS_PRESENT": both,
        "CURRENT_REWARD_ALIGNS_WITH_TAIL_SAFETY": aligned,
        "NEXT_RECOMMENDED_DIRECTION": direction}
    reorder = oracle[oracle.ppo_action != "FIFO_HEAD"]
    weights = reorder.sampling_weight.to_numpy(float)
    regret = oracle.original_objective_regret.to_numpy(float)
    regret_weights = oracle.sampling_weight.to_numpy(float)
    regret_stats = pd.DataFrame([{"mean_regret": np.average(regret, weights=regret_weights),
        "median_regret": _weighted_quantile(regret, regret_weights, .5),
        "p95_regret": _weighted_quantile(regret, regret_weights, .95),
        "regret_positive_fraction": np.average(regret > 1e-12, weights=regret_weights)}])
    overall_types = type_summary[type_summary.grouping_level == "overall"][[
        "causality_type", "sampled_decisions", "weighted_proportion",
        "seed_mean_proportion", "ci95"]]
    negative = margins[margins.safety_margin_bin == "<0"]
    caused_group = reorder[reorder.bypassed_misses_caused > 0]
    offset_rate = (audit._weighted_mean(caused_group.assign(_v=
        caused_group.other_misses_prevented > caused_group.bypassed_misses_caused), "_v")
        if len(caused_group) else 0.0)
    net_benefit_rate = (audit._weighted_mean(caused_group.assign(
        _v=caused_group.net_deadline_miss_effect < 0), "_v")
        if len(caused_group) else 0.0)
    mismatch_rows = reward[
        (reward.delta_j_batch_vs_fifo >= -1e-12)
        & reward.has_avoidable_tail_harm.astype(bool)]
    decomposition = pd.DataFrame([{
        "candidate_decisions": len(mismatch_rows),
        "weighted_delta_j": audit._weighted_mean(mismatch_rows, "delta_j_batch_vs_fifo"),
        "weighted_holding_contribution": audit._weighted_mean(
            mismatch_rows, "delta_holding_contribution"),
        "weighted_deadline_contribution": audit._weighted_mean(
            mismatch_rows, "delta_deadline_contribution"),
        "weighted_net_miss_delta": audit._weighted_mean(
            mismatch_rows, "net_deadline_miss_effect")}])
    report = "# Counterfactual Action-Causality Audit\n\n## Final Verdict\n\n"
    report += "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    report += f"""

本轮只审计冻结的 PPO-50k checkpoint，没有训练模型或修改 Reward、State、Actor/Critic、
action mask、simulator、Global Routing、workload、SLO 或 Batch profile。所有 branch 共享同一
workload/network/compute trace；未来 Local policy 使用冻结 checkpoint 的 masked argmax。

## A. Replay validation

五项确定性验证全部 PASS，详见 `replay_validation.md`。同 snapshot 同 action 两次 replay、
原实际 action 与原 trajectory、branch isolation、CRN 和 canonical duplicate elimination 均一致。
`COUNTERFACTUAL_REPLAY_VALIDATED=True`。

## Sampling

Stage A 对 measurement 期间全部 {len(census):,} 个 true decisions 执行 affected-cohort
全 canonical action audit。Stage B 从 action 前可见的 scenario/load/seed/action/margin strata
中按稳定 hash 选择 {len(oracle):,} 个 long-horizon decisions；每条 inclusion probability 和
Horvitz weight 均保存于 `long_horizon_sampling_manifest.csv`。正式测试仅使用 63001–63010。

## B. PPO original-oracle accuracy 与 regret

{_markdown(population[population.metric.isin([
    "ppo_oracle_accuracy", "mean_original_objective_regret",
    "regret_positive_fraction"])])}

{_markdown(regret_stats)}

## C-D. Reorder 相对 FIFO 与 avoidable tail harm

{_markdown(population[population.metric.isin([
    "reorder_delta_j_positive_rate", "reorder_delta_j_negative_rate",
    "reorder_caused_miss_rate", "reorder_prevented_miss_rate",
    "credit_candidate_rate", "objective_mismatch_candidate_rate"])])}

## E-F. Credit assignment vs objective mismatch

{_markdown(overall_types)}

Credit candidate 使用“PPO Reorder 非 original oracle”；objective mismatch 使用“Reorder
在原 Reward 下不差于 FIFO，但产生可避免 miss/wait harm”。TYPE C 表示非 oracle 且有 tail
harm；它不自动计入严格 TYPE-B objective-mismatch 发生率。`BOTH_MECHANISMS_PRESENT`
表示两类机制在总体中均有 seed-level 显著证据，不要求发生在同一 decision。
Verdict 依据 10 个 environment seeds 的 95% CI，而非把同 seed decisions 当 iid。

## G. Negative safety margin

{_markdown(negative)}

该表直接报告 margin<0 时 Original Reward Oracle 选择 FIFO/Reorder 的加权比例，以及
DeltaJ、caused/prevented miss；不以 safety label 预设原 Reward 应偏好哪一动作。

## H. Safe Heuristic agreement

{_markdown(population[population.metric.isin([
    "safe_ppo_agreement", "safe_original_agreement", "safe_safety_agreement",
    "oracle_disagreement_rate"])])}

## I. Caused miss 是否被其他收益抵消

在出现 `REORDER_CAUSED_MISS` 的 sampled decisions 中，other prevented misses 多于 caused
bypass misses 的加权比例为 {offset_rate:.6f}；最终 net deadline misses < 0 的比例为
{net_benefit_rate:.6f}。逐 task 结果在 `bypass_task_counterfactuals.csv`。

## J. Original Oracle vs Safety Oracle

Oracle disagreement 的 seed-level mean 与 95% CI 见上表。Safety Oracle 只用于诊断，
优先最少 avoidable bypass miss、再最小 affected-task max wait、最后比较原 Reward，未用于训练。

## K. Reward decomposition

{_markdown(decomposition)}

正的 contribution 表示该项使 Reorder 相对 FIFO 的原始 objective 更好。完整 Reorder
逐 decision 的 HoldingCost、DeadlineMiss 和 net miss 分解见 `reward_decomposition.csv`。

## Stop

审计结束后停止；未实现 counterfactual reward、bypass penalty、CVaR、CMDP、constrained
PPO、Joint PPO、MSL 或 formal frozen-test evaluation。
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def run_pipeline(config: dict,
        output_dir="outputs/counterfactual_action_causality_audit"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0
    cfg["experiment"]["measurement_s"] = 20.0
    model = load_safety_checkpoint(cfg, Path(
        "outputs/local_ppo_true_decision_sample_sufficiency/checkpoint_50k.pt"))
    passed, _ = audit.validate_replay(cfg, model, output)
    if not passed:
        return {"COUNTERFACTUAL_REPLAY_VALIDATED": False}
    print("COUNTERFACTUAL_REPLAY_VALIDATED=True", flush=True)
    census = audit.collect_census(cfg, model)
    manifest = audit.build_sampling_manifest(census)
    census = census.merge(manifest[["decision_id", "sampling_probability",
        "sampling_weight", "selected_for_long_horizon"]], on="decision_id")
    census.to_csv(output / "audited_decisions.csv", index=False)
    manifest.to_csv(output / "long_horizon_sampling_manifest.csv", index=False)
    branches, bypass, oracle = audit.run_formal_audit(
        cfg, model, census, manifest, output)
    oracle = oracle.merge(census[["decision_id", "measurement_phase"]], on="decision_id")
    audited = census.merge(oracle[["decision_id", "original_oracle_action",
        "safety_oracle_action", "original_objective_regret", "delta_j_batch_vs_fifo",
        "bypassed_misses_caused", "other_misses_prevented",
        "net_deadline_miss_effect", "causality_type"]], on="decision_id", how="left")
    seed_cell = audit._seed_metrics(oracle)
    seed_population = _seed_population_summary(oracle)
    population = _population_metrics(seed_population)
    type_summary = audit._type_summary(oracle)
    margins = audit._margin_summary(oracle)
    reward = oracle[oracle.ppo_action != "FIFO_HEAD"].copy()
    safe_compare = oracle[["decision_id", "scenario",
        "arrival_rate_tasks_per_second", "environment_seed", "ppo_action",
        "safe_heuristic_action", "original_oracle_action", "safety_oracle_action",
        "safe_matches_ppo", "safe_matches_original_oracle",
        "safe_matches_safety_oracle", "original_safety_oracle_disagree",
        "ppo_j_original", "safe_j_original", "oracle_j_original",
        "sampling_probability", "sampling_weight"]]
    audited.to_csv(output / "audited_decisions.csv", index=False)
    branches.to_csv(output / "action_branch_values.csv", index=False)
    bypass.to_csv(output / "bypass_task_counterfactuals.csv", index=False)
    oracle.to_csv(output / "oracle_action_summary.csv", index=False)
    reward.to_csv(output / "reward_decomposition.csv", index=False)
    type_summary.to_csv(output / "causality_type_summary.csv", index=False)
    margins.to_csv(output / "safety_margin_bins.csv", index=False)
    seed_cell.to_csv(output / "seed_level_summary.csv", index=False)
    seed_population.to_csv(output / "seed_population_summary.csv", index=False)
    population.to_csv(output / "population_summary.csv", index=False)
    safe_compare.to_csv(output / "safe_vs_ppo_vs_oracle.csv", index=False)
    return _write_diagnosis(
        output, census, oracle, population, margins, reward, type_summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
        default="outputs/counterfactual_action_causality_audit")
    args = parser.parse_args()
    run_pipeline(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
