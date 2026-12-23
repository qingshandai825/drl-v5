"""Validate complete profile/load blocks and report paired frozen-policy effects."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.experiments.batch_efficiency import (
    KEYS, METRICS, PAIRS, PROFILES, SEEDS, grid, prior,
)


CONTRASTS = (("full", "greedy"), ("full", "no_batch"), ("full", "fifo"),
             ("gate", "full"), ("full", "fixed"), ("gate", "greedy"))
EFFECTS = ["slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth",
           "saving_ratio", "tasks_processed_in_batch_ratio", "tail_event"]


def complete_blocks(raw, partial):
    expected = set(grid())
    keys = set(raw[KEYS].itertuples(index=False, name=None))
    if len(keys) != len(raw) or keys - expected or (not partial and keys != expected):
        raise ValueError("Duplicate, unexpected or missing episodes")
    if (raw.isna().any().any() or not np.isfinite(raw[list(METRICS)]).all().all()
            or not raw.local_mode.eq(np.where(raw.method.eq("fifo"), "fifo", "batch_reorder")).all()
            or not raw.groupby(["rate", "seed"])[["trace_hash", "measured_tasks"]].nunique().eq(1).all().all()):
        raise ValueError("Invalid metrics, local policy or unpaired exogenous traces")
    missing = {(p, r) for p, r, *_ in expected - keys}
    complete = raw.loc[[(p, r) not in missing for p, r in zip(raw.profile, raw.rate)]]
    control = complete.query("profile == 'U3' and method in ['full', 'fixed']")
    if not control.empty and not control.groupby(["rate", "seed", "replica"])[
            ["route_hash", *METRICS]].nunique().eq(1).all().all():
        raise ValueError("U3 fixed and full policies diverged")
    if not complete.loc[complete.profile.eq("U1"), "saved_gpu_s"].eq(0).all():
        raise ValueError("U1 must yield no compute savings")
    return complete


def paired(raw):
    results = []
    for profile, group in raw.groupby("profile"):
        fields = ["rate", "replica", "seed"]
        indexed = {name: data.set_index(fields)[EFFECTS].sort_index()
                   for name, data in group.groupby("method")}
        for left, right in CONTRASTS:
            a, b = indexed[left], indexed[right]
            if right == "greedy":
                # Match the same deterministic run to each training replica.
                b = b.droplevel("replica").reindex(a.index.droplevel("replica"))
                b.index = a.index
            delta = a - b
            table = prior.bootstrap_differences(delta)
            results.append(table.assign(profile=profile, left=left, right=right))
    return pd.concat(results, ignore_index=True)


def breakdown(raw):
    keys = ["profile", "rate", "method"]
    totals = raw.groupby(keys).sum(numeric_only=True)
    rows = []
    for task, gpu in PAIRS:
        prefix = f"{gpu}_{task}_"
        n = totals[prefix + "tasks"]
        total_task = totals[f"A100_{task}_tasks"] + totals[f"T4_{task}_tasks"]
        rows.append(pd.DataFrame(dict(task=task, gpu=gpu, requests=n,
                    routing_share=n / total_task, batch_share=totals[prefix + "batched"] / n,
                    violation_rate=totals[prefix + "missed"] / n)).reset_index())
    return pd.concat(rows, ignore_index=True)


def report(raw, diff, output):
    count = len(set(grid()))
    status = "已完成" if len(raw) == count else "阶段结果，仅含完成的环境与负载组合"
    comparison = diff[(diff.left == "full") & (diff.right == "fixed")]
    effects = comparison[comparison.metric == "slo_goodput"]
    changed = raw[raw.method.isin(["full", "fixed"])].groupby(
        ["profile", "rate", "seed", "replica"]).route_hash.nunique().gt(1)
    routes = changed.groupby(["profile", "rate"]).sum()
    gains = int(effects.lower95.gt(0).sum())
    losses = int(effects.upper95.lt(0).sum())
    lines = ["# 批处理收益敏感性实验", "", f"{status}。纳入 {len(raw):,} / {count:,} 场。"]
    if len(raw) == count and (output / "efficiency_overview.png").exists():
        lines += ["", "![各收益配置下的有效吞吐量差](efficiency_overview.png)"]
    lines += [
             "", "## 真实收益观测与固定观测", "",
             f"在 {len(effects)} 个已完成的环境与负载组合中，三元感知 PPO 使用真实收益后，"
             f"有效吞吐量差的 95% 区间有 {gains} 个完全高于零，{losses} 个完全低于零，"
             f"其余 {len(effects)-gains-losses} 个包含零。区间包含零时无法确定改善方向。"
             "U3 为一致性对照，两组应完全相同。", "",
             "路由变化统计 30 对试验中至少有一次派发节点不同的对数，含预热期。"
             "差值均为真实观测减固定观测。节省比例按 GPU 计算时间统计。", "",
             "| 环境 | 请求/s | 路由变化 | 有效吞吐量差（请求/s） | P99 差（ms） | 节省比例差（百分点） |",
             "|---|---:|---:|---:|---:|---:|"]
    for (profile, rate), block in comparison.groupby(["profile", "rate"]):
        values = block.set_index("metric").difference
        lines.append(f"| {profile} | {rate:.0f} | {routes.loc[profile, rate]}/30 | "
                     f"{values.slo_goodput:+.2f} | {1000*values.p99_e2e:+.2f} | "
                     f"{100*values.saving_ratio:+.2f} |")
    lines += [
             "", "## 冻结模型的有效吞吐量差（请求/s）", "",
             "每格取左侧策略减右侧策略的配对均值，方括号内为 95% bootstrap 区间。"
             "正值表示左侧策略按时完成的请求更多。各列依次考察启发式基线、批处理感知、本地重排、"
             "积压门控、真实收益观测及完整方案相对启发式基线的表现。", "",
             "| 环境 | 请求/s | " + " | ".join(f"{a} − {b}" for a, b in CONTRASTS) + " |",
             "|---|" + "---:|" * (1 + len(CONTRASTS))]
    goodput = diff[diff.metric == "slo_goodput"]
    for (profile, rate), block in goodput.groupby(["profile", "rate"]):
        indexed = block.set_index(["left", "right"])
        cells = []
        for contrast in CONTRASTS:
            item = indexed.loc[contrast]
            cells.append(f"{item.difference:+.2f} [{item.lower95:+.2f}, {item.upper95:+.2f}]")
        lines.append(f"| {profile} | {rate:.0f} | " + " | ".join(cells) + " |")
    lines += ["", "## 实验口径", "",
              "- 使用 Static-260 训练的 144 轮冻结权重。Combined 场景预热 5 秒，测量 20 秒，随后排空队列。"
              f"每档使用 {SEEDS[0]}–{SEEDS[-1]} 的 10 条留出轨迹与三个训练副本。"
              "Greedy 每条轨迹只运行一次。按副本和种子两个维度分别有放回抽样 10,000 次，区间未经多重比较校正。",
              "- full 为三元感知 PPO，no_batch 屏蔽批处理特征，fifo 只允许队首组批，gate 启用积压门控，"
              "fixed 仅将全局观测中的加速比固定为 2，greedy 为 BatchAwareGreedy。除 fifo 外均使用相同的安全重排。",
              "- 各环境保持单任务耗时不变。按执行开始时的算力减速计算串行基准，满批耗时按任务均摊。"
              "不同环境的系统容量会变化，表中比较的是相同绝对到达率下的策略差异。"
              "U1 是无计算收益的压力测试，仍允许组批。所有加速比均为合成设定。",
              "- 尾部事件指单场 P99 ≥ 1 秒或队列峰值 ≥ 50。时延单位为秒。"
              "在分组明细中，路由比例以该任务类型的总请求数为分母，满批与违约比例以该组合的请求数为分母，空组留白。",
              "", "## 批处理加速比", "", "| 环境 | A100 ResNet | A100 BERT | T4 ResNet | T4 BERT |",
              "|---|---:|---:|---:|---:|"]
    for name, gains in sorted(PROFILES.items()):
        lines.append(f"| {name} | " + " | ".join(map(str, gains)) + " |")
    lines += ["", "[策略均值](performance_summary.csv) · [配对区间](paired_summary.csv) · "
              "[按训练副本](replica_summary.csv) · [按设备与任务](routing_summary.csv) · "
              "[逐场数据](episode_summary.csv)", "",
              "## 复现步骤", "",
              "- 从项目根目录运行 `python -m src.experiments.batch_efficiency --summarize` 可重新汇总。"
              "优先读取本地逐场 JSON，没有 JSON 时读取仓库中的逐场 CSV。该步骤无需模型权重。",
              "- 完整汇总后，可运行 `python outputs/batch_efficiency/plot_overview.py` 重绘总览图，"
              "默认使用 Microsoft YaHei 字体。",
              "- 启动或续跑仿真使用 `python -m src.experiments.batch_efficiency --workers 9`。"
              "需要[权重清单](../ppo_batch_awareness/checkpoint_summary.csv)中的六份 144 轮权重，"
              "以及读取 PPO 参数的 `outputs/global_ppo_actor_sanity/ppo_lower_entropy_plus_lr_best.pt`。"
              "这些权重只保存在本地。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(output, partial=False):
    files = sorted((output / "episodes").glob("*.json"))
    csv_path = output / "episode_summary.csv"
    if files:
        raw = pd.DataFrame([json.loads(f.read_text(encoding="utf-8")) for f in files])
    elif csv_path.exists():
        raw = pd.read_csv(csv_path, float_precision="round_trip")
    else:
        raise ValueError("No saved episodes")
    data = complete_blocks(raw, partial).sort_values(KEYS)
    if data.empty:
        print(f"{len(raw)} episodes saved. No complete profile/load block yet.")
        return
    if files:
        data.to_csv(csv_path, index=False)
    for level, extra in [("performance", []), ("replica", ["replica"])]:
        grouping = data.groupby(["profile", "rate", "method", *extra])
        table = grouping[list(METRICS)].mean()
        table["episodes"] = grouping.size()
        table.to_csv(output / f"{level}_summary.csv")
    diff = paired(data)
    diff.to_csv(output / "paired_summary.csv", index=False)
    breakdown(data).to_csv(output / "routing_summary.csv", index=False)
    report(data, diff, output)
    print(f"Reported {len(data)} episodes in {output / 'report.md'}")
