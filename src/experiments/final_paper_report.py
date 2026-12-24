"""Single-column paper figures and Chinese results for the fixed Combined test."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.experiments.final_paper_baseline_comparison import B, BATCH, NAMES

STYLE = [("#586477", "o", (0, (3.3, 1.6))), ("#147C67", "s", (0, (4, 1.25, 1, 1.25))),
         ("#2866AD", "^", (0, (1.2, 1.3))), ("#C54416", "D", "-")]
SLO = "fig4_slo_performance"
LATENCY = "fig5_latency_performance"


def figures(output, perf):
    specs = {
        SLO: [("slo_goodput", "(a) SLO Goodput", "Tasks/s", 1, [160, 190, 220, 250, 280]),
              ("violation_rate", "(b) SLO violation rate", "Percent (%)", 100, [0, 10, 20, 30, 40, 50])],
        LATENCY: [("mean_e2e", "(a) Mean E2E latency", "Latency (ms)", 1000, [60, 80, 100, 120, 140]),
                  ("p99_e2e", "(b) P99 E2E latency", "Latency (ms)", 1000, [140, 170, 200, 230, 260])]
    }
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42,
                         "axes.linewidth": .6, "axes.edgecolor": "#495363", "text.color": "#172334",
                         "xtick.labelsize": 6.7, "ytick.labelsize": 6.7, "axes.labelpad": 2}):
        for filename, panels in specs.items():
            fig, axes = plt.subplots(1, 2, figsize=(3.54, 1.90))
            for ax, (field, title, label, scale, ticks) in zip(axes, panels):
                for name, (color, marker, line) in zip(NAMES, STYLE):
                    values = perf.loc[perf.algorithm == name].sort_values("rate")
                    ax.plot(values.rate, values[field]*scale, label=name, color=color,
                            marker=marker, markersize=2.25 if name == "BAC-PPO" else 3.35, linestyle=line,
                            linewidth=1.25 if name == "BAC-PPO" else 1.05,
                            markerfacecolor=color if name == "BAC-PPO" else "white",
                            markeredgewidth=.7)
                ax.set(xticks=B.RATES, yticks=ticks, xlabel="Arrival rate (tasks/s)", ylabel=label)
                ax.set_title(title, fontsize=7.2, pad=4)
                ax.margins(x=.09)
                ax.set_ylim(ticks[0] - (ticks[1]-ticks[0])*.09, ticks[-1]+(ticks[1]-ticks[0])*.08)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(length=2, width=.55, pad=2, color="#495363")
                ax.grid(axis="y", color="#DCE1E7", linewidth=.48)
                ax.set_axisbelow(True)
            fig.legend(*axes[0].get_legend_handles_labels(), bbox_to_anchor=(.5, 1),
                       loc="upper center", ncol=4, frameon=False, fontsize=6.7, handlelength=1.65,
                       columnspacing=.95, handletextpad=.4, borderaxespad=.35)
            fig.subplots_adjust(left=.139, right=.986, top=.749, bottom=.208, wspace=.49)
            for suffix in ("pdf", "png"):
                meta = {"Creator": "drl-v5"}
                if suffix == "pdf":
                    meta["CreationDate"] = None
                fig.savefig(output / f"{filename}.{suffix}", dpi=500, metadata=meta)
            plt.close(fig)


def table(header, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([row(header), row(["---"] * len(header)), *(row(values) for values in rows)])


def display(value):
    # Avoid binary rounding noise at exact half-cent values of goodput.
    return Decimal(str(round(float(value), 12))).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def paired_table(pairs, fields, labels):
    data = pairs.set_index(["rate", "baseline", "metric"])
    def interval(rate, name, key, scale):
        item = data.loc[(rate, name, key)]
        return (f"{display(item.difference*scale):+.2f} "
                f"[{display(item.lower95*scale):+.2f}, {display(item.upper95*scale):+.2f}]")
    return table(["到达率", "对照", *labels],
                 [[int(r), name, *(interval(r, name, key, scale) for key, scale in fields)]
                  for r in B.RATES for name in NAMES[:3]])


def render(output, raw, perf, pairs):
    figures(output, perf)
    p = perf.set_index(["rate", "algorithm"])
    def share(value):
        return "—" if pd.isna(value) else f"{value*100:.2f}"
    main = table(["到达率", "算法", "场数", "Goodput", "违约率 (%)", "平均 (ms)", "P95 (ms)", "P99 (ms)"],
                 [[int(r.rate), r.algorithm, r.runs, display(r.slo_goodput), share(r.violation_rate),
                   f"{r.mean_e2e*1000:.2f}", f"{r.p95_e2e*1000:.2f}", f"{r.p99_e2e*1000:.2f}"]
                  for r in perf.itertuples()])
    queue = table(["到达率", "算法", "排队 (ms)", "队列峰值均值", "最坏峰值", "满批 (%)", "积压场数"],
                  [[int(r.rate), r.algorithm, f"{r.mean_queue_wait*1000:.2f}", f"{r.max_queue_depth:.2f}",
                    r.worst_queue, share(getattr(r, BATCH)), f"{r.tail_events}/{r.runs}"]
                   for r in perf.itertuples()])
    slo = paired_table(pairs, [("slo_goodput", 1), ("violation_rate", 100)],
                       ["ΔGoodput (任务/s)", "Δ违约率 (百分点)"])
    latency = paired_table(pairs, [("mean_e2e", 1000), ("p99_e2e", 1000)],
                           ["Δ平均时延 (ms)", "ΔP99 (ms)"])
    events = table(["到达率", "算法", "副本", "测试种子", "P99 (ms)", "最大队列深度"],
                   [[int(r.rate), r.algorithm, r.replica, r.seed, f"{1000*r.p99_e2e:.2f}", r.max_queue_depth]
                    for r in raw[raw.tail_event == 1].itertuples()])
    interventions = "、".join(f"{p.loc[(r, 'BAC-PPO'), 'intervention_rate']:.2%}" for r in B.RATES)
    report = f"""# Combined 场景下四种调度算法的综合性能

**四档负载中，BAC-PPO 的按时吞吐量均最高，SLO 违约率均最低。** 相对三种基线，这两项指标各有 12 个配对比较，95% 区间均排除零。负载升至 300 任务/s 时，BAC-PPO 平均每秒按时完成 269.75 个任务，比表现最好的基线 A2C 多 17.46 个，违约率低 5.82 个百分点。此时 BAC-PPO 仍有 9.91% 的任务违约。

**低负载下的尾时延没有全面改善。** 在 240 任务/s 时，BA-Greedy 的平均单场 P99 最低。BAC-PPO 比它高 1.35 ms，差值区间为 [−7.31, 11.48] ms。到 280 和 300 任务/s 时，BAC-PPO 相对三种基线的 P99 差值区间均低于零。

## 1. SLO 与端到端时延

![图 4　四种算法的 SLO Goodput 与违约率]({SLO}.png)

**图 4**　每个点为相同到达率下的逐场均值。贪心算法各 10 场，学习算法各 30 场。下载[单栏矢量图]({SLO}.pdf)。

从 240 提升到 300 任务/s，Greedy 的 Goodput 从 221.04 降至 166.85，BA-Greedy 从 225.05 降至 197.71。A2C 在 280 档达到 253.08，300 档回落到 252.29。BAC-PPO 仍有增长，但最后一档仅增加 4.18 任务/s，违约率从 4.93% 增至 9.91%。

![图 5　四种算法的平均端到端时延与单场 P99 均值]({LATENCY}.png)

**图 5**　纵轴均为毫秒，采用线性刻度。先在每场计算分位数，再对各场分位数等权平均。下载[单栏矢量图]({LATENCY}.pdf)。

下表到达率和 Goodput 单位均为任务/s。Goodput 等于统计窗口内到达且按时完成的任务数除以 20 s。违约率按该场窗口内到达的任务数计算。端到端时延从任务生成计至计算完成。

{main}

## 2. 配对差值与不确定性

每项为 **BAC-PPO 减去对照算法** 的均值差，方括号给出双侧 95% 百分位置信区间。Goodput 的正值表示提高，违约率与时延的负值表示降低。先用未舍入值计算，再显示两位小数。

{slo}

{latency}

BAC-PPO 的平均端到端时延在四档均低于两种贪心算法，区间均排除零。与 A2C 相比，四档平均时延点估计均较低，只有 300 档的区间排除零。与 BA-Greedy 相比，240 档 P95 高 0.19 ms，260 档 P99 低 5.91 ms，这两处区间均包含零。所有指标和区间见[配对结果](paired_summary.csv)。

## 3. 排队、满批与严重积压

单场最大队列深度取所有节点的最大值，表中同时报告这些峰值的均值和最坏一场的峰值，单位为任务。满批占比按统计任务中以 Batch-4 执行的任务数计算。严重积压指单场 P99 ≥ 1 s 或最大队列深度 ≥ 50，每场至多计一次。

{queue}

BAC-PPO 的队列峰值均值在 240、260 档分别比 BA-Greedy 高 0.30、0.07 个任务。相对 BA-Greedy 的四档队列峰值差区间均包含零。BAC-PPO 在四档的平均门控干预率依次为 {interventions}。满批占比、门控干预率和排队时延同时变化，这组端到端比较无法单独识别门控或重排的因果贡献。

320 场中只有以下一场触发严重积压，触发条件为队列深度。全部场次的 P99 均低于 1 s。BAC-PPO 的 120 场中未观察到严重积压，最坏队列峰值为 13。样本中零事件不能保证其他轨迹也没有积压。

{events}

## 4. 实验设计与来源

| 方法 | 全局调度与门控 | 记录来源 | 场数 |
| --- | --- | --- | --- |
| Greedy | 原算网联合感知贪心 | 本次补跑 | 40 |
| BA-Greedy | 原批处理感知贪心，收益权重 1.0 | 本次补跑 | 40 |
| A2C | 第 144 轮，关闭门控 | [原始 A2C 逐场表](../ppo_gate_algorithm_comparison/baseline_budget_check/episode_summary.csv) 的 Combined 子集 | 120 |
| BAC-PPO | 三元感知 PPO，第 144 轮，开启积压门控 | [原始 PPO 逐场表](../ppo_gate_algorithm_comparison/ppo_budget_check/episode_summary.csv) 的 PPO-Gate-144 子集 | 120 |

两种学习算法均来自 Static-260 训练，各保留三个独立初始化副本，每副本 299,702 次决策。未重训、择优、剔除异常或调整算法。本文 BAC-PPO 指开启门控的完整版本，与异质收益实验中同名的关闭门控版本分开。RR、DQN 仅保留历史记录。

- 三个中心各有三个节点，A100/T4 数量依次为 2/1、1/2、1/2，基础时延为 5、15、30 ms。泊松到达，ResNet/BERT 比例为 6:4，SLO 分别为 100、180 ms。
- 任务从 0 s 生成至 25 s。前 5 s 预热，统计到达时间位于 [5, 25) s 的任务，停止生成后继续排空。网络和计算扰动同时在 8 s 生效、16 s 恢复。受影响中心增加 20 ms，三个不同节点的计算时间乘 1.5。
- 测试种子 211001–211010 直接生成任务。扰动种子为测试种子加 200000。按原实现，中心索引为扰动种子对 3 取余，计算节点由同一扰动种子无放回抽取。学习策略的动作采样种子为测试种子加 300000。
- 统一使用 `SafeReorderGlobalSimulator` 和 `SafeBatchReorderHeuristic`。BA-Greedy 类名中的 FIFO 仅源自路由类命名，实际本地控制使用安全重排。仅 BAC-PPO 在已承诺积压时间与任务 SLO 之比达到 1.0 时执行门控，回退使用批处理感知贪心。

| 任务 | GPU | Batch-1 (ms) | Batch-4 (ms) |
| --- | --- | --- | --- |
| ResNet | A100 | 18 | 36 |
| ResNet | T4 | 35 | 70 |
| BERT | A100 | 32 | 64 |
| BERT | T4 | 60 | 120 |

## 5. 一致性检查与统计方法

1. 原 Combined 负载基准使用 160001–160010，收益敏感性实验使用 214001–214010。两者均未提供所需种子的贪心数据。两份 144 轮记录共复用 240 场，新增 80 场。每个负载与种子组合恰有 8 条记录，共 40 组配对环境。不同策略共享输入，320 场不能视为 320 条独立环境轨迹。
2. 核对六份第 144 轮检查点及其 SHA-256、原始分场文件、门控模式和干预率。对照原有测试代码先解析配置再应用 5 s 和 20 s 的窗口覆盖。原配置存档中的默认 20 s 和 120 s 未用于该测试。
3. 按原逻辑重建 40 组任务及扰动序列。旧表存储任务 ID、到达时刻、类型、SLO 及全部网络和计算事件的联合 SHA-256。重建值与每条历史记录和新增记录一致。[轨迹核验表](trace_audit_summary.csv)另列重建的分项哈希。40 个窗口共有 215,683 个统计任务，每场 4,711–6,063 个。新增场次逐项核对统计任务 ID 和排空状态。旧表缺少直接计数，使用按时任务数与违约率反算并逐场核对。
4. [门控复放记录](../ppo_gate_algorithm_comparison/fifo_baselines/episode_summary.csv)中仅取同一 PPO-Gate 权重且开启本地重排的行。逐一匹配轨迹、任务数、干预率及原有性能指标后，仅补充满批占比，不另计场次。重排模式的 A2C 旧表缺少满批占比，保留空值。未使用 FIFO 模式 A2C 的数据。
5. 每档分别按副本、种子对齐，沿用原双维度配对 Bootstrap。随机数种子 212802，每次有放回独立抽取 3 个副本索引和 10 个种子索引，在其笛卡尔积上计算配对均值差。确定性策略每个种子只有一次观测，配对时共享。重复 10,000 次，取 2.5% 和 97.5% 分位数。严重积压的差值按单场事件率计算，原始场数见上表。与原报告重叠的 28 组 A2C 比较的差值和区间均复核一致。
6. 置信区间为逐项区间，未进行多重比较校正。仅有三个训练副本和十个测试种子。结论限于上述固定批处理收益、网络扰动、拓扑和训练预算，不外推到异质收益或其他负载。

## 6. 数据与复现

[完整协议](protocol.json) · [逐场数据](episode_summary.csv) · [性能汇总](performance_summary.csv) · [学习算法分副本汇总](replica_summary.csv) · [配对区间](paired_summary.csv) · [轨迹核验](trace_audit_summary.csv)

CSV 中时延采用秒，比例采用 0–1。副本 0、轮次 0 表示确定性策略。项目根目录运行以下命令可以用已发布的逐场记录重建统计、图表和报告，无需模型权重。

```bash
python -m src.experiments.final_paper_baseline_comparison --summarize
```

本地具备原始检查点及两组 test_cells 时，去掉 `--summarize` 可重新核验权重与原始记录，并恢复未完成的贪心仿真。使用 `--output` 指向新的空目录可从头运行 80 场贪心仿真。两种模式都不训练学习算法。
"""
    (output / "report.md").write_text(report, encoding="utf-8")
