"""Rebuild the dynamic training study from episode summaries without any weights."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments import dynamic_batch_efficiency_comparison as run
from src.experiments.batch_efficiency_report import breakdown
from src.experiments.dynamic_batch_evaluation import validate

BAC, GATE, GREEDY = run.BAC, run.GATE, run.GREEDY
BASELINES = (GREEDY, "DQN", "A2C")
CONTRASTS = [(BAC, x) for x in BASELINES] + [(GATE, BAC)]
GROUPS = ["profile", "rate", "algorithm"]
METRICS = list(run.METRICS)


def paired(raw):
    """Use common bootstrap draws on the two independent axes, never duplicate Greedy seeds."""
    frames = []
    for profile, block in raw.groupby("profile"):
        groups = {name: method.set_index(["rate", "replica", "seed"])[METRICS].sort_index()
                  for name, method in block.groupby("algorithm")}
        for left, right in CONTRASTS:
            a, b = groups[left], groups[right]
            if right == GREEDY:
                b = b.droplevel("replica").reindex(a.index.droplevel("replica"))
                b.index = a.index
            run.require(a.index.equals(b.index) and not b.isna().any().any(), "Unpaired rows")
            diff = run.be.prior.bootstrap_differences(a-b)
            frames.append(diff.assign(profile=profile, left=left, right=right))
    return pd.concat(frames, ignore_index=True)


def aggregate(raw, keys):
    group = raw.groupby(keys)
    table = group[METRICS].mean()
    table["episodes"] = group.size()
    table["tail_events"] = group.tail_event.sum()
    table["worst_p99_e2e"] = group.p99_e2e.max()
    table["worst_queue_depth"] = group.max_queue_depth.max()
    table["gate_triggers"] = group.gate_triggers.sum()
    table["action_changes"] = group.action_changes.sum()
    table["measured_tasks"] = group.measured_tasks.sum()
    table["goodput_sd"] = group.slo_goodput.std()
    return table.reset_index()


def clipping(train, raw):
    cols = [f"clip_{f}" for f in run.FEATURES]
    rows = []
    frames = [("training",train.assign(rate=260.)), ("test",raw)]
    for phase, data in frames:
        for keys, frame in data.groupby(GROUPS):
            count = int(frame.feature_count.sum())
            for col in cols:
                clipped = int(frame[col].sum())
                run.require(0 <= clipped <= count, "Invalid clipping count")
                rows.append(dict(zip(GROUPS, keys), phase=phase, feature=col[5:],
                                 candidates=count, clipped=clipped, rate_clipped=clipped/count if count else np.nan))
    return pd.DataFrame(rows)


def validate_training(train, val, saved, checksums, identity):
    run.require(len(train) == 1296 and len(saved) == 27 and saved.selected.eq(saved.rollout.eq(144)).all(),
                "Training grid or checkpoint selection mismatch")
    columns = ["steps","total_steps","bootstrap_time","profile","trace_hash","disturbance_seed","workload_seed"]
    run.require(train.groupby(["replica","rollout"])[columns].nunique().eq(1).all().all()
                and train.trace_hash.nunique()==432 and train.bootstrap_time.between(8,9,inclusive="left").all()
                and np.isfinite(train[["reward","holding","misses","loss","steps","updates"]]).all().all(),
                "Invalid training observations")
    for (name, rep), block in train.groupby(["algorithm","replica"]):
        block = block.sort_values("rollout")
        run.require(block.rollout.tolist() == list(range(1,145))
                    and list(zip(block.profile,block.workload_seed)) == run.schedule(rep)
                    and block.disturbance_seed.eq(block.workload_seed+100000).all()
                    and block.total_steps.eq(block.steps.cumsum()).all()
                    and block.feature_count.eq(9*block.steps).all(), "Training schedule changed")
        for i in run.MILESTONES:
            run.require((name,rep,i) in checksums, "Missing checkpoint")
    validate(val, ["validation"], identity, checksums)


def score_counts(table, metric, left, right, high=True):
    x = table[(table.metric==metric) & (table.left==left) & (table.right==right)]
    above, below = int((x.lower95>0).sum()), int((x.upper95<0).sum())
    return (above,below,len(x)-above-below) if high else (below,above,len(x)-above-below)


def interval(row, factor=1):
    return f"{factor*row.difference:+.2f} [{factor*row.lower95:+.2f}, {factor*row.upper95:+.2f}]"


def validation_notes(out, validation):
    """Interpret the independently held out curves without testing-based checkpoint selection."""
    notes = ["", "### 预算判断", ""]
    for name in (BAC,"DQN","A2C"):
        frame = validation[validation.algorithm==name]
        v = frame.pivot(index="replica",columns="horizon",values="slo_goodput")
        delta = v[144]-v[96]
        if delta.gt(0).all():
            finding = "三个副本仍在改善，144 轮尚不能证明收敛。后续若扩训，应另设等预算对照。"
        elif delta.lt(0).all():
            finding = "三个副本末段均回落，单纯增加轮数未显示一致收益。"
        else:
            finding = "末段变化方向因副本而异，需先检查训练稳定性。"
        notes.append(f"- {name} 从 96 到 144 轮的验证有效吞吐量变化为 {delta.mean():+.2f} 请求/s。{finding}")
    audit = out/"validation_replay_summary.csv"
    if audit.exists():
        replay = pd.read_csv(audit)
        run.require(len(replay)==54 and replay.max_metric_error.max()<1e-10 and
                    not replay.duplicated(["algorithm","replica","profile"]).any(), "Invalid replay audit")
        peaks = replay[replay.algorithm=="A2C"].groupby("replica").busiest_node_share.mean()
        notes += ["", "第 144 轮的 54 场验证另用原始 GlobalBatchAwareEncoder 复放，"
                  "所有核对指标与带截断统计的编码器一致。复放不增加训练步数，也不重复计入统计。"
                  f"A2C 三个副本的单场最忙节点分配占比均值依次为 {peaks[1]:.2%}、"
                  f"{peaks[2]:.2%} 和 {peaks[3]:.2%}。后两个副本的请求集中在单个节点，"
                  "需结合过载情况解释算法间差距。不能从这组固定超参数对照单独推断 PPO 裁剪机制的因果效果。",
                  "", "[原始编码器复放](validation_replay_summary.csv) · [训练状态核验](state_audit_summary.csv)"]
    return notes


def make_report(out, perf, diff, replica, routes, clips, train, validation):
    p = perf.set_index(GROUPS)
    effect = diff.set_index(["profile","rate","left","right","metric"])
    rows = [(x,y) for x in run.TEST for y in run.RATES]
    vs_greedy = diff[(diff.left==BAC)&(diff.right==GREEDY)]
    score = vs_greedy[vs_greedy.metric=="slo_goodput"]
    tails = perf.groupby("algorithm").tail_events.sum()
    effects = [score_counts(diff,"slo_goodput",BAC,m)[0] for m in BASELINES]
    tail_cost = score_counts(diff,"p99_e2e",BAC,GREEDY,False)[1]
    peak = int((diff[(diff.left==GATE)&(diff.metric=="max_queue_depth")].difference<0).sum())
    cost = int((diff[(diff.left==GATE)&(diff.metric=="slo_goodput")].difference<0).sum())
    lines = ["# 动态算网与异质批处理下的调度性能", "",
             "9 个模型从头训练，共 1,296 个 rollout。主实验 1,200 场，门控补充实验 360 场。"
             "独立验证 162 场另计。所有场次及三个训练副本均纳入，未按测试结果选点或扩训。", "",
             "## 主要发现", "",
             f"- 对比 BatchAwareGreedy，BAC-PPO 在 {int((score.difference>0).sum())}/12 个组合中平均每秒按时完成的请求更多，"
             f"配对区间支持其中 {effects[0]} 个组合的提升。P99 在 {tail_cost} 个组合中有区间支持的退化。"
             "本轮证据不足以宣称 BAC-PPO 全面优于贪心。",
             f"- 对比 DQN 和 A2C，分别有 {effects[1]}/12 和 {effects[2]}/12 个组合的配对区间支持 BAC-PPO 提高有效吞吐量。"
             f"DQN 和 A2C 分别出现 {tails['DQN']}/360 和 {tails['A2C']}/360 场尾部异常。"
             "比较仅代表本轮动态训练设置与固定预算下的结果。",
             f"- 同一批 PPO 权重开启门控后，尾部异常由 {tails[BAC]}/360 变为 {tails[GATE]}/360。"
             f"{peak}/12 个组合的平均队列峰值下降，{cost}/12 个组合的平均有效吞吐量下降。"
             "这组结果单独报告，主实验不包含门控。", "",
             "U3 的统一 2 倍加速配置没有参与训练。H5 中 A100–ResNet 和 T4–BERT 的加速比为 2.5，"
             "其余为 1.5。H6 将两组加速比对换。H5、H6 每个训练副本各经历 24 轮，评估对象为新轨迹。", "",
             "## 1. 主实验", "",
             "BAC-PPO 为三元感知全局 PPO，启用本地重排，关闭积压门控。"
             "表中每格按 **改善 / 退化 / 方向不确定** 列出 12 个配置与负载组合的数量。"
             "前两类要求配对 95% 区间排除零。区间未校正多重比较，计数只用于描述本轮结果。", "",
             "| BAC-PPO 对照 | 按时吞吐量 | 违约率 | 平均时延 | P99 | 综合成本率 |",
             "|---|---:|---:|---:|---:|---:|"]
    for baseline in BASELINES:
        cells = ["/".join(map(str, score_counts(diff,k,BAC,baseline,k=="slo_goodput")))
                 for k in ("slo_goodput","violation_rate","mean_e2e","p99_e2e","system_cost_rate")]
        lines.append(f"| {baseline} | " + " | ".join(cells) + " |")
    lines += ["", "![按时吞吐量、平均时延与 P99](main_performance.png)", "",
              "### 各档实测均值", "",
              "每格依次为 **SLO Goodput（请求/s） / 平均端到端时延（ms） / P99（ms）**。"
              "P99 先按场计算再平均。主实验中所有方法均使用相同本地重排与真实计算时间。", "",
              "| 配置 | 到达率 | BAC-PPO | BatchAwareGreedy | DQN | A2C |",
              "|---|---:|---:|---:|---:|---:|"]
    for profile, rate in rows:
        cells = []
        for method in (BAC, *BASELINES):
            v = p.loc[profile,rate,method]
            cells.append(f"{v.slo_goodput:.2f} / {1000*v.mean_e2e:.1f} / {1000*v.p99_e2e:.1f}")
        lines.append(f"| {profile} | {rate:.0f} | " + " | ".join(cells) + " |")
    lines += ["", "### 有效吞吐量配对差值", "",
              "![按训练副本分解的有效吞吐量配对差及区间](paired_goodput.png)", "",
              "空心标记表示各训练副本的配对均值，实心标记及横线表示全部副本的均值和 95% 区间。", "",
              "每格为 BAC-PPO 减对应基线的均值和 95% 区间，单位为请求/s。"
              "各配置的容量不同，应在相同配置和到达率下比较。", "",
              "| 配置 | 到达率 | 对 BatchAwareGreedy | 对 DQN | 对 A2C |",
              "|---|---:|---:|---:|---:|"]
    for profile, rate in rows:
        cells = [interval(effect.loc[profile,rate,BAC,name,"slo_goodput"]) for name in BASELINES]
        lines.append(f"| {profile} | {rate:.0f} | " + " | ".join(cells) + " |")
    lines += ["", "## 2. 副本差异与尾部风险", "",
              "尾部异常指单场 P99 ≥ 1 秒或最大队列深度 ≥ 50。下表每个训练副本汇总相同的 120 条测试条件，"
              "用于描述副本波动。确定性贪心每条轨迹仅运行一次。", "",
              "| 算法 | 副本 1 / 2 / 3 有效吞吐量 | 尾部异常场次 | 最差单场 P99（ms） | 最大队列峰值 |",
              "|---|---:|---:|---:|---:|"]
    for name in (BAC,*BASELINES,GATE):
        block = replica[replica.algorithm == name]
        scores = " / ".join(f"{v:.2f}" for v in block.groupby("replica").slo_goodput.mean())
        lines.append(f"| {name} | {scores} | {block.tail_events.sum()}/{block.episodes.sum()} | "
                     f"{1000*block.worst_p99_e2e.max():.1f} | {block.worst_queue_depth.max()} |")
    ranges = replica[replica.algorithm==BAC].groupby(["profile","rate"]).slo_goodput.agg(["min","max"])
    profile,rate = (ranges["max"]-ranges["min"]).idxmax()
    spread = ranges.loc[profile,rate]
    lines += ["", f"BAC-PPO 的副本平均有效吞吐量差距最大出现在 {profile}、{rate:.0f} 请求/s，"
              f"范围为 {spread['min']:.2f}–{spread['max']:.2f} 请求/s。三个训练副本限制了对训练随机性的推断。",
              "", "以下异常场数按训练副本 1 / 2 / 3 排列，每个副本各 10 场。贪心基线为 10 场。"
              "最后一列为 BAC-PPO 减贪心的逐场 P99 配对均值差及 95% 区间，正值表示 BAC-PPO 更慢。",
              "", "| 配置 | 到达率 | BAC-PPO | 贪心 | DQN | A2C | PPO-Gate | P99 差（ms） |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for profile, rate in rows:
        block = replica[(replica.profile==profile)&(replica.rate==rate)].sort_values("replica")
        counts = [" / ".join(map(str,block[block.algorithm==a].tail_events)) for a in (BAC,*BASELINES,GATE)]
        tail = interval(effect.loc[profile,rate,BAC,GREEDY,"p99_e2e"],1000)
        lines.append(f"| {profile} | {rate:.0f} | " + " | ".join(counts) + f" | {tail} |")
    lines += [
              "", "## 3. 批处理资源收益与路由", "",
              "下表列出 300 请求/s 的满批任务占比、每场节省 GPU 秒数、节省比例及各任务路由到 A100 的比例。"
              "剩余请求由 T4 执行。以每个批次开始时的实际算力为基准，比较在同一设备串行执行的计算时间，"
              "跨预热边界的批次按测量任务占比分摊。", "",
              "| 配置 | 方法 | 满批率 | 节省 GPU 秒 | 节省比例 | ResNet → A100 | BERT → A100 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    routing = routes.set_index([*GROUPS,"gpu","task"]).sort_index()
    for profile in run.TEST:
        for name in (BAC,*BASELINES,GATE):
            v = p.loc[profile,300.,name]
            shares = [routing.loc[(profile,300.,name,"A100",t),"routing_share"] for t in ("resnet","bert")]
            lines.append(f"| {profile} | {name} | {v.tasks_processed_in_batch_ratio:.2%} | "
                         f"{v.saved_gpu_s:.2f} | {v.saving_ratio:.2%} | {shares[0]:.2%} | {shares[1]:.2%} |")
    h5, h6 = [routing.loc[(profile,300.,BAC,"A100")] for profile in ("H5","H6")]
    lines += ["", f"在 300 请求/s 下，从 H5 切换到 H6，BAC-PPO 将 ResNet 派往 A100 的比例从"
              f" {h5.loc['resnet','routing_share']:.2%} 变为 {h6.loc['resnet','routing_share']:.2%}，"
              f"BERT 从 {h5.loc['bert','routing_share']:.2%} 变为 {h6.loc['bert','routing_share']:.2%}。"
              "路由变化的方向与各任务在 A100 上的相对加速比变化一致。配置切换也会改变队列与容量，"
              "此现象不能单独证明模型利用了某一特征。", "",
              "[任务分配明细](routing_summary.csv)按配置、负载、算法、GPU、任务类型合计任务数。"
              "分配比例以同类型请求数为分母，满批率和违约率以该组合请求数为分母，空组比例留空。", "",
              "## 4. 门控补充实验", "",
              "复用 BAC-PPO 的第 144 轮权重和采样种子。PPO 提议节点的已承诺积压除以任务 SLO 达到 1 时，"
              "从安全节点中选择贪心成本最低者，无安全节点时回退到全局贪心。触发后可能仍执行原提议，"
              "两种比例均以测量期到达任务为分母，先按场计算再平均。", ""]
    for metric, label, higher in [("max_queue_depth","平均队列峰值",False),
                                  ("slo_goodput","有效吞吐量",True), ("p99_e2e","P99",False)]:
        wins, losses, unclear = score_counts(diff,metric,GATE,BAC,higher)
        lines.append(f"- {label}在 {wins} 个组合中改善，{losses} 个组合中退化，{unclear} 个组合的区间包含零。")
    lines += ["", "每格差值均为开启减关闭。有效吞吐量单位为请求/s，P99 单位为 ms。", "",
              "| 配置 | 到达率 | 触发率 | 改动作率 | 队列峰值差 | 有效吞吐量差 | P99 差 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for profile, rate in rows:
        v = p.loc[profile,rate,GATE]
        cells = [interval(effect.loc[profile,rate,GATE,BAC,k],factor)
                 for k,factor in (("max_queue_depth",1),("slo_goodput",1),("p99_e2e",1000))]
        lines.append(f"| {profile} | {rate:.0f} | {v.gate_rate:.2%} | {v.action_change_rate:.2%} | "
                     + " | ".join(cells) + " |")
    lines += ["", "![门控补充实验](gate_comparison.png)", "",
              "### 300 请求/s 下的门控取舍", "",
              "| 配置 | 有效吞吐量（关 → 开） | 平均队列峰值（关 → 开） | P99 毫秒（关 → 开） | 异常场数（关 → 开） |",
              "|---|---:|---:|---:|---:|"]
    for profile in run.TEST:
        off, on = [p.loc[profile,300.,name] for name in (BAC,GATE)]
        lines.append(f"| {profile} | {off.slo_goodput:.2f} → {on.slo_goodput:.2f} | "
                     f"{off.max_queue_depth:.2f} → {on.max_queue_depth:.2f} | "
                     f"{off.p99_e2e*1000:.1f} → {on.p99_e2e*1000:.1f} | "
                     f"{off.tail_events:.0f} → {on.tail_events:.0f} |")

    lines += ["", "## 5. 学习进度与截断检查", "",
              "每个检查点在独立 Combined-260 验证集上评估，H1–H6 各一条固定轨迹，每副本 6 场，"
              "预热 2 秒、测量 8 秒、扰动 2–6 秒。表中为三个副本的均值，末列按副本列出变化。"
              "每个配置仅对应一条验证轨迹，不能据此分离配置与种子的影响。", "",
              "| 方法 | 轮次 | 有效吞吐量 | 违约率 | P99（ms） | 相对 96 轮的有效吞吐量变化（副本 1 / 2 / 3） |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in (BAC,"DQN","A2C"):
        v = validation[validation.algorithm==name]
        wide = v.pivot(index="replica",columns="horizon",values="slo_goodput")
        for horizon, values in v.groupby("horizon"):
            changes = " / ".join(f"{x:+.2f}" for x in wide[horizon]-wide[96]) if horizon==144 else "—"
            lines.append(f"| {name} | {horizon} | {values.slo_goodput.mean():.2f} | "
                         f"{values.violation_rate.mean():.2%} | {1000*values.p99_e2e.mean():.1f} | {changes} |")
    lines += validation_notes(out,validation)
    lines += ["", "本轮未因验证曲线波动改选权重。图中的训练回报按 6 轮平均，每个点包含完整的一轮 H1–H6 随机排列。", "",
              "![训练与独立验证曲线](training_validation.png)", "",
              "下表按学习策略的所有候选节点汇总截断率。训练仅计实际决策，测试仅计测量期任务，"
              "不含预热和自举状态。Greedy 直接使用物理量，不经过神经编码器。", "",
              "| 特征 | 训练 | 正式测试（含门控） |",
              "|---|---:|---:|"]
    for feature in run.FEATURES:
        values = clips[clips.feature==feature].groupby("phase")[["clipped","candidates"]].sum()
        vals = values.clipped / values.candidates
        lines.append(f"| `{feature}` | {vals.training:.3%} | {vals.test:.3%} |")
    subset = clips[(clips.feature=="adjusted_t4")&(clips.phase=="test")&(clips.profile=="H6")]
    lines += ["", f"H6 下，减速后的 Batch-4 耗时在 {subset.clipped.sum()/subset.candidates.sum():.2%} "
              "的候选观测中超过编码上限。T4 上的 BERT 执行满批需 160 ms，减速时为 240 ms，"
              "会被映射到 180 ms 对应的上界。U3 和 H5 未发生该项截断。",
              "", "时间特征使用既有 180 ms 最大 SLO 尺度，严格超过上限才计为截断。"
              "批次完成余量超出正负一个任务 SLO 时截断，预计同类任务数超过 4 时满批进度饱和。"
              "归一化只影响策略输入，模拟器和本地重排仍采用未截断的真实批次时间。", "",
              "## 6. 复现协议", "",
              "### 训练与测试", "",
              "沿用[历史验证选型](../ppo_gate_algorithm_comparison/final/validation_selection_summary.csv)"
              "和[延长预算协议](../ppo_gate_algorithm_comparison/baseline_budget_check/report.md)。"
              "原实验按三个副本第 72 轮的静态验证平均有效吞吐量选定共同变体，再延长到 144 轮。"
              "本次仅读取超参数，重新初始化所有模型，固定测试第 144 轮。", "",
              "- BAC-PPO 与 A2C 共用结构相同的节点 Actor 和全局 Critic，各有两层 128 单元隐藏层，"
              "Adam 学习率 0.0006，连续时间 GAE 的 ρ 为 1、λ 为 0.95，价值系数 0.5，熵系数 0.0025。"
              "PPO 比率裁剪 0.2，每轮 6 轮次、每批 256，联合梯度裁剪 0.5。"
              "A2C 每 256 次决策或到达边界进行一次更新，Actor 与 Critic 分别裁剪至 0.5。",
              "- DQN 使用共享节点 Q 网络，将节点向量、节点均值和全局特征拼接为 67 维输入，"
              "两层 128 单元 ReLU，32 步回报，目标网络最大 Q，Huber 损失，Adam 学习率 0.0003。"
              "奖励乘 0.1，按 exp(−Δt) 折扣。每 4 步采样 64 条经验，每 250 次优化同步目标网络，梯度裁剪 10。"
              "回放容量为 40 万与本副本总步数的较小值。ε 从 1 线性衰减到 0.05，"
              "用前 72 轮决策数的 90% 衰减，此后保持下限。测试按最大 Q 选动作。",
              "- 三种学习方法共享节点特征、全局信息和合法动作约束。PPO 和 A2C 按策略分布采样，"
              "Actor 使用每节点 30 维，Critic 使用展开后的 277 维。所有方法使用相同的安全重排，"
              "仅执行 Batch-1 或同类型 Batch-4。系统成本为未完成任务持有时间积分加违约数，"
              "两项系数均为 1，成本率除以测量时长。训练以相邻决策间的负成本增量为奖励。",
              "- 每个训练副本使用独立的工作负载、扰动和配置序列。对应副本跨算法共享轨迹和配置。"
              "到达率为 260 请求/s，每轮 8 秒，外加 1 秒自举余量，在首个越过边界的到达状态自举。"
              "第 2–6 秒一个中心额外延迟 20 ms，三个节点计算时间变为 1.5 倍。每六轮将 H1–H6 随机排列一次。",
              "- 正式测试在 Combined 下预热 5 秒、测量 20 秒，扰动 8–16 秒，随后排空。"
              "到达种子 215001–215010，扰动种子增加 200000，动作采样种子增加 600000。"
              "所有算法、配置和副本按到达率和种子配对。P99 ≥ 1 秒或队列峰值 ≥ 50 视为异常，全部保留。",
              "- 在相同环境与负载内，训练副本和测试种子分别有放回抽样，取交叉配对差的均值，"
              "共 10,000 次，报告第 2.5 和 97.5 百分位。对确定性 Greedy，每个种子的唯一结果与三个副本分别配对。"
              "各指标均使用边际区间。", "",
              "### 实际交互预算", "",
              "| 算法 | 副本 1 | 副本 2 | 副本 3 | 合计 |", "|---|---:|---:|---:|---:|"]
    for name in (BAC,"DQN","A2C"):
        totals = train[train.algorithm==name].groupby("replica").steps.sum()
        lines.append(f"| {name} | " + " | ".join(f"{n:,}" for n in totals) + f" | {totals.sum():,} |")
    lines += ["", "### 批处理吞吐加速比", "",
              "满批耗时为四倍单任务时间除以表中加速比。各列 Batch-1 分别为 18、32、35、60 ms。"
              "U3 是训练时未出现的统一配置。H5 与 H6 已在训练中出现，测试使用新轨迹。全部为合成校准数据。", "",
              "| 配置 | A100 ResNet | A100 BERT | T4 ResNet | T4 BERT | 每副本训练轮数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for profile in ("U3",*run.TRAIN):
        lines.append(f"| {profile} | " + " | ".join(map(str,run.be.PROFILES[profile]))
                     + (" | 0 |" if profile=="U3" else " | 24 |"))
    lines += ["", "### 文件与命令", "",
              "[协议](protocol.json) · [预检](smoke/smoke.json) · [训练](training_summary.csv) · "
              "[检查点](checkpoint_summary.csv) · [独立验证](validation_summary.csv) · "
              "[逐场](episode_summary.csv) · [主实验](main_performance_summary.csv) · "
              "[总体](performance_summary.csv) · [配对区间](paired_summary.csv) · "
              "[副本](replica_summary.csv) · [截断率](feature_clipping_summary.csv) · "
              "[门控对照](gate_comparison_summary.csv)", "",
              "在项目根目录运行以下命令。第一条启动或续跑，第二条仅从已有汇总数据重建报告和图，"
              "第三条只重绘图。第四条需要本地 models 子目录中的完整训练状态，"
              "用于核验检查点并以原始编码器复放第 144 轮验证。", "",
              "```bash", "python -m src.experiments.dynamic_batch_efficiency_comparison",
              "python -m src.experiments.dynamic_batch_efficiency_comparison --summarize",
              "python -m src.experiments.dynamic_batch_plots", "python -m src.experiments.dynamic_batch_verify", "```"]
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def summarize(output):
    def read(name):
        return pd.read_csv(output / (name+"_summary.csv"), float_precision="round_trip")
    identity = run.file_sha256(output/"protocol.json")
    raw, train, val, saved = [read(k) for k in ("episode","training","validation_episode","checkpoint")]
    checksums = saved.set_index(["algorithm","replica","rollout"]).sha256.to_dict()
    validate_training(train, val, saved, checksums, identity)
    validate(raw, ["main","gate"], identity, checksums)
    validation = val.groupby(["algorithm","replica","horizon"])[METRICS].mean().reset_index()
    perf = aggregate(raw, GROUPS)
    replica = aggregate(raw, [*GROUPS,"replica"])
    diff = paired(raw)
    routes = breakdown(raw.rename(columns={"algorithm":"method"})).rename(columns={"method":"algorithm"})
    clips = clipping(train,raw)
    for name, table in dict(performance=perf, replica=replica, paired=diff, routing=routes,
            validation=validation, feature_clipping=clips, main_performance=perf[perf.algorithm!=GATE],
            main_paired=diff[diff.left==BAC], gate_comparison=diff[diff.left==GATE],
            gate_performance=perf[perf.algorithm.isin([BAC,GATE])]).items():
        run.save_csv(table, output / f"{name}_summary.csv")
    from src.experiments.dynamic_batch_plots import plot_all
    plot_all(output)
    make_report(output, perf, diff, replica, routes, clips, train, validation)
    run.be.save_atomic(output/"progress.json", dict(stage="complete",rollouts=1296,validation=162,
                       main=1200,gate=360,report="report.md"))
    print(f"Report ready: {output / 'report.md'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=run.OUTPUT)
    summarize(parser.parse_args().output)
