# 第三章初稿：证据与引用记录

更新时间：2026-10-18。正文：paper/sections/system_design_zh.md。

## 写作范围

基于既定的三个小节重写中文第三章：系统模型与执行过程、时延与批处理模型、问题定义与优化目标。保留 Markdown 形式，不创建额外的 LaTeX 或 Word 版本。

原中文草稿完整保存在 system_design_zh_before_chapter3_restructure.md。其全局 PPO、本地重排、门控与训练材料可继续用于第四章；本次未改写英文草稿或算法代码。

## 文献支持范围

| 正文编号 / 引用键 | 支持的具体论述 | 本次核对位置 | 正文来源 |
|---|---|---|---|
| [1] Shen2019nexus | 批处理影响计算成本和时延，资源安排与分发需要考虑组批 | Nexus §4、§6 | https://yuchenjin.github.io/papers/sosp19-Nexus.pdf |
| [2] Crankshaw2017clipper | 组批吞吐/资源收益与时延之间存在权衡 | Clipper §4.3、§4.3.1、§4.3.2 | https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf |
| [3] Gujarati2020serving | goodput 排除超时及超过 SLO 的响应 | Clockwork §6.1，452 页 | https://www.usenix.org/system/files/osdi20-gujarati.pdf |

书目信息使用现有 references.bib。三个编号是本章临时编号，合并全文时按最终首次出现顺序重排。

以上文献不用于证明本项目的积压公式、合成服务时间、门控有效性或实际硬件收益。正文未引用只核实到摘要的 Coinf、DRS，也未将 PPO/GAE 提前作为本章模型依据。

## 实现与公式对照

| 内容 | 对应实现 |
|---|---|
| 节点支持集合、到达立即路由、网络时延在分配时固定 | src/core/simulator.py：valid_node_mask、dispatch、_policy_dispatcher |
| GPU 串行且不抢占、执行开始时固定减速因子、批内任务同时完成 | src/core/queue_control.py：_node_worker |
| 只使用单任务/完整批次、不为凑批主动等待 | src/core/compute_node.py：pop_next_execution_unit；src/core/queue_control.py：select_execution_unit |
| 本地重排规则固定、在途同类型计数 | src/rl/global_batch_aware_ppo_trainer.py：SafeReorderGlobalSimulator |
| 已承诺积压 | src/core/compute_node.py：committed_backlog；src/core/simulator.py：estimated_service_time、dispatch |
| 合成服务时间画像 | data/benchmark_profiles.csv：source_type |
| 持有成本积分、截止时间事件计数 | src/core/simulator.py：_advance_holding_cost、_deadline |
| 成本增量的负值作为训练奖励 | src/rl/global_batch_aware_ppo_trainer.py：collect |
| SLO 满足为完成时延不超过目标 | src/core/task.py：slo_met |
| 按到达窗口统计，排空后判定结果，goodput 分母为窗口长度 | src/core/simulator.py：run；src/metrics/collector.py：build_task_results、build_summary |

## 关键表达边界

- H(t) 是统计任务的未完成数量对时间积分；训练片段上的增量不能未经说明当作完整生命周期成本。
- M(t) 明确定义为截止时间检查事件记录的计数；slo_met 使用最终时延不等式。正文没有声称二者在所有事件边界逐项等价；若后续精确讨论等时完成情形，需要核对事件顺序。
- 式（3-6）定义学习反馈依据，没有将训练中的时间折扣省略后宣称与某个无折扣有限时域最优解完全等价。
- global routing 是学习动作，本地规则固定，推理阶段门控作额外干预；没有写成所有模块均被联合学习优化。
- W_i(t) 表示已承诺工作量；B 表示完整批大小，r_i(t) 表示当前执行剩余时间。第四章应统一这些符号，门控比值另用符号，避免旧草稿的 B_i/r_i 含义冲突。
- 网络只用中心相关时延参数表达，不引入代码中没有的带宽分配、链路竞争或返回传输。
- 正文为模型与目标初稿，没有加入任何性能改善数字、形式化稳定性结论或实测画像声明。

## 后续排版

正文目前只有文字与公式。系统架构图和集中符号表可以在确认表达后补充，正文没有引用尚不存在的图号。最终会议信息、模板与页数尚未确定，因此本次未按特定会议限制裁剪或排版。
