# Current Research Status / 当前研究进度

更新日期：2026-10-18。依据当前仓库内的实验报告、汇总数据、实现与论文记录更新；本次没有重新训练或运行性能实验。

## 1. 当前结论

项目已从 Global PPO 的学习失败诊断，推进到**冻结 Global PPO + 固定本地重排 + 推理阶段积压门控**的混合调度方案验证，并开始整理论文。

- Combined 场景下，最终四档负载评测在 **240、260、280 tasks/s** 通过预设 GO 判据；**300 tasks/s 未通过，Overall GO = False**。
- 混合方案在四档负载上的 SLO goodput 和违约率均优于 `BatchAwareGreedy`，但门控存在吞吐代价，P99 也并非在每档负载都优于基线。
- 旧的“网络时延越大，选择概率就应越低”判据不适用于存在组批与队列外部性的所有状态。当前证据仍不足以宣称 PPO 已稳定学会五类信息的联合使用。
- 五类观测消融的实现与测试已入库。本地已有 15 个消融训练 checkpoint 和完整的 72-rollout 训练记录，尚未形成正式评测报告，不能报告消融收益。
- 中文第三章已按系统模型、时延与批处理模型、问题与目标重写；领域文献池与阅读记录已形成，创新性与逐项方法对照仍待完善。

最新性能结论以[最终 Combined 多负载报告](../outputs/global_ppo_final_combined_load_benchmark/report.md)和[总体判定](../outputs/global_ppo_final_combined_load_benchmark/overall_verdict.csv)为准。早期诊断结果保留各自的 checkpoint、种子与协议边界。

## 2. 研究目标与当前执行架构

研究异构多计算中心的单阶段在线推理调度。全局策略联合观测 Network、Compute、Queue/Load、Batch、SLO，在任务到达时从支持该任务类型的节点中选择一个目标；当前拓扑包含 `N1` 至 `N9`。

```text
Task Arrival
→ GlobalBatchAwarePPOPolicy proposes a node
→ SLO-normalized backlog gate accepts or replaces the action
→ Network transfer to the selected node
→ Node Queue
→ SafeBatchReorderHeuristic
→ GPU execution
→ Completion
```

`SafeBatchReorderHeuristic` 是固定的本地控制器，负责节点内的执行单元选择与组批。当前学习动作是全局 Task-to-Node 路由；早期 Local PPO/DDQN 实验保留为历史诊断，不属于当前主方案。

当前门控由 [`QueueLyapunovSafetyFilter`](../src/policies/queue_lyapunov_safety_filter.py) 实现，正式评测配置为：

- `mode = enforce`，拒绝 `committed_backlog / task_slo >= 1.0` 的候选节点。
- PPO 提议通过检查则执行；否则选择通过检查的节点中 `BatchAwareGreedy` 成本最低者；没有候选通过检查时退回完整 `BatchAwareGreedy`。
- `max_delta_L = None`、`min_slo_slack = None`：当前运行的是 SLO 归一化积压门控，未启用 Lyapunov 漂移或完成时限余量约束。
- 门控仅在推理阶段干预，不更新 PPO 权重、奖励、观测或本地控制器。实现中的风险量与实验性队列控制结果，不构成形式化稳定性或逐任务 SLO 保证。

## 3. 当前主要性能证据

### 3.1 Static-260 开发集：保留的正面结果

固定 72-rollout、3 个训练副本的开发集比较：

| Policy | SLO goodput (tasks/s) | 违约率 | P99 E2E (s) |
| --- | ---: | ---: | ---: |
| Global PPO | 256.90 | 1.02% | 0.1507 |
| BatchAwareGreedy | 248.20 | 4.32% | 0.1321 |

该实验支持 goodput 与违约率改善，不支持 P99 优于基线，也不证明联合状态使用已得到完整验证。来源：[训练时长扫描](../outputs/global_ppo_training_horizon_scan/diagnosis.md)。

### 3.2 Combined-260：门控验证与 checkpoint 区分

早期[单 checkpoint 门控实验](../outputs/global_ppo_safety_filter_combined/report.md)使用 `global_ppo_gradient_clipping_isolation/joint_clip_current_replica_3_horizon_72.pt`。在其 10 个留出种子上，门控将 P99 从 **6.2813 s** 降至 **0.1904 s**，最大队列深度的跨种子均值从 **305.2** 降至 **6.6**。这是对该策略灾难性尾延迟的干预证据，不能与后续正式评测的裸 PPO 结果混用。

后续[跨副本门控验证](../outputs/global_ppo_safety_filter_replica_validation/report.md)改用 Static-260 训练的 `global_ppo_training_horizon_scan/replica_{1,2,3}_horizon_72.pt`，在 Combined-260、10 个新环境种子（150001–150010）上得到 `GO = True`：

| Policy | SLO goodput (tasks/s) | 违约率 | P99 E2E (s) | 最大队列深度均值 | 干预率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BatchAwareGreedy | 222.815 | 13.94% | 0.1667 | 6.7 | 0.00% |
| PPO，门控关闭 | 245.478 | 5.21% | 0.1873 | 10.9 | — |
| PPO，门控启用 | 244.240 | 5.69% | 0.1747 | 7.1 | 4.61% |

这批种子上的裸 PPO 也没有秒级 P99 或队列爆炸；门控主要收紧队列与尾部风险，并非每个副本、每个指标都改善。该结果与下面的最终评测使用不同的环境种子，数值分别报告。

### 3.3 最终 Combined 四档负载评测

协议冻结：上述 3 个 Static-260 checkpoint；Combined 场景；240/260/280/300 tasks/s；10 个新环境种子（160001–160010）；预热 5 s、测量 20 s；网络与计算扰动窗口均为 [8, 16] s；积压阈值固定为 1.0。

| 到达率 (tasks/s) | Policy | SLO goodput (tasks/s) | 违约率 | P99 E2E (s) |
| --- | --- | ---: | ---: | ---: |
| 240 | BatchAwareGreedy | 219.365 | 8.76% | 0.1550 |
| 240 | PPO + gate | 230.960 | 3.96% | 0.1660 |
| 260 | BatchAwareGreedy | 217.950 | 16.38% | 0.1766 |
| 260 | PPO + gate | 240.390 | 7.80% | 0.1813 |
| 280 | BatchAwareGreedy | 208.110 | 25.88% | 0.2021 |
| 280 | PPO + gate | 242.153 | 13.79% | 0.2019 |
| 300 | BatchAwareGreedy | 190.215 | 36.85% | 0.2348 |
| 300 | PPO + gate | 234.795 | 22.08% | 0.2382 |

| 到达率 (tasks/s) | 门控干预率 | 相对裸 PPO 的 goodput 损失 | GO |
| --- | ---: | ---: | --- |
| 240 | 2.76% | 0.52% | True |
| 260 | 6.77% | 1.67% | True |
| 280 | 13.04% | 3.60% | True |
| 300 | 23.05% | 5.87% | False |

GO 要求同时满足：goodput 高于、违约率低于 `BatchAwareGreedy`，平均 P99 不超过其 1.25 倍，最大队列深度的均值不超过其 1.5 倍，无任何评测运行出现 P99 ≥ 1 s 或最大队列深度 ≥ 50，平均干预率 < 15%，相对裸 PPO 的 goodput 损失 ≤ 5%。

**300 未通过的两项是干预率与 goodput 损失。** 四档负载均通过上述聚合 P99/队列比例与逐运行灾难检查。按当前已测试网格，最高通过负载为 **280 tasks/s**，不能据此当作物理容量上限或精确可持续负载边界。

统计解释与证据边界：

- 每个 PPO 条件为 3 副本 × 10 种子；相同环境种子跨副本共享，不能当作 30 个独立环境样本。正式报告提供 replica × seed 的交叉 bootstrap。
- 四档负载相对 `BatchAwareGreedy` 的 goodput 和违约率差值，其 bootstrap 95% 区间均支持改善；240 的 P99 显著变差，其余三档的 P99 差值区间跨零。
- GO 的比例、干预率与 goodput 损失判据主要依据聚合均值，不意味着每个种子或副本逐项通过。例如 280 档有 2/10 个种子的副本平均干预率超过 15%；300 档有 1/10 个种子的副本平均 P99 比例超过 1.25。

来源：[正式报告（含逐负载判据与置信区间）](../outputs/global_ppo_final_combined_load_benchmark/report.md)、[种子审计汇总](../outputs/global_ppo_final_combined_load_benchmark/seed_audit_summary.csv)。

## 4. 学习机制诊断：已更新的认识

以下是诊断链的阶段性结论，不是已经修复训练机制的声明，也不应跨 checkpoint 直接合并性能数值。

| 阶段 | 当前可支持的结论 | 证据 |
| --- | --- | --- |
| 表征、训练时长、输入与裁剪排查 | Actor 能表达节点排序，早期探针对 Queue、Batch、Compute 有正面结果；输入管线、特征缩放、网络变化不足、中心捷径或联合梯度裁剪未被确认为网络问题的根因。 | [Actor sanity](../outputs/global_ppo_actor_sanity/diagnosis.md)、[网络特征排查](../outputs/network_feature_learning_failure_diagnosis/diagnosis.md)、[中心身份排查](../outputs/center_identity_network_shortcut_diagnosis/diagnosis.md)、[裁剪隔离](../outputs/global_ppo_gradient_clipping_isolation/diagnosis.md) |
| 多因素与延迟信用 | 多因素干扰假说未得到支持；组批系统内，网络时延与最优节点并非普遍单调关系，旧网络探针不能单独判定“未学会网络”。延迟后果与中间动作信用混杂值得继续调查。 | [多因素诊断](../outputs/global_ppo_multifactor_interference_diagnosis/diagnosis.md)、[延迟信用诊断](../outputs/global_ppo_network_delayed_credit_diagnosis/diagnosis.md) |
| 与目标对齐的联合感知 | 冻结 PPO 未满足预设联合感知判据；SLO 信息的独立因果使用未证明。早期特征敏感性不能升级成五类信息贡献均已验证。 | [联合感知评估](../outputs/objective_aligned_joint_awareness/diagnosis.md) |
| 信用到更新的对齐 | 审计发现训练信用与动作价值错配；仅改变优势均值中心化未通过改善判据，不能认定其为主要根因。 | [信用到更新审计](../outputs/credit_to_update_alignment_audit/diagnosis.md)、[优势归一化隔离](../outputs/advantage_normalization_isolation/diagnosis.md) |
| 物理时域与归因范围 | 较长诊断时域可恢复部分动作价值信号，但物理时域信用控制未通过 Stage A，未进入完整训练；600 状态归因扩样也不支持仅靠自身任务或局部反事实信用解决问题。 | [信用显现](../outputs/action_consequence_credit_emergence/diagnosis.md)、[物理时域控制](../outputs/minimal_physical_horizon_credit_control/diagnosis.md)、[归因扩样](../outputs/stratified_attribution_sample_expansion/diagnosis.md) |
| 反事实目标与未来随机性 | 反事实估计器未通过留出集判据；后续发现期望目标尚未收敛，因此不能直接把失败归因于当前可观测状态不足。K=32、25,920 次分支的审计仍未通过收敛判据。 | [估计器验证](../outputs/counterfactual_action_value_estimator/diagnosis.md)、[状态与随机性审计](../outputs/observable_state_target_stochasticity_audit/diagnosis.md)、[MC 收敛审计](../outputs/counterfactual_expectation_mc_convergence/diagnosis.md) |

当前应分别回答两个问题：混合方案在既定场景中能取得什么性能，以及 PPO 的联合状态使用和动作信用机制有哪些可靠证据。门控改善性能不等于训练信用已修复，旧的网络单调探针失效也不等于联合感知已成立。

## 5. 联合观测消融：训练已有本地产物，正式评测待完成

[`global_ppo_joint_observation_ablation.py`](../src/experiments/global_ppo_joint_observation_ablation.py) 与[对应测试](../tests/test_global_ppo_joint_observation_ablation.py)已入库：

- 比较 `full`、`no_network`、`no_compute`、`no_queue_load`、`no_batch`、`no_slo`。五种消融从头训练，各 3 副本、Static-260、72 rollouts；`full` 复用冻结 checkpoint。
- 屏蔽在特征归一化后进行，并删除该信息源直接派生的特征；训练与推理使用同一掩码。
- 计划在 Combined 四档负载、种子 170001–170010 上评测 `off` 与 `enforce`。主因果比较使用裸 PPO；门控仍读取完整 Queue/SLO 状态，因此混合方案消融不能单独证明 Actor 使用了被移除的信息。

截至本次核对，本地 `outputs/global_ppo_joint_observation_ablation/` 的训练记录覆盖全部 15 组，每组 72 条 rollout，且有 15 个非空 `horizon_72.pt` 文件；已有自动检查和 smoke 通过记录，但未发现正式 `report.md` 或 `per_replica_summary.csv`。因此当前只记录训练完成的本地证据，不宣称正式评测完成或某类特征已证明有效。

该目录尚无 Git 跟踪的结果文件；checkpoint、训练曲线、JSON 检查记录被现有忽略规则排除。目录内 `checkpoint_manifest.csv` 仍将消融 checkpoint 标记为不存在，与实际文件不符；正式评测时需重新生成清单并核对哈希。GitHub 上目前可见的是实现与测试，不能据此认为本地训练产物也已同步。

## 6. 论文与文献整理进度

- [中文第三章](../paper/sections/system_design_zh.md)已在 2026-10-18 重构为三个小节：系统模型与执行过程、时延与批处理模型、问题定义与优化目标。[证据记录](../paper/notes/chapter3_evidence_zh.md)逐项关联公式、实现和引用。
- [重构前中文草稿](../paper/notes/system_design_zh_before_chapter3_restructure.md)保留了全局 PPO、本地重排、门控与训练材料，可用于第四章；[英文草稿](../paper/sections/system_design.md)未同步本轮中文结构，尚不是统一终稿。
- [论文结构分析](../paper/planning/senior_paper_structure_analysis_zh.md)与[文献阅读路线](../paper/literature/reading_guide_zh.md)已形成。[领域书目](../paper/literature/references.bib)含 17 条条目；正文可用证据状态各异，不能将全部条目视为已完成全文核查。
- [文献研究记录](../paper/literature/research_state.md)的检索日期为 2026-10-06。Coinf、DRS 与 DNN-Adapt 等补充候选仍有全文/摘要访问缺口；现有资料不支持“关键词组合即创新”的判断。

## 7. 当前限制与下一步

当前结论限于现有仿真、固定拓扑、任务组合、SLO 与 Combined 扰动配置。服务时间画像来自[合成校准数据](../data/benchmark_profiles.csv)，尚不支持真实硬件收益声明；当前 3 个冻结副本也不覆盖跨训练协议或更多独立训练批次的方差。奖励中的持有成本与截止时间代价，不能直接当作 P99 优化或稳定性证明。

下一步按现有证据缺口安排：

1. **完成联合观测消融的正式评测与报告。** 核对 15 个 checkpoint 与训练协议，更新清单；分别报告裸 PPO 与混合方案的主指标、置信区间、最差副本和灾难计数，将紧凑证据纳入版本管理。
2. **围绕已验证范围整理论文实验章。** 使用最终多负载报告作为主性能证据，保留 300 未通过、240 P99 代价与门控吞吐损失；不再用旧的联合裁剪实验代表当前混合方案。
3. **补齐方法章与相关工作对照。** 延续第三章的符号与实现边界，明确 PPO 路由、固定本地规则、推理门控各自的职责；先完成状态、动作、时间尺度、在途任务与门控机制的逐项比较，再确定贡献表述。
4. **若继续信用分配研究，先检查期望目标收敛。** 最新 MC 审计建议仅将未来采样数提高至 K=64；这是待执行方向，尚无对应完成结果，不能先将 K=32 当作真值或宣布训练修复成功。
