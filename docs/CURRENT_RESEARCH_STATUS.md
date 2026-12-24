# Current Research Status / 当前研究进度

更新日期为 2026-12-24。本次补充论文四算法综合对比，原有 RR、DQN 和异质收益实验作为历史记录保留。

## 1. 当前结论

论文综合对比中的 **BAC-PPO** 对应历史 **PPO-Gate-144**，采用三元感知全局 PPO、固定本地重排与推理阶段积压门控。Static-260 训练固定网络与算力的外部扰动，任务到达、队列和组批状态仍随时间变化。冻结权重后，在留出的动态 Combined 场景评估跨场景表现。

[最终综合对比](../outputs/final_paper_baseline_comparison/report.md)复用 240 场学习算法测试并补跑 80 场贪心测试。相对 Greedy、BA-Greedy、A2C，BAC-PPO 在四档负载的 Goodput 提升和违约率下降均有配对区间支持。240 档 P99 比 BA-Greedy 高 1.35 ms，区间包含零。全组唯一严重积压出现在 A2C 的 300 档，队列峰值达到 56。

### 历史研究与补充对照

- [动态算网与异质批处理实验](../outputs/dynamic_batch_efficiency_comparison/report.md)从头训练了 9 个模型，完成 1,200 场主实验和 360 场门控补充实验。关闭门控时，BAC-PPO 的平均有效吞吐量在 12 个组合中的 10 个高于 BatchAwareGreedy，但所有组合的配对 95% 区间均包含零。使用相同权重开启门控后，尾部异常从 60 场降至 0 场，11 个组合的平均有效吞吐量下降。
- [批处理收益敏感性实验](../outputs/batch_efficiency/report.md)完成 7,040 场冻结评测。存在计算收益时，PPO-Gate 在 40 个环境与负载组合中的平均有效吞吐量均高于 BatchAwareGreedy，其中 39 个组合的配对 95% 区间支持提升。无收益时，四档负载均无法确认这一优势。
- Combined 场景下，最终四档负载评测在 **240、260、280 tasks/s** 通过预设 GO 判据；**300 tasks/s 未通过，Overall GO = False**。
- 混合方案在四档负载上的 SLO goodput 和违约率均优于 `BatchAwareGreedy`，但门控存在吞吐代价，P99 也并非在每档负载都优于基线。
- PPO-Gate 的新一轮论文基线对比覆盖 DQN（32-step）、RR 和 A2C。四档负载下 goodput、违约率、平均时延及 P99 的配对区间均支持改善。300 请求/s 下裸 PPO 有 4/30 次队列深度达到 50，PPO-Gate 为 0/30。
- 延长 DQN 和 A2C 至 144 个 rollout 后，A2C 的动态性能明显改善，尾部事故由 42/120 降至 1/120。A2C-144 与 PPO-Gate-72 的四档 goodput 和 P99 配对区间均跨零。DQN-144 的静态性能改善，动态 P99 仍存在大幅波动和严重过载。原同预算结果与长训练结果应共同报告。
- [PPO 同步延长至 144 轮](../outputs/ppo_gate_algorithm_comparison/ppo_budget_check/report.md)后，PPO-Gate-144 对 A2C-144 的有效吞吐量、违约率、P99 改善在四档均有配对区间支持。300 档裸 PPO-144 和 PPO-Gate-144 有效吞吐量分别为 278.33、269.75 请求/s，平均队列峰值为 13.53、8.20，尾部事件均为 0/30。门控仍可降低队列峰值，在 280 和 300 档有吞吐量代价。原正式 GO 判定基于另一批 72 轮测试。
- 最新 Combined-260 同轨迹对照中，**裸静态 PPO 的平均 goodput、违约率和 P99 最好**。静态组加门控压低最坏队列峰值，动态组加门控改善吞吐和尾延迟，门控收益随提议策略而变。
- 当前动态训练配置未显示可跨副本复现的评测优势。历史动态副本出现尾部事故，独立验证集能筛掉不合格权重。重训后的六个副本都选中第 72 轮，选点没有改变同批留出表现。
- 旧的“网络时延越大，选择概率就应越低”判据不适用于存在组批与队列外部性的所有状态。当前证据仍不足以宣称 PPO 已稳定学会五类信息的联合使用。
- [144 轮批处理感知消融](../outputs/ppo_batch_awareness/report.md)已完成。保留重排、关闭门控后，三元 PPO 在 260、280、300 请求/s 的平均 P99 分别比二元 PPO 低 19.25、31.05、128.24 ms，三档配对区间均低于零。满批任务占比变化方向因副本而异。
- [本地重排对照](../outputs/ppo_local_reorder/report.md)固定三元 PPO-144 权重并关闭积压门控。280 请求/s 下，重排相比 FIFO 的有效吞吐量提高 2.57 请求/s，违约率下降 0.917 个百分点，P99 降低 9.41 ms。300 档的平均改善更大，但副本差异较大。
- 另一个 72 轮五类观测消融实验已有 15 个本地训练 checkpoint 和完整训练记录，尚未形成正式评测报告。
- 中文第三章已按系统模型、时延与批处理模型、问题与目标重写；领域文献池与阅读记录已形成，创新性与逐项方法对照仍待完善。

正式四档结果见[最终 Combined 多负载报告](../outputs/global_ppo_final_combined_load_benchmark/report.md)和[总体判定](../outputs/global_ppo_final_combined_load_benchmark/overall_verdict.csv)。近期 Combined-260 对照使用新种子及不同权重，按各自协议报告。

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

### 批处理加速比与异质性

固定在统一 2 倍加速下训练的 144 轮权重，保持单任务耗时不变，按 GPU 与任务类型设置满批耗时 `T4 = 4 × T1 / η`。11 种合成配置分别测试 240、260、280、300 请求/s，共用 Combined 留出轨迹 214001–214010。每种学习策略使用三个副本，确定性的 Greedy 每条轨迹只运行一次。以下均为逐项配对 95% bootstrap 区间，未校正多重比较。不同环境的服务能力随加速比变化，结论限于相同绝对到达率下的对照。

![四项策略对照的有效吞吐量差](../outputs/batch_efficiency/efficiency_overview.png)

- **异质收益。** 六种异质配置共 24 个组合，PPO-Gate 相对 BatchAwareGreedy 的有效吞吐量有 23 个区间完全高于零。H6 的 300 档平均提升 31.12 请求/s，区间为 [−3.48, 63.93]。
- **真实收益观测。** 关闭门控并固定权重和本地重排，仅把全局观测中的加速比固定为 2 作为对照。异质环境中 720 对试验均出现路由差异，但只有 3/24 个组合的区间支持有效吞吐量提升。暂不能据此断言模型已充分利用异质收益。
- **门控代价。** 与关闭门控相比，门控在 44 个组合中均降低平均队列峰值，其中 40 个区间支持降低。23 个组合的有效吞吐量区间支持下降。统一 1.5 倍、300 请求/s 时，平均队列峰值从 29.03 降至 22.90，有效吞吐量减少 68.17 请求/s。
- **无收益边界。** 允许组批但不节省计算时间时，三元 PPO 相对二元 PPO 在 280、300 档分别少完成 22.76、22.08 个按时请求/s。两档均严重过载。

详见[逐场记录](../outputs/batch_efficiency/episode_summary.csv)、[配对区间](../outputs/batch_efficiency/paired_summary.csv)及[实验口径与复现步骤](../outputs/batch_efficiency/report.md)。后续的[收益随机化训练](../outputs/dynamic_batch_efficiency_comparison/report.md)单独报告。

### 三种 FIFO 基线与完整方案的系统对照

[FIFO 基线实验](../outputs/ppo_gate_algorithm_comparison/fifo_baselines/report.md)包含 400 场动态测试。RR、DQN 和 A2C 保留队首满批能力，DQN 和 A2C 均在 FIFO 下从头训练 144 轮。PPO-Gate 沿用 144 轮重排权重和推理门控。300 档四组有效吞吐量依次为 117.71、73.34、140.37、269.75 请求/s。PPO-Gate 相对 A2C 的差距从统一重排时的 17.46 增至 129.37 请求/s，包含训练和执行规则的变化。该实验支持完整方案比较，单独研究学习算法时仍需统一本地规则。

### PPO-Gate 与 DQN、RR、A2C 的论文基线对比

学习算法统一采用 Static-260 训练，在新的 10 条 Combined 留出轨迹（211001–211010）与四档负载 240/260/280/300 请求/s 上评估。DQN 和 A2C 各用三个副本、72 个 rollout、150,047 个决策，并按独立静态验证选取配置，最终 DQN 使用 32 步回报。RR 采用轮转路由，裸 PPO 用于门控消融。PPO-Gate 在四档负载的 SLO goodput、违约率、平均时延及 P99 均优于 DQN、RR、A2C，配对 95% bootstrap 区间支持上述指标的改善。PPO-Gate 的 120 场评估均无 P99 ≥ 1 秒或最大队列深度 ≥ 50 的事件。300 档相对裸 PPO 仍有 goodput 损失。结果与历史正式评测采用不同种子，具体对比见[完整报告](../outputs/ppo_gate_algorithm_comparison/report.md)和[最终性能汇总](../outputs/ppo_gate_algorithm_comparison/final/performance_summary.csv)。

训练预算敏感性检查精确复现 DQN 与 A2C 的六份 72-rollout 权重，再训练至 144 轮（299,702 个决策）。A2C 在 300 档的平均 goodput 从 179.02 升至 252.29 请求/s，P99 从 6.039 秒降至 0.226 秒，PPO-Gate-72 同档为 252.18 请求/s 和 0.204 秒。DQN-144 的动态过载仍明显。该结果支持在当前实现下讨论训练预算敏感性与队列风险，同时保留 A2C 的长训练结果。 [训练预算复测](../outputs/ppo_gate_algorithm_comparison/baseline_budget_check/report.md)

同预算裸 PPO 与 PPO-Gate 的配对结果显示，四档最大队列深度的改善区间均排除零，P99 差值区间均跨零。300 档平均最大队列深度由 20.33 降至 9.17，系统 goodput 由 260.70 降至 252.18 请求/s。门控贡献主要体现在过载风险控制，后续可在更强扰动下进行裸 PPO、PPO-Gate、A2C 与 A2C-Gate 的同协议对照。当前 PPO 和 A2C 的采样片段、更新频次和梯度裁剪存在差异，概率比裁剪的独立效果需要仅改变 PPO-Clip 的消融验证。 [门控配对区间](../outputs/ppo_gate_algorithm_comparison/final/paired_summary.csv)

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

### 3.4 静态与动态训练的配对评测

使用原版 Static-260 和 Combined-260 各 3 个 72-rollout 副本，在 260 tasks/s、10 条留出轨迹上配对测试 Static、Network-only、Compute-only 和 Combined，均关闭门控。Combined 扰动期间，静态组和动态组的平均 SLO goodput 为 **242.45** 与 **209.65 tasks/s**。动态组第 3 个副本在 Combined 的 10/10 条轨迹上出现秒级 P99 与队列深度超标，在 Static 上也有 6/10 条出现相同事件。该结果表明现有动态训练协议的副本差异很大，无法概括为动态训练普遍劣于静态训练。

同状态反事实回放覆盖 40 个决策状态，每个状态使用 16 条配对的未来到达轨迹，共 17,280 条代价分支。两组在部分算力排序反转状态下，都把动作概率向代价更低的节点移动。动态组的额外收益以及两组的网络侧方向性尚无稳定证据。回放结论限于共同贪心续策和 0.6 秒代价窗口。[交叉评测与反事实回放](../outputs/global_ppo_dynamic_response/report.md)

### 3.5 独立验证选点与同轨迹门控消融

两组共 6 个副本按原配置重训，每 6 轮保存，得到 72 个候选。用 6 条动态验证轨迹先筛除尾部超标候选，再按平均 goodput 排序。6 个副本均选中自身第 72 轮，随后在 10 条新留出轨迹上与同批固定 72 轮的指标逐条一致。重训权重未逐张量复现原版。原版动态第 3 副本在实际保存的 24、48、72 轮中均未通过筛选，其 72 轮仍在 9/10 条新测试轨迹上出现尾部事故。[独立验证选点报告](../outputs/global_ppo_checkpoint_selection/report.md)

同批 Combined-260 留出测试（181201–181210）的整段结果如下。PPO 采用重训后选中的权重，所有策略沿用固定本地重排。

| 策略 | SLO goodput (tasks/s) | 违约率 | 平均 P99 (ms) |
| --- | ---: | ---: | ---: |
| 裸静态 PPO | 251.20 | 2.99% | 164 |
| 静态 PPO + 门控 | 249.00 | 3.84% | 167 |
| 裸动态 PPO | 221.64 | 14.38% | 252 |
| 动态 PPO + 门控 | 231.90 | 10.43% | 178 |
| BatchAwareGreedy | 222.07 | 14.21% | 168 |
| BatchAwareGreedy + 门控 | 220.23 | 14.92% | 169 |

- 静态组加门控后，goodput 降低 **2.20 tasks/s**，平均 P99 增加 **3.81 ms**，最坏队列峰值由 **12 降至 8**。两者均为零尾部事故。
- 动态组加门控后，goodput 增加 **10.26 tasks/s**，平均 P99 降低约 **74 ms**，尾部事故由 **1/30 降至 0/30**。相同门控对 BatchAwareGreedy 的 goodput 改善未得到支持。动态 PPO + 门控与 BatchAwareGreedy + 门控的 goodput 差值区间跨零。
- 正式主方案的门控在较高负载下更能体现风险和吞吐之间的权衡。正式 280 tasks/s 实验中，平均 P99 由 **275 ms 降至 202 ms**，队列爆炸由 **2/30 降至 0/30**，相对裸 PPO 的 goodput 损失 **3.60%**。300 tasks/s 未通过预设的干预率和吞吐损失检验。

[同轨迹比较与配对区间](../outputs/global_ppo_checkpoint_selection/report.md#同轨迹基线比较)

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
| 网络信用复测 | 固定 36 个状态和节点对，首轮 5 个均值翻转在两批各 64 条新未来轨迹上均未复现。 | [固定节点对复测](../outputs/network_credit_diagnostic/fixed_pair_replay/report.md) |
| 信用估计训练与单步控制 | 加入线性未来到达基线后，Network-only 组 5 个副本的 goodput 全部下降。冻结 PPO 反事实信用与同幅度更新试验中，600 ms 参考信号仍有较大估计误差，替代信用未稳定改善动态组。 | [四组训练](../outputs/network_credit_training_control/report.md)、[匹配更新](../outputs/network_credit_matched_update/report.md) |
| 队列失控与后期更新 | 原 Combined 第 3 副本的首发事故节点均为 A100，16 条事故轨迹中均有入队速率超过完成速率；短时分流使局部队列峰值全部下降。原始第 48 轮已存在 Combined 尾部风险，第 71、72 次更新进一步强化积压节点偏好。精确更新复现显示第 71 次对 T4 的负优势、第 72 次高积压 A100 的正优势是重要影响样本。 | [闭环事故复盘](../outputs/global_ppo_queue_failure_replay/report.md)、[逐轮检查点复盘](../outputs/global_ppo_queue_checkpoint_replay/report.md)、[第 71、72 次更新样本归因](../outputs/global_ppo_queue_checkpoint_replay/late_update_attribution/report.md) |

当前应分别回答两个问题：混合方案在既定场景中能取得什么性能，以及 PPO 的联合状态使用和动作信用机制有哪些可靠证据。门控改善性能不等于训练信用已修复，旧的网络单调探针失效也不等于联合感知已成立。

## 5. 联合观测与本地执行规则消融

### 5.1 144 轮算网二元与算网批处理三元 PPO 对照

[本次实验](../outputs/ppo_batch_awareness/report.md)保持本地重排和最大批量 4，关闭积压门控。二元组从头训练，训练和推理屏蔽 13 项显式批处理特征。三元组复用第 144 轮权重。每组 3 个 Static-260 副本，在 213001–213010 的新 Combined 轨迹上共运行 240 场。两组都保留任务类型、SLO、队列和积压等基础观测。

四档有效吞吐量平均增加 2.71、5.58、12.24、26.55 请求/s，240 和 300 档的配对区间排除零。300 档二元组出现一次队列峰值 162 的尾部事件，主结果保留该场。事后成对移除后，三元组仍平均多完成 25.11 个按时请求/s，P99 低 54.42 ms。只有副本 3 的满批任务占比提高，无法据此断言更多组批导致改善。该实验单独评估批处理特征的增量作用，网络感知的独立贡献仍待验证。

### 5.2 冻结三元 PPO 的本地执行规则对照

[本次实验](../outputs/ppo_local_reorder/report.md)沿用 5.1 的三元组权重和动态轨迹，两组均关闭积压门控并保留最大批量 4，仅在测试时切换 FIFO 与安全重排。重排组 120 场结果与 5.1 一致。260、280 档的有效吞吐量与违约率差值区间排除零，P99 仅在 280 档区间排除零。300 档平均有效吞吐量增加 5.12 请求/s，净增按时请求的 92.9% 来自副本 1。被越过的任务中有 211 个从按时变为超时，57 个从超时变为按时。解释收益时应同时考虑这一代价，以及队列变化对后续 PPO 选点的影响。

### 5.3 72 轮五类观测消融待评测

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

1. **补齐高负载门控对照。** 在新的同轨迹 Combined-280/300 测试中比较裸静态 PPO、静态 PPO + 门控和 BatchAwareGreedy + 门控，量化相同门控下 PPO 的增量价值。
2. **完成联合观测消融并整理论文实验章。** 核对已有 15 个 checkpoint，分别报告裸 PPO 与混合方案的消融结果。将正式四档负载结果作为主性能证据，保留 300 未通过、240 P99 代价和门控吞吐损失，并用近期同轨迹实验说明训练场景及门控作用。
3. **补齐方法章与相关工作对照。** 延续第三章的符号与实现边界，明确 PPO 路由、固定本地规则、推理门控各自的职责；先完成状态、动作、时间尺度、在途任务与门控机制的逐项比较，再确定贡献表述。
4. **若继续信用分配研究，先检查期望目标收敛。** 最新 MC 审计建议仅将未来采样数提高至 K=64；这是待执行方向，尚无对应完成结果，不能先将 K=32 当作真值或宣布训练修复成功。
