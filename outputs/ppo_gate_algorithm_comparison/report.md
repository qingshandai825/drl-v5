# PPO-Gate 与 DQN、RR、A2C 的跨环境性能对比

[144 轮同预算对比](ppo_budget_check/report.md)统一使用本地重排。[FIFO 基线补充实验](fifo_baselines/report.md)对比三种 FIFO 基线与保留重排和门控的完整方案。下文保留原 72 轮结果。

## 实验协议

PPO-Gate 指静态训练的 Global PPO，在推理时使用 SLO 归一化承诺积压门控（阈值 1.0）并采用固定本地重排。四条主对比曲线为 PPO-Gate、DQN、RR、A2C，另外保留同一权重的裸 PPO 作为门控消融。

- DQN、A2C 从头在 Static-260 中训练，各 3 个独立初始化副本。PPO-Gate 和裸 PPO 复用原正式评测固定的 72-rollout 权重。学习策略对应相同初始化种子、工作负载种子 `78001–78072`、每轮 8 秒的训练决策与 1 秒 bootstrap 裕量。训练过程的验证使用静态场景和与测试分离的种子 `79001–79003`。最终统一使用固定的第 72 轮权重。
- DQN 使用完整的 GlobalBatchAwareEncoder 观测，采用 DQN 的目标网络最大 Q 值、经验回放、Huber 损失及 ε-greedy 探索。时序折扣与 PPO 一致，为 `exp(-rho * delta_t)`。首先测试完整向量 MLP 和共享节点 Q 网络；进一步测试共享节点 Q 网络、32 步回报、学习率 0.0003、奖励数值缩放 0.1 的组合。目标网络每 250 次优化更新同步一次。最终论文图表将明确标注静态验证选出的 DQN 变体。
- A2C 使用与 PPO 相同的 Actor/Critic、连续时间优势估计、损失系数及学习率。候选一每次收集最多 64 个决策并联合裁剪梯度，候选二收集最多 256 个决策并分别裁剪 Actor、Critic 梯度，均做一次 on-policy Actor-Critic 更新。Actor 用对数策略乘优势的目标，Critic 使用相同回报估计，包含熵正则。各学习策略拥有相同的交互决策预算，具体优化频次遵循各算法实现。
- RR 对支持当前任务的节点轮转。所有算法共享动态算网环境、固定本地 `SafeBatchReorderHeuristic`、批大小 4、任务类型与 SLO、全系统持有成本及超时惩罚。DQN 测试采用合法节点的最大 Q 值，PPO 与 A2C 按其训练的策略分布采样。
- 评估使用 Combined 场景，网络和计算扰动均位于仿真 8–16 秒，预热 5 秒、测量 20 秒。测试负载为 240、260、280、300 请求/s。初始候选的探索性评估使用 `210001–210010`；最终在静态验证集上按三个副本的第 72 轮平均 goodput 选择每个学习算法的一个共同配置，使用新的配对到达种子 `211001–211010` 评测。各策略在相同负载、种子下使用完全一致的工作负载和扰动轨迹。每档每种学习策略为 3 副本 × 10 测试种子，RR 为 10 个种子。
- 主指标为 SLO goodput、违约率及 P99 端到端延迟，同时报告平均延迟、P95、等待时延、最大队列深度和系统成本率。PPO-Gate 与各基线的差值按副本和环境种子交叉 bootstrap，报告 95% 区间。RR 无训练副本，在配对计算中按环境种子共享。

算法依据：[Mnih 等，DQN，Nature 2015](https://doi.org/10.1038/nature14236)，[Mnih 等，A3C，ICML 2016](https://arxiv.org/abs/1602.01783)，[OpenAI Baselines A2C](https://openai.com/index/openai-baselines-acktr-a2c/)，[Schulman 等，PPO，2017](https://arxiv.org/abs/1707.06347)。本实验将这些方法适配到同一个异构推理调度系统。

## 静态验证选型

| 算法 | 配置 | 三副本平均 SLO goodput（请求/s） |
| --- | --- | ---: |
| DQN | 完整向量 MLP，单步回报 | 33.57 |
| DQN | 共享节点网络，单步回报 | 157.35 |
| DQN | 共享节点网络，32 步回报 | **231.49** |
| A2C | 64 步片段，联合梯度裁剪 | 0.18 |
| A2C | 256 步片段，分别裁剪 | **230.28** |

选择每个算法验证均值最高的公共配置，保留其全部三个副本。最终 DQN 应标为 **DQN (32-step)**，A2C 标为 **A2C**，两者均采用当前算网调度环境的适配实现。每份最终权重的训练决策数为 150,047，与原 PPO 训练清单一致。 [候选清单](final/candidate_summary.csv) · [静态选型](final/validation_selection_summary.csv)

## 最终动态评测结果

后续[训练预算敏感性实验](baseline_budget_check/report.md)将 DQN 与 A2C 延长至 144 个 rollout。A2C 的动态 P99 大幅降低，goodput 与原 PPO-Gate-72 接近，两项指标的配对差值区间在四档负载均跨零。DQN 仍有较严重动态过载。本节用于报告原统一训练预算下的结果。

520 场评估完成，各负载与种子下轨迹哈希一致。以下为独立种子 211001–211010 的均值。

| 负载（请求/s） | PPO-Gate goodput | DQN (32-step) | RR | A2C | 裸 PPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 240 | 234.98 | 166.96 | 106.20 | 195.26 | 234.98 |
| 260 | 248.85 | 137.53 | 110.00 | 198.64 | 249.22 |
| 280 | 255.81 | 124.89 | 115.00 | 190.70 | 259.10 |
| 300 | 252.18 | 123.09 | 118.86 | 179.02 | 260.70 |

| 负载（请求/s） | PPO-Gate 违约率 | DQN (32-step) | RR | A2C | 裸 PPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 240 | 2.09% | 30.43% | 55.75% | 18.62% | 2.09% |
| 260 | 4.14% | 46.99% | 57.63% | 23.46% | 4.00% |
| 280 | 8.42% | 55.28% | 58.82% | 31.73% | 7.24% |
| 300 | 15.77% | 58.89% | 60.29% | 40.19% | 12.92% |

| 负载（请求/s） | PPO-Gate P99 (ms) | DQN (32-step) | RR | A2C | 裸 PPO |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 240 | 156.77 | 2568.85 | 4289.84 | 2855.37 | 160.30 |
| 260 | 169.18 | 12214.39 | 6147.89 | 4455.71 | 177.25 |
| 280 | 184.54 | 19240.11 | 8058.11 | 4778.61 | 209.31 |
| 300 | 203.78 | 27277.45 | 10025.65 | 6039.03 | 283.64 |

相对 DQN、RR、A2C，四档负载的 SLO goodput、违约率、平均时延及 P99 的配对 95% bootstrap 区间均支持 PPO-Gate 改善。PPO-Gate 的 120 场评估均无 P99 ≥ 1 秒或最大队列深度 ≥ 50 的事件。裸 PPO 在 300 请求/s 时有 4/30 场出现该类事件，门控使平均 P99 从 283.64 ms 降至 203.78 ms，平均 goodput 从 260.70 降至 252.18 请求/s。

RR 在相同的 40 场轨迹上按 GPU 类型复盘。240 档 A100、T4 按时完成量分别为 104.435、1.760 请求/s，300 档分别为 118.865、0 请求/s。RR 将约 5/9 的请求派往 T4，于是其 goodput 随负载增大仅缓慢上升，而最大队列深度均值从 111 增至 267.4。裸 PPO 的 4 场超标全部位于 300 档第 1 副本（队列峰值 50–57），这批测试中裸 PPO 也无秒级 P99。具体逐场数据可参见最终评估记录。

结论适用于本系统、当前静态训练预算和选定的算法变体，以及本批独立 Combined 测试轨迹。五个训练候选的静态验证过程已完整保留，DQN 和 A2C 在部分副本中仍发生队列过载。正式论文可用四条主算法曲线，并在门控消融中单列裸 PPO 的吞吐与尾部风险权衡。

[最终逐场数据](final/episode_summary.csv) · [性能汇总](final/performance_summary.csv) · [配对区间](final/paired_summary.csv) · [逐副本结果](final/replica_summary.csv) · [对比图 PNG](final/comparison.png) · [矢量图 PDF](final/comparison.pdf)

## 复现

```powershell
python -m src.experiments.ppo_gate_algorithm_comparison
python -m src.experiments.ppo_gate_algorithm_comparison --alternate --train-only --output-dir outputs/ppo_gate_algorithm_comparison/alternate_validation
python -m src.experiments.ppo_gate_algorithm_comparison --dqn-multistep --train-only --output-dir outputs/ppo_gate_algorithm_comparison/multistep_validation
python -m src.experiments.ppo_gate_algorithm_comparison --select-from outputs/ppo_gate_algorithm_comparison --output-dir outputs/ppo_gate_algorithm_comparison/final
```
