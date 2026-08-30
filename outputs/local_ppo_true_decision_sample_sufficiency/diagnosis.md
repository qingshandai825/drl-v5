# True-Decision Sample Sufficiency Experiment

## Verdict

- `TRUE_DECISION_SAMPLE_SCARCITY_CONFIRMED = False`
- `LOCAL_PPO_SAFE_AFTER_MORE_SAMPLES = False`
- `LOCAL_PPO_RETAINS_NET_BENEFIT = True`
- `TEMPORAL_CREDIT_ASSIGNMENT_LIMITATION_SUPPORTED = True`
- `READY_FOR_JOINT_ROUTING_QUEUE_RL = False`

本轮唯一实验变量是自然产生的 `TRUE_LOCAL_PPO_DECISION` 样本预算。Reward、observation、
normalization、Actor/Critic、PPO 超参数、action mask、simulator、workload、Batch profile 和
Global `BatchAwareGreedyFIFO` 均保持冻结。三个预算独立从相同初始化训练；90%/95%/100%
候选只按 mean validation episodic return 选择。

## A. 实际样本成本

| decision_budget | training_actual_true_decisions | selected_checkpoint_true_decisions | simulation_gpu_ready_events | episodes | true_decision_fraction | first_train_seed | last_train_seed | train_seed_count | selected_candidate | validation_return |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5000 | 5009 | 4650 | 307121 | 153 | 0.016310 | 61001 | 61153 | 153 | 90pct | -1661.011386 |
| 20000 | 20001 | 19097 | 1201370 | 598 | 0.016648 | 61001 | 61598 | 598 | 95pct | -1581.143497 |
| 50000 | 50007 | 50007 | 3646733 | 1819 | 0.013713 | 61001 | 62822 | 1819 | 100pct | -1535.435370 |

5k、20k、50k 训练最终分别获得 5,009、20,001、50,007 个 true decisions，经历
307,121、1,201,370、3,646,733 个 GPU-ready events 和 153、598、1,819 episodes。
所有 episode 的 seed 和场景/负载记录在 `train_seed_manifest.csv`；validation
62001–62003、development-test 63001–63010、formal 100001–100010 均未进入训练。

## B. Validation return

选中 checkpoint 的 mean validation return 从 -1661.01 改善到 -1581.14，再改善到
-1535.44；validation violation 由 19.42% 降至 18.18% 和 17.41%。因此更多样本确实
提升了训练目标对应的 aggregate return，但这不能推出 long-tail safety 改善。

## C. Critic 诊断

| decision_budget | last10_value_loss | last10_explained_variance | last10_entropy | last10_approx_kl | last10_clip_fraction | last10_gradient_norm |
| --- | --- | --- | --- | --- | --- | --- |
| 5000 | 17977.963354 | 0.006789 | 0.638285 | 0.000005 | 0.000000 | 3668.373838 |
| 20000 | 1218.278791 | 0.168835 | 0.638143 | 0.000773 | 0.000000 | 1265.926017 |
| 50000 | 1018.592941 | 0.320612 | 0.041552 | 0.000490 | 0.001649 | 1047.309507 |

Critic explained variance 的末 10 次 update 均值由 0.0068 提升到 0.1688 和 0.3206，
value loss 由 17,978 降至 1,218 和 1,019。Critic fitting 明显改善，不再是“持续噪声/负值”；
但 50k entropy 仅 0.0416，说明策略同时变得近乎确定性 Batch。KL 和 clip fraction 很低，
没有显示 PPO update 数值爆炸。

## D-E. Risk sensitivity 与负 safety margin

| decision_budget | resnet_delta_p_batch | negative_margin_fifo_probability | negative_margin_batch_probability | multi_bypass_delta_p_batch | bert_delta_p_batch | t4_minus_a100_batch_probability |
| --- | --- | --- | --- | --- | --- | --- |
| 5000 | 0.002292 | 0.358910 | 0.641090 | 0.002517 | 0.008763 | 0.002918 |
| 20000 | 0.016564 | 0.194266 | 0.805734 | 0.016385 | 0.031025 | -0.003138 |
| 50000 | 0.035898 | 0.093622 | 0.906378 | 0.035211 | 0.000965 | 0.000465 |

ResNet 的 `delta_P_batch = P(Batch|0.18)-P(Batch|0.01)` 从 0.23pp 增至 1.66pp、
3.59pp，方向增强但幅度仍不足。更关键的是 slack=0.01、safety margin=-0.026 时，
FIFO 概率反而从 35.89% 降至 19.43%、9.36%，Batch 概率升至 90.64%。BERT 的安全/风险
差异为 0.88pp、3.10pp、0.10pp，并未随预算稳定增强；A100/T4 差异也始终接近零。
所以更多样本没有让策略在负 safety margin 下明显倾向 FIFO。

## F-G. Bypass safety 与最大等待

| decision_budget | cells_significantly_worse_bypass_violation | cells_significantly_worse_max_wait |
| --- | --- | --- |
| 5000 | 5 | 5 |
| 20000 | 5 | 5 |
| 50000 | 5 | 5 |

跨 6 个 primary cells 聚合，bypassed-task violation 为 41.04% → 49.15% → 49.14%，
而 Safe Heuristic 为 21.15%；相对 Safe 的差距由 +19.89pp 扩大到 +28.00pp、+27.99pp。
max task wait 为 188.65ms → 195.44ms → 202.62ms，而 Safe 为 161.21ms；差距由
+27.44ms 扩大到 +34.23ms、+41.41ms。每个预算均有 5/6 cells 的 bypass violation 和
5/6 cells 的 max wait 显著差于 Safe（paired 95% CI 下界 > 0）。安全没有改善，最大等待
反而远离 Safe Heuristic。

## H. Aggregate net benefit

| policy | bypassed_task_violation_rate | max_task_wait | slo_goodput | violation_rate | p99_e2e | mean_queue_length | starvation_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fifo | 0.000000 | 0.166924 | 217.893333 | 0.218534 | 0.181123 | 2.239616 | 344.433333 |
| ppo_20k | 0.491452 | 0.195440 | 229.516667 | 0.178759 | 0.165209 | 2.095451 | 169.833333 |
| ppo_50k | 0.491393 | 0.202619 | 231.209167 | 0.173018 | 0.164335 | 2.079208 | 158.950000 |
| ppo_5k | 0.410379 | 0.188650 | 227.257500 | 0.186692 | 0.168822 | 2.124360 | 205.950000 |
| ppo_742 | 0.420495 | 0.194386 | 228.120833 | 0.183665 | 0.167120 | 2.110010 | 188.816667 |
| previous_ppo | 0.474213 | 0.203073 | 231.122500 | 0.173192 | 0.164554 | 2.080083 | 158.066667 |
| safe_heuristic | 0.211473 | 0.161209 | 226.735833 | 0.188460 | 0.172272 | 2.131985 | 227.866667 |

相对 FIFO 的跨-cell 平均差异如下（完整 paired 95% CI 见 CSV）：

| decision_budget | metric | mean_difference |
| --- | --- | --- |
| 5000 | mean_queue_length | -0.115256 |
| 5000 | p99_e2e | -0.012301 |
| 5000 | slo_goodput | 9.364167 |
| 5000 | violation_rate | -0.031841 |
| 20000 | mean_queue_length | -0.144165 |
| 20000 | p99_e2e | -0.015914 |
| 20000 | slo_goodput | 11.623333 |
| 20000 | violation_rate | -0.039774 |
| 50000 | mean_queue_length | -0.160408 |
| 50000 | p99_e2e | -0.016788 |
| 50000 | slo_goodput | 13.315833 |
| 50000 | violation_rate | -0.045516 |

5k→20k→50k 仍持续保留 aggregate net benefit：SLO goodput 分别 +9.36、+11.62、
+13.32 tasks/s，overall violation 分别 -3.18pp、-3.98pp、-4.55pp，P99 分别
-12.30、-15.91、-16.79ms。50k 与 previous PPO 的 aggregate 指标几乎相同，但仍明显
不如 Safe Heuristic 的 bypass safety。

## I. 收益递减与动作分布

| decision_budget | development_true_decisions | fifo_rate | resnet_batch_rate | bert_batch_rate | cross_barrier_reorder_rate |
| --- | --- | --- | --- | --- | --- |
| 5000 | 4860 | 0.535802 | 0.280041 | 0.184156 | 0.464198 |
| 20000 | 3827 | 0.221583 | 0.403710 | 0.374706 | 0.778417 |
| 50000 | 3430 | 0.037901 | 0.482216 | 0.479883 | 0.962099 |

aggregate 性能和 Critic 从 5k 到 20k 改善较大、20k 到 50k 改善较小，存在性能收益递减；
但 safety 方向没有收益可递减。true-decision FIFO rate 从 53.58% 降至 22.16%、3.79%，
cross-barrier Reorder 从 46.42% 升至 77.84%、96.21%。策略不是逐渐学会按 risk 切换，
而是越来越接近“见机会就 Batch”。环境动作分布未被人工平衡。

## J. 当前瓶颈

`sample scarcity` 不是主要解释：把样本提高到 50k 后，validation return 和 Critic fitting
改善，但负 margin 下的 FIFO 选择、安全 violation 和 max wait 均未改善。`critic fitting`
也不能单独解释失败，因为 explained variance 已明显转正。证据更支持
`temporal/action-specific credit assignment limitation`：aggregate Batch net benefit 能被学到，
但被 bypass 任务承受的延迟伤害没有被可靠归因到先前 Reorder action。这里是基于冻结机制
下的诊断性推断，不等于本轮已经验证任何 counterfactual/constrained RL 方案。

## Stop

本轮未修改 Reward、observation、Actor/Critic architecture、action mask、simulator、Batch
profile、workload、SLO、topology 或 Global Routing；未运行 320 训练、Global/Joint PPO、
formal frozen-test 或 MSL，也未加入 counterfactual reward 或 constrained RL。
