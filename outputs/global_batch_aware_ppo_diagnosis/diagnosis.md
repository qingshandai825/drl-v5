# Global Batch-aware PPO Diagnosis

## Verdict

- `GLOBAL_PPO_TRAINS_STABLY = True`
- `GLOBAL_PPO_USES_MULTIDIMENSIONAL_STATE = False`
- `GLOBAL_PPO_BEATS_ORIGINAL_GREEDY = False`
- `GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY = False`
- `GLOBAL_PPO_SAFE = False`
- `READY_FOR_FINAL_BASELINE_SWEEP = False`

Local backend 对所有 Global policies 固定为 `SafeBatchReorderHeuristic`。Reward、PPO、
CT-GAE、Batch profile、workload、topology 与 SLO 均未修改；只新增 Batch-aware Global
observation 维度。Checkpoint 严格由 mean validation episodic return 选择。

## Seed split and training

- train: 71001–71024
- validation: 72001–72003
- development-test: 73001–73010
- formal frozen-test overlap: 0

| checkpoint_rollout | mean_validation_episodic_return | mean_validation_slo_goodput | mean_validation_violation_rate | mean_validation_p99_e2e | selected_at_evaluation | selected |
| --- | --- | --- | --- | --- | --- | --- |
| 6 | -5049.300859 | 100.708333 | 0.643068 | 6.464346 | True | False |
| 12 | -7752.318431 | 106.020833 | 0.624500 | 10.205294 | False | False |
| 18 | -7641.698209 | 116.513889 | 0.587215 | 11.897772 | False | False |
| 24 | -2622.668546 | 140.145833 | 0.503060 | 4.035380 | True | True |

训练稳定判定：有限 reward/value/entropy 且最终 entropy > 0.05。训练 cell 数量使用固定
balanced random-permutation cycles，详见 `training_plan.json`。

## Global PPO vs BatchAwareGreedy (paired)

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95 |
| --- | --- | --- | --- | --- |
| combined | 260.000000 | slo_goodput | -80.140000 | 6.285683 |
| combined | 260.000000 | violation_rate | 0.310194 | 0.024208 |
| combined | 260.000000 | p95_e2e | 4.667395 | 0.836343 |
| combined | 260.000000 | p99_e2e | 5.621233 | 1.171046 |
| combined | 260.000000 | mean_queue_wait | 0.814677 | 0.130102 |
| combined | 260.000000 | mean_queue_depth | 19.095765 | 2.586548 |
| combined | 260.000000 | throughput | 0.000000 | 0.000000 |
| combined | 260.000000 | mean_e2e | 0.821961 | 0.130322 |
| combined | 260.000000 | max_queue_depth | 150.200000 | 29.753493 |
| combined | 260.000000 | mean_utilization | -0.044487 | 0.010455 |
| combined | 260.000000 | p95_queue_wait | 4.642888 | 0.837858 |
| combined | 260.000000 | p95_queue_length | 119.625000 | 18.405411 |
| combined | 280.000000 | slo_goodput | -75.980000 | 5.384616 |
| combined | 280.000000 | violation_rate | 0.272778 | 0.018687 |
| combined | 280.000000 | p95_e2e | 5.873917 | 1.001849 |
| combined | 280.000000 | p99_e2e | 6.985831 | 1.354255 |
| combined | 280.000000 | mean_queue_wait | 1.146690 | 0.132295 |
| combined | 280.000000 | mean_queue_depth | 27.690584 | 2.845731 |
| combined | 280.000000 | throughput | 0.000000 | 0.000000 |
| combined | 280.000000 | mean_e2e | 1.153060 | 0.132508 |
| combined | 280.000000 | max_queue_depth | 190.200000 | 35.263992 |
| combined | 280.000000 | mean_utilization | -0.059263 | 0.009398 |
| combined | 280.000000 | p95_queue_wait | 5.856108 | 1.002115 |
| combined | 280.000000 | p95_queue_length | 149.500000 | 24.159200 |
| combined | 300.000000 | slo_goodput | -69.245000 | 8.619220 |
| combined | 300.000000 | violation_rate | 0.232570 | 0.029442 |
| combined | 300.000000 | p95_e2e | 7.327987 | 0.839191 |
| combined | 300.000000 | p99_e2e | 8.693812 | 0.932246 |
| combined | 300.000000 | mean_queue_wait | 1.720846 | 0.156910 |
| combined | 300.000000 | mean_queue_depth | 42.823277 | 3.805284 |
| combined | 300.000000 | throughput | 0.000000 | 0.000000 |
| combined | 300.000000 | mean_e2e | 1.726191 | 0.157401 |
| combined | 300.000000 | max_queue_depth | 237.100000 | 26.526337 |
| combined | 300.000000 | mean_utilization | -0.058364 | 0.008244 |
| combined | 300.000000 | p95_queue_wait | 7.309188 | 0.838991 |
| combined | 300.000000 | p95_queue_length | 186.600000 | 19.621972 |

Go/No-Go 以 Combined 260/280/300 的 goodput↑、violation↓、P99↓是否至少两档同向为主，
并检查 Static、task-type sacrifice 与 safety。Stress 320 只作诊断。

## Controlled sensitivity

| test | target_node | low_probability | high_probability | probability_change | expected_direction | direction_correct | detail |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A_network | N4 | 0.130778 | 0.125884 | -0.004894 | decrease | True | only target network delay changed |
| B_queue | N4 | 0.130627 | 0.133048 | 0.002421 | decrease | False | target backlog and its duplicate estimate changed |
| C_gpu_A100_vs_T4 | N1 | 0.097448 | 0.131497 | 0.034049 | increase | True | high state is A100 |
| D_batch_opportunity | N5 | 0.095407 | 0.091307 | -0.004101 | increase | False | slightly farther node receives a full incoming-type opportunity |
| E_slo_urgency | nan | nan | nan | nan | skipped | True | skipped: frozen workload fixes SLO by task type |
| F_combined_conflict | N2 | 0.129502 | 0.131260 | 0.001757 | diagnostic | True | p_N1|p_N2|p_N3=0.129502|0.131260|0.094269 |

SLO urgency probe 因冻结 workload 对同 task type 固定 SLO 而明确跳过，没有修改 workload。

## Why the strong baseline was not beaten

- **Actor representation / feature response:** Network 与 GPU probe 方向正确，但 queue probe
  的目标节点概率变化为 +0.002421（应下降），Batch opportunity probe 为
  -0.004101（应上升）。因此当前 checkpoint 没有可靠利用完整多维输入。
- **Critic fitting:** 最后 6 个 rollout 的 explained variance 均值为 0.785799，明显高于
  初期；Critic 后期能够拟合 return，因此它不是唯一瓶颈。不过 value loss/gradient scale
  在早期很大，训练的非平稳性仍会增加 policy credit 噪声。
- **Exploration / policy specialization:** 最终 entropy=2.153394，理论 9-action
  maximum=2.197225；mean approx-KL=0.002392，mean clip fraction=
  0.018380。策略仍接近均匀探索，更新没有形成足够强的 routing preference。
- **Node preference collapse:** 没有 collapse。Primary cells 中最大单节点 assignment fraction
  仅 0.142975；失败形式是过度均匀，而不是集中到单节点。
- **Batch feature usage:** 实际 Batch probe 方向相反，说明 PPO 未把 same-type queue/inflight、
  service saving 转化成有效 node ranking；不能把性能差解释为主动牺牲 queue 来追 Batch。
- **Scenario generalization:** Static primary 相对 BatchAwareGreedy 的平均 goodput difference 为
  -83.513333 tasks/s，属于严重退化，而非仅 Combined disturbance 泛化失败。
- **Decision agreement:** Combined primary 与 BatchAwareGreedy 的平均 action agreement 仅
  0.130356；disagreement 并未带来收益，反而带来显著更高 backlog/tail latency。
- **Safety:** PPO 的 mean starvation count 是 BatchAwareGreedy 的 11.462 倍；
  因此 `GLOBAL_PPO_SAFE=False`。两种 task type 均恶化，不是只牺牲单一 task type 获得
  aggregate 优势。
- **Temporal credit:** Reward interval 与 CT-GAE 均按真实 arrival delta_t 正确接线，但本轮
  普通行为诊断不能单独识别 temporal credit 是否为根因。证据更直接支持“高熵、弱策略
  专门化 + queue/Batch feature 未学会”；按停止条件不继续改 Reward、超参数或结构。

`GLOBAL_PPO_TRAINS_STABLY=True` 只表示数值有限、无 policy collapse，不代表训练出了
有竞争力的策略。当前结果不支持进入 final baseline sweep。

## Stop

本轮没有训练 Local PPO，没有修改 Reward 或 Local controller，也没有加入 attention/GNN、
counterfactual credit、CVaR/CMDP/constrained PPO、MSL 或 formal frozen-test evaluation。
