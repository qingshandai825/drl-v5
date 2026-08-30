# Global PPO Dynamic Network Awareness Diagnosis

## Final verdict

- `NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING = True`
- `DYNAMIC_NETWORK_AWARENESS_LEARNED = False`
- `QUEUE_AWARENESS_RETAINED = True`
- `BATCH_AWARENESS_RETAINED = True`
- `COMPUTE_AWARENESS_RETAINED = True`
- `NO_NODE_COLLAPSE = True`
- `GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE = False`
- `GLOBAL_PPO_COMPETITIVE_ON_COMBINED260 = False`
- `GLOBAL_PPO_BEATS_BATCH_AWARE_GREEDY_COMBINED260 = False`
- `READY_FOR_FULL_GLOBAL_DEVELOPMENT = False`
- `NETWORK_FEATURE_LEARNING_FAILURE = True`
- `NEXT_RECOMMENDED_DIRECTION = FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`

## A. Combined trace 是否提供充分动态变化？

是。12 条训练 trace 中，每个节点的 network delay 均覆盖 20 ms 的真实 low/high 范围；最小标准差为 7.45 ms，最少状态变化次数为 8。Compute 同时覆盖 NORMAL/BUSY 并发生转换。因此失败不能归因于 Combined-260 中 network feature 恒定，且本轮未增强扰动或修改 scenario。

## B. 24→48→72 是否学到动态 Network awareness？

| horizon | mean_delta_probability | correct_direction_fraction |
| --- | --- | --- |
| 24 | 0.005852 | 0.555556 |
| 48 | 0.016698 | 0.333333 |
| 72 | 0.015167 | 0.333333 |

没有形成稳定、随训练增强的正确方向。72 rollout 的 paired in-distribution `Delta P = P(high delay)-P(low delay)` 均值为 **0.015167**；只有 **33.33%** replicas、**0.00%** nodes、**0.00%** centers 的聚合方向正确。

| replica | mean_delta_probability | correct_direction_fraction |
| --- | --- | --- |
| 1 | -0.019397 | 1.000000 |
| 2 | 0.027878 | 0.000000 |
| 3 | 0.037020 | 0.000000 |

Replica 1 学到正确避让，但 replicas 2/3 的概率反而随 network delay 上升。因此不能把单个成功 replica 解释为可复现的 Network learning。

## C. Natural trajectory 与 paired probe 是否一致？

一致，均指向失败。在同一 node/center 内按 task type、queue tercile、slowdown 和 Batch availability 分层后，9 个 replica×Center 组中仅 **33.33%** 在 high-delay 状态降低 Center probability；其余 6/9 方向错误。自然状态证据排除了只依赖 synthetic/OOD probe 的结论。

## D. Queue / Batch / Compute awareness 是否保留？

| feature | mean_delta_probability | correct_direction_fraction | retained |
| --- | --- | --- | --- |
| queue/backlog | -0.063576 | 1.000000 | True |
| batch opportunity | 0.272799 | 1.000000 | True |
| compute slowdown | -0.080854 | 1.000000 | True |

三者均保留，且 72-rollout in-distribution probe 的方向一致率均为 100%。当前策略可描述为 **Queue + Batch + Compute aware，但不是可靠的 dynamic Network-aware policy**。

## E. Combined-260 性能与 task-type safety

| policy | horizon | runs | slo_goodput_mean | violation_rate_mean | p99_e2e_mean | mean_queue_wait_mean | mean_queue_depth_mean | max_queue_depth_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_random | nan | 5 | 101.340000 | 0.611320 | 6.047181 | 1.558028 | 38.406952 | 163.800000 |
| original_greedy | nan | 5 | 207.800000 | 0.202794 | 0.192846 | 0.043222 | 1.252387 | 7.800000 |
| batch_aware_greedy | nan | 5 | 219.420000 | 0.158141 | 0.175809 | 0.037709 | 1.092707 | 6.800000 |
| ppo | 24.000000 | 15 | 183.870000 | 0.294722 | 0.981877 | 0.115054 | 3.281755 | 51.266667 |
| ppo | 48.000000 | 15 | 209.856667 | 0.194935 | 0.910168 | 0.131311 | 3.597926 | 43.066667 |
| ppo | 72.000000 | 15 | 214.983333 | 0.175140 | 2.753773 | 0.538949 | 11.989313 | 136.333333 |

| policy | horizon | task_type | slo_goodput_mean | violation_rate_mean | p99_e2e_mean | mean_queue_wait_mean |
| --- | --- | --- | --- | --- | --- | --- |
| batch_aware_greedy | nan | bert | 102.830000 | 0.021026 | 0.185074 | 0.044835 |
| batch_aware_greedy | nan | resnet | 116.590000 | 0.251199 | 0.160845 | 0.032897 |
| ppo | 72.000000 | bert | 90.403333 | 0.139593 | 2.765390 | 0.511556 |
| ppo | 72.000000 | resnet | 124.580000 | 0.199361 | 2.722497 | 0.558088 |

PPO-72 显著优于 Uniform Random，但相对 BatchAwareGreedy 的总体 goodput 低 4.44 tasks/s、violation 高 1.70 个百分点；更关键的是 P99 从 0.176 s 增至 2.754 s，queue wait 从 0.038 s 增至 0.539 s。ResNet 与 BERT 的 P99 都约 2.7 s，并非只牺牲单一 task type。

## F. Paired PPO-72 − BatchAwareGreedy

| metric | paired_mean_PPO_minus_greedy | ci95_low | ci95_high |
| --- | --- | --- | --- |
| slo_goodput | -4.436667 | -27.108680 | 18.235347 |
| violation_rate | 0.016999 | -0.069789 | 0.103786 |
| p99_e2e | 2.577964 | 0.607171 | 4.548757 |
| mean_queue_wait | 0.501240 | 0.107998 | 0.894482 |
| mean_queue_depth | 10.896606 | 2.276846 | 19.516366 |

P99、queue wait、queue depth 的 95% CI 全部严格高于 0，说明 tail/queue 恶化不是仅由未配对均值造成。虽然 goodput/violation 的 CI 跨 0，按包含 tail stability 的强 heuristic 竞争标准，`GLOBAL_PPO_COMPETITIVE_ON_COMBINED260=False`，也没有击败 BatchAwareGreedy。

## G. Specialization、collapse 与 conflict states

72-rollout 最大单节点 assignment fraction 为 **22.90%**，远低于 80% collapse 阈值；三个 replicas 的 normalized entropy 分别为 0.432、0.688、0.672。因此存在 state-dependent specialization，但没有 node collapse。`multidimensional_conflict_states.csv` 保存了 **30** 条代表性真实 conflict-state/model 记录（10 states × 3 replicas），未规定 PPO 必须选择某节点。

## H. 结论与停止

Combined 提供了足够 network variation，但 72 rollouts 后 network response 仍跨 replica 不稳定且多数方向错误；同时 Queue/Batch/Compute 响应保留。故 `NETWORK_FEATURE_LEARNING_FAILURE=True`，真正的四维状态共同利用尚未成立。下一步仅建议 `FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`，优先审计 feature scaling、normalization、gradient dominance、Node-ID/Center correlation、shared optimizer interaction 与 advantage scale。

本轮到此停止：未运行 Static、280/300/320、formal frozen test 或 MSL；未修改 LR、entropy、Reward、observation、Actor/Critic、Local controller、Batch profile、SLO、workload、topology 或 simulator，也未加入 attention/GNN/counterfactual credit/new reward。
