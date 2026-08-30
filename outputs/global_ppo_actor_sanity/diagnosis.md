# Global PPO Actor Learning Sanity Diagnosis

## Verdict

- `SUPERVISED_GREEDY_IMITATION_PASS = True`
- `ACTOR_REPRESENTATION_SUFFICIENT = True`
- `CURRENT_EXPLORATION_TOO_STRONG = False`
- `ACTOR_UPDATE_TOO_WEAK = True`
- `QUEUE_SENSITIVITY_FIXED = True`
- `BATCH_SENSITIVITY_FIXED = True`
- `GLOBAL_PPO_ESCAPES_NEAR_UNIFORM = True`
- `GLOBAL_PPO_STATIC260_SANITY_PASS = False`
- `NEXT_RECOMMENDED_DIRECTION = FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`

## A. Supervised Actor 能否学习 Greedy？

能。按 simulation seed 隔离的 test accuracy 为 **98.39%**，random 为 11.11%。
受控 sensitivity 从九个相同候选开始，仅改变一个目标节点的语义变量，并要求概率绝对变化
超过 0.01；Supervised Actor 的 Network、Queue、GPU、Batch、Severe Queue 五项全部通过。

| source | test | low_probability | high_probability | probability_change | direction_correct |
| --- | --- | --- | --- | --- | --- |
| supervised_actor | A_network | 0.111111 | 0.000000 | -0.111111 | True |
| supervised_actor | B_queue | 0.111111 | 0.000000 | -0.111111 | True |
| supervised_actor | C_gpu | 0.002351 | 0.111111 | 0.108760 | True |
| supervised_actor | D_batch | 0.111111 | 1.000000 | 0.888889 | True |
| supervised_actor | E_severe_queue | 0.111111 | 0.000000 | -0.111111 | True |
| supervised_actor | F_tradeoff | 0.000000 | 0.166667 | 0.166667 | True |
| current | A_network | 0.111111 | 0.204894 | 0.093783 | False |
| current | B_queue | 0.111111 | 0.043428 | -0.067683 | True |
| current | C_gpu | 0.031751 | 0.111111 | 0.079360 | True |
| current | D_batch | 0.111111 | 0.078419 | -0.032693 | False |
| current | E_severe_queue | 0.111111 | 0.039526 | -0.071585 | True |
| current | F_tradeoff | 0.045837 | 0.157118 | 0.111281 | True |
| lower_entropy | A_network | 0.111111 | 0.127063 | 0.015952 | False |
| lower_entropy | B_queue | 0.111111 | 0.040794 | -0.070317 | True |
| lower_entropy | C_gpu | 0.048065 | 0.111111 | 0.063046 | True |
| lower_entropy | D_batch | 0.111111 | 0.144169 | 0.033058 | True |
| lower_entropy | E_severe_queue | 0.111111 | 0.037098 | -0.074013 | True |
| lower_entropy | F_tradeoff | 0.045739 | 0.186137 | 0.140399 | True |
| lower_entropy_plus_lr | A_network | 0.111111 | 0.109412 | -0.001699 | False |
| lower_entropy_plus_lr | B_queue | 0.111111 | 0.012764 | -0.098347 | True |
| lower_entropy_plus_lr | C_gpu | 0.030886 | 0.111111 | 0.080225 | True |
| lower_entropy_plus_lr | D_batch | 0.111111 | 0.109034 | -0.002077 | False |
| lower_entropy_plus_lr | E_severe_queue | 0.111111 | 0.010622 | -0.100489 | True |
| lower_entropy_plus_lr | F_tradeoff | 0.017531 | 0.124700 | 0.107169 | True |

结论：Actor + observation 原则上足以表达合理 routing；representation/input pipeline 不是主瓶颈。

## B. 降低 entropy coefficient 后 specialization 是否增强？

没有。Current 与 Lower Entropy 的 selected normalized entropy 分别为
0.9072 和 0.9082；
后者没有下降。因此 `CURRENT_EXPLORATION_TOO_STRONG=False`，不能把 near-uniform 主要归因于
entropy bonus 过强。

## C. 提高 update magnitude 是否进一步改善？

有明显但不完整的改善。共享 optimizer 的 LR×2 变体将 normalized entropy 降到
0.8806，mean max action probability 提升到
0.2799，validation return 从 Lower Entropy 的
-419.61 改善到
-400.01。Static-260 goodput 与 violation 也同时改善。

| variant | approx_kl_mean | clip_fraction_mean | policy_loss_mean | value_loss_mean | explained_variance_mean | gradient_norm_mean |
| --- | --- | --- | --- | --- | --- | --- |
| current | 0.002969 | 0.021742 | -0.004062 | 3029.976681 | 0.114777 | 885.929950 |
| lower_entropy | 0.002684 | 0.018921 | -0.003600 | 2926.112906 | 0.091557 | 814.673252 |
| lower_entropy_plus_lr | 0.004200 | 0.036187 | -0.001647 | 1968.321923 | 0.081278 | 643.049510 |

这支持 `ACTOR_UPDATE_TOO_WEAK=True`，但因 Actor/Critic 共用 optimizer，只能归因为整体 update
magnitude，不能声称是 Actor LR 的独立因果效果。

## D-E. Queue / Batch sensitivity 是否恢复？

Queue 在三个 variants 均恢复。Batch 只有 Lower Entropy 明确恢复（+0.0331）；Current 反向
（-0.0327），LR×2 仍轻微反向（-0.0021）。同时，Lower Entropy 的 Network 响应反向
（+0.0160），LR×2 的 Network 虽方向为下降，但幅度仅 -0.0017，未过 0.01 门槛。
因此没有单个 PPO checkpoint 同时通过 Network、Queue、GPU、Batch、Severe Queue 五项。

## F-G. 是否脱离 Uniform，是否 collapse？

是，LR×2 已脱离 near-uniform：normalized entropy=0.8806，
KL(policy||uniform) 与 assignment distance 也明显非零。没有 collapse：所有 variant 的最大节点
assignment fraction 都低于 18.29%，远低于 80%。

## H. Static-260 是否明显向 Greedy 靠近？

| policy | slo_goodput_mean | slo_goodput_ci95 | violation_rate_mean | violation_rate_ci95 | p99_e2e_mean | mean_queue_wait_mean | mean_queue_depth_mean | max_queue_depth_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_random | 111.925000 | 1.918954 | 0.568429 | 0.015817 | 2.502453 | 0.562952 | 13.919496 | 65.800000 |
| original_greedy | 244.750000 | 7.564289 | 0.056323 | 0.040074 | 0.139193 | 0.031989 | 0.926261 | 5.800000 |
| batch_aware_greedy | 248.200000 | 5.569960 | 0.043187 | 0.029005 | 0.132138 | 0.029854 | 0.864379 | 5.400000 |
| current | 223.875000 | 3.221365 | 0.136991 | 0.020095 | 0.199100 | 0.036764 | 1.064439 | 9.600000 |
| lower_entropy | 227.425000 | 3.608360 | 0.123288 | 0.022196 | 0.199568 | 0.035070 | 1.014929 | 7.800000 |
| lower_entropy_plus_lr | 230.775000 | 5.174711 | 0.110522 | 0.019107 | 0.169447 | 0.038876 | 1.122586 | 8.600000 |

LR×2 PPO goodput=230.775，Random=111.925，BatchAwareGreedy=248.200，
关闭了 Random→Greedy goodput gap 的 **87.2%**。Violation 从 Random 的
56.84% 降至 11.05%，
但仍高于 BatchAwareGreedy 的 4.32%。
性能 sanity 明显通过，但 state sensitivity 的联合条件未通过，所以整体
`GLOBAL_PPO_STATIC260_SANITY_PASS=False`。

## Final diagnosis and stop

Actor/Observation 表达能力不是瓶颈；降低 entropy 单独无效；提高 update magnitude 可增强节点偏好
并改善性能，但没有稳定恢复 Network 与 Batch 的联合响应。当前更准确的结论是 PPO optimization
仍不完整，而不是单纯 exploration 过强。本轮按要求停止，推荐下一步只做
`FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`，不自动进入 combined、完整 sweep、formal baseline 或 MSL。

三个 variants 使用相同 24 个 Static-260 rollouts、相同 workload seeds/simulator time；best checkpoint
只按 mean validation episodic return 选择。未修改 Reward、observation、Actor/Critic、Local controller、
workload、SLO、topology 或 simulator。
