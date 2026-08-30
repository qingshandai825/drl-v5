# Counterfactual Action-Causality Audit

## Final Verdict

- `COUNTERFACTUAL_REPLAY_VALIDATED = True`
- `CREDIT_ASSIGNMENT_FAILURE_SUPPORTED = True`
- `OBJECTIVE_TAIL_RISK_MISMATCH_SUPPORTED = True`
- `BOTH_MECHANISMS_PRESENT = True`
- `CURRENT_REWARD_ALIGNS_WITH_TAIL_SAFETY = False`
- `NEXT_RECOMMENDED_DIRECTION = HYBRID_CREDIT_PLUS_CONSTRAINT`

本轮只审计冻结的 PPO-50k checkpoint，没有训练模型或修改 Reward、State、Actor/Critic、
action mask、simulator、Global Routing、workload、SLO 或 Batch profile。所有 branch 共享同一
workload/network/compute trace；未来 Local policy 使用冻结 checkpoint 的 masked argmax。

## A. Replay validation

五项确定性验证全部 PASS，详见 `replay_validation.md`。同 snapshot 同 action 两次 replay、
原实际 action 与原 trajectory、branch isolation、CRN 和 canonical duplicate elimination 均一致。
`COUNTERFACTUAL_REPLAY_VALIDATED=True`。

## Sampling

Stage A 对 measurement 期间全部 3,376 个 true decisions 执行 affected-cohort
全 canonical action audit。Stage B 从 action 前可见的 scenario/load/seed/action/margin strata
中按稳定 hash 选择 555 个 long-horizon decisions；每条 inclusion probability 和
Horvitz weight 均保存于 `long_horizon_sampling_manifest.csv`。正式测试仅使用 63001–63010。

## B. PPO original-oracle accuracy 与 regret

| metric | seed_count | mean | ci95 | ci95_lower | ci95_upper |
| --- | --- | --- | --- | --- | --- |
| ppo_oracle_accuracy | 10 | 0.565784 | 0.111814 | 0.453970 | 0.677598 |
| mean_original_objective_regret | 10 | 17.988272 | 7.660684 | 10.327589 | 25.648956 |
| regret_positive_fraction | 10 | 0.434216 | 0.111814 | 0.322402 | 0.546030 |

| mean_regret | median_regret | p95_regret | regret_positive_fraction |
| --- | --- | --- | --- |
| 18.031983 | 0.000000 | 97.031454 | 0.443868 |

## C-D. Reorder 相对 FIFO 与 avoidable tail harm

| metric | seed_count | mean | ci95 | ci95_lower | ci95_upper |
| --- | --- | --- | --- | --- | --- |
| reorder_delta_j_positive_rate | 10 | 0.565784 | 0.111814 | 0.453970 | 0.677598 |
| reorder_delta_j_negative_rate | 10 | 0.434216 | 0.111814 | 0.322402 | 0.546030 |
| reorder_caused_miss_rate | 10 | 0.091236 | 0.047741 | 0.043495 | 0.138977 |
| reorder_prevented_miss_rate | 10 | 0.984469 | 0.016046 | 0.968422 | 1.000515 |
| credit_candidate_rate | 10 | 0.434216 | 0.111814 | 0.322402 | 0.546030 |
| objective_mismatch_candidate_rate | 10 | 0.335393 | 0.102835 | 0.232558 | 0.438228 |

## E-F. Credit assignment vs objective mismatch

| causality_type | sampled_decisions | weighted_proportion | seed_mean_proportion | ci95 |
| --- | --- | --- | --- | --- |
| TYPE_A_CREDIT_ASSIGNMENT_FAILURE_CANDIDATE | 555 | 0.191795 | 0.187474 | 0.065862 |
| TYPE_B_OBJECTIVE_TAIL_MISMATCH_CANDIDATE | 555 | 0.326570 | 0.335393 | 0.102835 |
| TYPE_C_MIXED_FAILURE | 555 | 0.252073 | 0.246743 | 0.087771 |
| TYPE_D_ALIGNED_BENEFICIAL | 555 | 0.229562 | 0.230391 | 0.054670 |
| TYPE_E_NEUTRAL_AMBIGUOUS | 555 | 0.000000 | 0.000000 | 0.000000 |

Credit candidate 使用“PPO Reorder 非 original oracle”；objective mismatch 使用“Reorder
在原 Reward 下不差于 FIFO，但产生可避免 miss/wait harm”。TYPE C 表示非 oracle 且有 tail
harm；它不自动计入严格 TYPE-B objective-mismatch 发生率。`BOTH_MECHANISMS_PRESENT`
表示两类机制在总体中均有 seed-level 显著证据，不要求发生在同一 decision。
Verdict 依据 10 个 environment seeds 的 95% CI，而非把同 seed decisions 当 iid。

## G. Negative safety margin

| safety_margin_bin | sampled_decisions | estimated_population | mean_original_regret | mean_delta_j_vs_fifo | caused_miss_rate | prevented_miss_rate | fifo_oracle_rate | reorder_oracle_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <0 | 127 | 1542.000000 | 19.389131 | 3.307664 | 0.067121 | 0.972763 | 0.476654 | 0.523346 |

该表直接报告 margin<0 时 Original Reward Oracle 选择 FIFO/Reorder 的加权比例，以及
DeltaJ、caused/prevented miss；不以 safety label 预设原 Reward 应偏好哪一动作。

## H. Safe Heuristic agreement

| metric | seed_count | mean | ci95 | ci95_lower | ci95_upper |
| --- | --- | --- | --- | --- | --- |
| oracle_disagreement_rate | 10 | 0.496143 | 0.075751 | 0.420392 | 0.571894 |
| safe_ppo_agreement | 10 | 0.547007 | 0.043331 | 0.503676 | 0.590339 |
| safe_original_agreement | 10 | 0.530871 | 0.074071 | 0.456800 | 0.604941 |
| safe_safety_agreement | 10 | 0.669956 | 0.044300 | 0.625656 | 0.714257 |

## I. Caused miss 是否被其他收益抵消

在出现 `REORDER_CAUSED_MISS` 的 sampled decisions 中，other prevented misses 多于 caused
bypass misses 的加权比例为 0.927750；最终 net deadline misses < 0 的比例为
0.369458。逐 task 结果在 `bypass_task_counterfactuals.csv`。

## J. Original Oracle vs Safety Oracle

Oracle disagreement 的 seed-level mean 与 95% CI 见上表。Safety Oracle 只用于诊断，
优先最少 avoidable bypass miss、再最小 affected-task max wait、最后比较原 Reward，未用于训练。

## K. Reward decomposition

| candidate_decisions | weighted_delta_j | weighted_holding_contribution | weighted_deadline_contribution | weighted_net_miss_delta |
| --- | --- | --- | --- | --- |
| 145 | 46.166080 | 3.627304 | 42.538776 | -42.538776 |

正的 contribution 表示该项使 Reorder 相对 FIFO 的原始 objective 更好。完整 Reorder
逐 decision 的 HoldingCost、DeadlineMiss 和 net miss 分解见 `reward_decomposition.csv`。

## Stop

审计结束后停止；未实现 counterfactual reward、bypass penalty、CVaR、CMDP、constrained
PPO、Joint PPO、MSL 或 formal frozen-test evaluation。
