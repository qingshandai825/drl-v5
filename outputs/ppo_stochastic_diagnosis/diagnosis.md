# PPO Stochastic Policy Diagnosis

No PPO training or tuning was performed. The existing checkpoint was evaluated on
the unchanged static workload trace with ten policy sampling seeds. The existing
deterministic argmax outputs remain unchanged in outputs/ppo_minimal.

## A. Does stochastic PPO still collapse?

No-collapse runs: 10/10.
Collapse runs: 0/10.
The unchanged deterministic reference has violation rate 1.000000
and top-2 assignment ratio 1.000000.

| policy | violation_rate_mean | violation_rate_std | slo_goodput_mean | slo_goodput_std | p95_e2e_mean | p95_e2e_std | p99_e2e_mean | p99_e2e_std | mean_queue_wait_mean | mean_queue_wait_std | top1_assignment_ratio_mean | top1_assignment_ratio_std | top2_assignment_ratio_mean | top2_assignment_ratio_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo_stochastic | 0.065555 | 0.005743 | 138.266667 | 0.849837 | 0.129865 | 0.004192 | 0.178238 | 0.010593 | 0.019493 | 0.000873 | 0.210475 | 0.005811 | 0.384253 | 0.006581 |
| uniform_random | 0.222843 | 0.013859 | 114.993333 | 2.050643 | 0.263967 | 0.024047 | 0.403415 | 0.042351 | 0.043189 | 0.003979 | 0.118518 | 0.001835 | 0.234760 | 0.002717 |

## B. Is stochastic PPO significantly better than Uniform Random?

Overall answer: True. Significance uses paired sampling seeds and a two-sided
95% confidence interval for the mean improvement. Positive improvement means better
PPO performance after accounting for whether higher or lower is desirable.

| metric | ppo_mean | uniform_mean | paired_improvement_mean | paired_95ci_low | paired_95ci_high | ppo_significantly_better_95ci |
| --- | --- | --- | --- | --- | --- | --- |
| violation_rate | 0.065555 | 0.222843 | 0.157288 | 0.146232 | 0.168344 | True |
| slo_goodput | 138.266667 | 114.993333 | 23.273333 | 21.637395 | 24.909272 | True |
| p95_e2e | 0.129865 | 0.263967 | 0.134102 | 0.115993 | 0.152211 | True |
| p99_e2e | 0.178238 | 0.403415 | 0.225177 | 0.189514 | 0.260840 | True |
| mean_queue_wait | 0.019493 | 0.043189 | 0.023696 | 0.020707 | 0.026685 | True |
| top1_assignment_ratio | 0.210475 | 0.118518 | -0.091958 | -0.096966 | -0.086949 | False |
| top2_assignment_ratio | 0.384253 | 0.234760 | -0.149493 | -0.155108 | -0.143878 | False |

## Per-node assignment ratios

| policy | node_id | assignment_ratio_mean | assignment_ratio_std |
| --- | --- | --- | --- |
| ppo_stochastic | N1 | 0.173778 | 0.004806 |
| ppo_stochastic | N2 | 0.147556 | 0.007246 |
| ppo_stochastic | N3 | 0.079455 | 0.003004 |
| ppo_stochastic | N4 | 0.210475 | 0.005811 |
| ppo_stochastic | N5 | 0.050056 | 0.002883 |
| ppo_stochastic | N6 | 0.065736 | 0.002568 |
| ppo_stochastic | N7 | 0.148840 | 0.005633 |
| ppo_stochastic | N8 | 0.056724 | 0.003604 |
| ppo_stochastic | N9 | 0.067380 | 0.003622 |
| uniform_random | N1 | 0.110746 | 0.003749 |
| uniform_random | N2 | 0.110610 | 0.004548 |
| uniform_random | N3 | 0.110633 | 0.005014 |
| uniform_random | N4 | 0.110881 | 0.005321 |
| uniform_random | N5 | 0.114192 | 0.005330 |
| uniform_random | N6 | 0.111196 | 0.005522 |
| uniform_random | N7 | 0.110160 | 0.005392 |
| uniform_random | N8 | 0.110656 | 0.004356 |
| uniform_random | N9 | 0.110926 | 0.003503 |

## PPO probability diagnostics

| policy | mean_policy_entropy_mean | mean_policy_entropy_std | mean_top1_probability_mean | mean_top1_probability_std | mean_top2_probability_mean | mean_top2_probability_std | mean_top1_top2_margin_mean | mean_top1_top2_margin_std | p95_top1_top2_margin_mean | p95_top1_top2_margin_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ppo_stochastic | 2.065831 | 0.000977 | 0.212963 | 0.000751 | 0.175853 | 0.000352 | 0.037110 | 0.000870 | 0.073979 | 0.001488 |

## C. Do probabilities respond to backlog, network delay, and slowdown?

The target is N4. Network delay is a center-level feature in the unchanged state,
so the network intervention changes C2 delay while reporting the N4 probability.
A probability span of at least
0.010
is labeled practically significant. All three responses are both material and
monotonically decreasing: False.

| dimension | probability_at_min_value | probability_at_max_value | signed_probability_change | absolute_probability_span | monotonic_decrease | practically_significant |
| --- | --- | --- | --- | --- | --- | --- |
| committed_backlog | 0.198491 | 0.189648 | -0.008842 | 0.008842 | True | False |
| slowdown_factor | 0.198491 | 0.199968 | 0.001478 | 0.001777 | False | False |
| network_delay | 0.199027 | 0.199343 | 0.000316 | 0.000864 | False | False |

## D. Is deterministic collapse an argmax amplification effect?

Answer as the immediate mechanism: True. It is not the whole root cause.
Across stochastic evaluations, mean top-1 probability is
0.212963, mean top-2 probability is
0.175853, their mean margin is
0.037110, and the P95 margin is
0.073979. The distribution remains broad,
but deterministic argmax discards the remaining probability mass and repeats the
modal action. The underlying reason that the modal node remains unchanged is the
weak state sensitivity shown above, especially for slowdown and network delay.

## Interpretation

Stochastic PPO and Uniform Random use the same workload/network/compute trace for
every seed. Only the policy sampling RNG changes between repetitions. PPO probabilities
are state-dependent; Uniform Random assigns equal probability to every valid node.
The full per-decision PPO distributions are stored in action_probabilities.csv, and
the exact one-feature interventions are stored in state_sensitivity.csv.
