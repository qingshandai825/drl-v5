# Supervised Representation Probe Diagnosis

## Verdict

**当前 flat MLP representation 可能是主要瓶颈，下一步再单独研究 node-wise encoder / task-node matching / attention。**

This run is diagnostic only. It does not modify PPO, reward, state, simulator,
normalization, committed backlog, GAE, workload, topology, or disturbance parameters.

## Required answers

- A. Can the current flat MLP accurately imitate Greedy node selection? **False**
  (test top-1 accuracy 0.894303, threshold
  0.90).
- B. With direct labels, does it learn decreasing probability for increased backlog,
  network delay, and slowdown? **True**
- C. When Greedy changes its best node, does the MLP follow the switch? **False**
  (4255 cases, successful switch ratio
  0.706463, threshold
  0.80).

## Accuracy and cross entropy

| split | samples | cross_entropy_loss | top1_accuracy | top2_accuracy |
| --- | --- | --- | --- | --- |
| train | 31494.000000 | 0.199012 | 0.939290 | 0.990157 |
| validation | 10503.000000 | 0.201436 | 0.932876 | 0.990384 |
| test | 15762.000000 | 0.441354 | 0.894303 | 0.961934 |

## Per-node precision, recall, and action distributions

| node_id | precision | recall | true_count | predicted_count | true_action_ratio | predicted_action_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.934628 | 0.936930 | 4059.000000 | 4069.000000 | 0.257518 | 0.258153 |
| N2 | 0.961222 | 0.914488 | 4093.000000 | 3894.000000 | 0.259675 | 0.247050 |
| N3 | 0.941712 | 0.846154 | 1833.000000 | 1647.000000 | 0.116292 | 0.104492 |
| N4 | 0.917758 | 0.908608 | 3009.000000 | 2979.000000 | 0.190902 | 0.188999 |
| N5 | 0.730481 | 0.905836 | 754.000000 | 935.000000 | 0.047837 | 0.059320 |
| N6 | 0.558341 | 0.939935 | 616.000000 | 1037.000000 | 0.039081 | 0.065791 |
| N7 | 0.902604 | 0.799317 | 1171.000000 | 1037.000000 | 0.074293 | 0.065791 |
| N8 | 0.441176 | 0.408163 | 147.000000 | 136.000000 | 0.009326 | 0.008628 |
| N9 | 0.250000 | 0.087500 | 80.000000 | 28.000000 | 0.005075 | 0.001776 |

## In-distribution state sensitivity

The practical mean probability-change threshold was fixed before training at
0.010.

| feature | cases | low_level | high_level | mean_low_probability | mean_high_probability | mean_signed_change | mean_relative_change | expected_direction_ratio | expected_direction | practically_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| committed_backlog | 1000.000000 | p10 | p95 | 0.931254 | 0.011264 | -0.919990 | -0.974770 | 0.994000 | True | True |
| network_delay | 1000.000000 | normal | disturbance | 0.815980 | 0.071403 | -0.744577 | -0.918420 | 0.994000 | True | True |
| slowdown_factor | 1000.000000 | normal | disturbance | 0.820165 | 0.230261 | -0.589904 | -0.752443 | 0.992000 | True | True |

## Greedy action-switch test

Success requires all three conditions in the same case: the old-best probability
decreases, the new-best probability increases, and MLP top-1 becomes the new Greedy
action.

| feature | greedy_switch_cases | original_probability_decrease_ratio | new_probability_increase_ratio | mlp_top1_switch_ratio | successful_switch_ratio |
| --- | --- | --- | --- | --- | --- |
| committed_backlog | 1500.000000 | 0.994667 | 0.985333 | 0.700000 | 0.697333 |
| network_delay | 1400.000000 | 0.999286 | 0.981429 | 0.835000 | 0.830000 |
| slowdown_factor | 1355.000000 | 0.985240 | 0.873801 | 0.597048 | 0.588930 |
| all | 4255.000000 | 0.993184 | 0.948531 | 0.711633 | 0.706463 |

## Training-state raw distributions

| feature | samples | p10 | p50 | p90 | p95 | p99 | max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| committed_backlog | 283446.000000 | 0.000000 | 0.008754 | 0.038973 | 0.047862 | 0.060333 | 0.102416 |
| network_delay | 283446.000000 | 0.005000 | 0.015000 | 0.030000 | 0.030000 | 0.050000 | 0.050000 |
| slowdown_factor | 283446.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.500000 | 1.500000 |

The experiment stops at this representation diagnosis and does not automatically
implement either proposed next-stage mechanism.
