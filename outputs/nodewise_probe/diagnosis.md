# Node-wise Supervised Representation Diagnosis

## Verdict

**flat global representation 是重要瓶颈，node-wise inductive bias 能明显改善 task-node ranking。**

The exact saved flat-probe dataset, Greedy labels, and split assignments were reused.
No PPO or RL training was performed, and the new model was not connected to PPO.

## Direct comparison

| metric | flat_mlp | node_wise | absolute_change |
| --- | --- | --- | --- |
| test_top1_accuracy | 0.894303 | 0.991816 | 0.097513 |
| test_top2_accuracy | 0.961934 | 0.999873 | 0.037939 |
| test_cross_entropy_loss | 0.441354 | 0.062959 | -0.378395 |
| committed_backlog_switch_success | 0.697333 | 0.978667 | 0.281333 |
| network_delay_switch_success | 0.830000 | 0.992143 | 0.162143 |
| slowdown_factor_switch_success | 0.588930 | 0.984502 | 0.395572 |
| all_switch_success | 0.706463 | 0.984959 | 0.278496 |

The predeclared material-gain thresholds were
0.02 for test accuracy and
0.05 for overall, backlog, and slowdown
switch success. Material improvement under all required checks: **True**.

## Node-wise accuracy and cross entropy

| split | samples | cross_entropy_loss | top1_accuracy | top2_accuracy |
| --- | --- | --- | --- | --- |
| train | 31494.000000 | 0.063317 | 0.993364 | 0.999873 |
| validation | 10503.000000 | 0.064121 | 0.991717 | 0.999810 |
| test | 15762.000000 | 0.062959 | 0.991816 | 0.999873 |

## Node-wise per-node metrics

| node_id | precision | recall | true_count | predicted_count | true_action_ratio | predicted_action_ratio |
| --- | --- | --- | --- | --- | --- | --- |
| N1 | 0.989489 | 0.997290 | 4059.000000 | 4091.000000 | 0.257518 | 0.259548 |
| N2 | 0.994397 | 0.997312 | 4093.000000 | 4105.000000 | 0.259675 | 0.260436 |
| N3 | 0.992320 | 0.986907 | 1833.000000 | 1823.000000 | 0.116292 | 0.115658 |
| N4 | 0.992379 | 0.995347 | 3009.000000 | 3018.000000 | 0.190902 | 0.191473 |
| N5 | 0.989101 | 0.962865 | 754.000000 | 734.000000 | 0.047837 | 0.046568 |
| N6 | 0.996633 | 0.961039 | 616.000000 | 594.000000 | 0.039081 | 0.037686 |
| N7 | 0.986486 | 0.997438 | 1171.000000 | 1184.000000 | 0.074293 | 0.075117 |
| N8 | 1.000000 | 0.911565 | 147.000000 | 134.000000 | 0.009326 | 0.008501 |
| N9 | 1.000000 | 0.987500 | 80.000000 | 79.000000 | 0.005075 | 0.005012 |

## Identical in-distribution sensitivity test

| feature | cases | low_level | high_level | mean_low_probability | mean_high_probability | mean_signed_change | mean_relative_change | expected_direction_ratio | expected_direction | practically_significant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| committed_backlog | 1000.000000 | p10 | p95 | 0.969806 | 0.012344 | -0.957462 | -0.987656 | 0.996000 | True | True |
| network_delay | 1000.000000 | normal | disturbance | 0.955609 | 0.053800 | -0.901809 | -0.944461 | 0.980000 | True | True |
| slowdown_factor | 1000.000000 | normal | disturbance | 0.954989 | 0.120489 | -0.834500 | -0.879511 | 0.961000 | True | True |

## Identical Greedy action-switch test

| feature | greedy_switch_cases | original_probability_decrease_ratio | new_probability_increase_ratio | mlp_top1_switch_ratio | successful_switch_ratio |
| --- | --- | --- | --- | --- | --- |
| committed_backlog | 1500.000000 | 1.000000 | 1.000000 | 0.978667 | 0.978667 |
| network_delay | 1400.000000 | 1.000000 | 1.000000 | 0.992143 | 0.992143 |
| slowdown_factor | 1355.000000 | 1.000000 | 1.000000 | 0.984502 | 0.984502 |
| all | 4255.000000 | 1.000000 | 1.000000 | 0.984959 | 0.984959 |

This run stops after diagnosis and does not add attention, TCF, or another mechanism.
