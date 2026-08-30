# Restricted Queue-Reorder Net Benefit Validation

## Verdict

- `QUEUE_REORDER_NET_BENEFIT = True`
- `SAFE_REORDER_BEHAVIOR = True`
- `REORDER_EFFECT_CONSISTENT = True`
- `READY_FOR_RL_QUEUE_CONTROL = True`

Global routing is identical `BatchAwareGreedyFIFO` in both arms. The sole experimental
variable is local `FIFO_HEAD` authority versus the unchanged `SafeBatchReorderHeuristic`.
Ten paired development seeds use identical workload/network/compute traces per cell. No PPO,
Reward change, profile change, simulator change, MSL, or formal sweep was performed.

## A and C. Extra effective Batch under Reorder

| scenario | arrival_rate_tasks_per_second | reorder_minus_fifo_batch4_count | reorder_minus_fifo_tasks_processed_in_batch_ratio | reorder_minus_fifo_tasks_processed_in_batch_ratio_ci95 |
| --- | --- | --- | --- | --- |
| static | 260 | 3.600000 | 0.002732 | 0.003753 |
| static | 280 | 6.100000 | 0.004247 | 0.003660 |
| static | 300 | 4.300000 | 0.002793 | 0.002831 |
| combined | 260 | 7.000000 | 0.005350 | 0.005128 |
| combined | 280 | 9.800000 | 0.006859 | 0.003630 |
| combined | 300 | 7.800000 | 0.005150 | 0.005642 |

Positive differences mean Reorder produced more Batch-4 executions/tasks than paired FIFO.

## B. Cross-barrier opportunity utilization

| scenario | arrival_rate_tasks_per_second | cross_barrier_opportunity_count_mean | reorder_selection_rate_mean | resnet_batch_selected_at_cross_barrier_mean | bert_batch_selected_at_cross_barrier_mean |
| --- | --- | --- | --- | --- | --- |
| static | 260 | 6.100000 | 0.753413 | 4.400000 | 0.400000 |
| static | 280 | 28.600000 | 0.604692 | 14.500000 | 2.200000 |
| static | 300 | 92.300000 | 0.524224 | 40.300000 | 6.400000 |
| static | 320 | 215.800000 | 0.411511 | 75.100000 | 12.200000 |
| combined | 260 | 35.100000 | 0.551411 | 15.400000 | 2.900000 |
| combined | 280 | 98.300000 | 0.410788 | 33.500000 | 5.500000 |
| combined | 300 | 231.400000 | 0.327714 | 62.600000 | 10.000000 |
| combined | 320 | 483.300000 | 0.250370 | 107.900000 | 11.600000 |

The selection/realization rate is conditioned on real cross-barrier decision states, not on
all local decisions.

## C-F. Translation into service quality and queue pressure

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | slo_goodput | 0.990000 | 1.446796 |
| static | 260 | violation_rate | -0.003732 | 0.005453 |
| static | 260 | p99_e2e | -0.000905 | 0.001462 |
| static | 280 | slo_goodput | 4.210000 | 2.131154 |
| static | 280 | violation_rate | -0.015036 | 0.007644 |
| static | 280 | p99_e2e | -0.003901 | 0.002843 |
| static | 300 | slo_goodput | 10.915000 | 4.342413 |
| static | 300 | violation_rate | -0.036230 | 0.014461 |
| static | 300 | p99_e2e | -0.008637 | 0.003584 |
| static | 320 | slo_goodput | 26.300000 | 4.503091 |
| static | 320 | violation_rate | -0.082019 | 0.013567 |
| static | 320 | p99_e2e | -0.013207 | 0.003342 |
| combined | 260 | slo_goodput | 3.895000 | 3.170857 |
| combined | 260 | violation_rate | -0.014852 | 0.012055 |
| combined | 260 | p99_e2e | -0.004792 | 0.004028 |
| combined | 280 | slo_goodput | 12.885000 | 4.885665 |
| combined | 280 | violation_rate | -0.046012 | 0.017669 |
| combined | 280 | p99_e2e | -0.019119 | 0.010815 |
| combined | 300 | slo_goodput | 27.485000 | 7.264645 |
| combined | 300 | violation_rate | -0.091688 | 0.024675 |
| combined | 300 | p99_e2e | -0.032248 | 0.007780 |
| combined | 320 | slo_goodput | 57.060000 | 18.894560 |
| combined | 320 | violation_rate | -0.178187 | 0.058538 |
| combined | 320 | p99_e2e | -0.159276 | 0.133813 |

| scenario | arrival_rate_tasks_per_second | reorder_minus_fifo_mean_queue_length | reorder_minus_fifo_p95_queue_length | reorder_minus_fifo_queue_growth_slope |
| --- | --- | --- | --- | --- |
| static | 260 | -0.013357 | -0.100000 | -0.020139 |
| static | 280 | -0.045101 | 0.000000 | 0.021986 |
| static | 300 | -0.111889 | -0.700000 | -0.007422 |
| static | 320 | -0.285810 | -0.500000 | 0.016481 |
| combined | 260 | -0.046555 | 0.000000 | -0.001568 |
| combined | 280 | -0.147583 | -0.400000 | 0.089408 |
| combined | 300 | -0.367522 | -1.100000 | 0.180418 |
| combined | 320 | -2.201619 | -5.900000 | -0.507666 |

For `slo_goodput`, positive is beneficial. For violation, P99, and queue metrics, negative
is beneficial. Conclusions use paired effects, their 95% CIs, and trends across 260/280/300;
Batch-ratio improvement alone is insufficient.

## G. Bypass and starvation cost

| scenario | arrival_rate_tasks_per_second | policy | bypassed_task_count_mean | p95_bypassed_wait_mean | starvation_count_mean | max_task_wait_mean |
| --- | --- | --- | --- | --- | --- | --- |
| static | 260 | ba_greedy_fifo | 0.000000 | 0.000000 | 13.900000 | 0.115616 |
| static | 260 | ba_greedy_reorder | 4.500000 | 0.044020 | 12.200000 | 0.120258 |
| static | 280 | ba_greedy_fifo | 0.000000 | 0.000000 | 84.800000 | 0.137210 |
| static | 280 | ba_greedy_reorder | 16.700000 | 0.061120 | 54.300000 | 0.136086 |
| static | 300 | ba_greedy_fifo | 0.000000 | 0.000000 | 302.800000 | 0.158922 |
| static | 300 | ba_greedy_reorder | 49.700000 | 0.067580 | 174.400000 | 0.156670 |
| static | 320 | ba_greedy_fifo | 0.000000 | 0.000000 | 731.500000 | 0.179677 |
| static | 320 | ba_greedy_reorder | 95.000000 | 0.070800 | 388.600000 | 0.168217 |
| combined | 260 | ba_greedy_fifo | 0.000000 | 0.000000 | 135.100000 | 0.150572 |
| combined | 260 | ba_greedy_reorder | 18.300000 | 0.065570 | 92.100000 | 0.153196 |
| combined | 280 | ba_greedy_fifo | 0.000000 | 0.000000 | 410.300000 | 0.188503 |
| combined | 280 | ba_greedy_reorder | 44.000000 | 0.068800 | 244.700000 | 0.169833 |
| combined | 300 | ba_greedy_fifo | 0.000000 | 0.000000 | 1004.100000 | 0.225595 |
| combined | 300 | ba_greedy_reorder | 87.300000 | 0.073160 | 520.500000 | 0.189921 |
| combined | 320 | ba_greedy_fifo | 0.000000 | 0.000000 | 2471.300000 | 0.414025 |
| combined | 320 | ba_greedy_reorder | 164.500000 | 0.076160 | 1042.500000 | 0.227432 |

Paired Reorder-minus-FIFO safety effects:

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | starvation_count | -1.700000 | 4.944884 |
| static | 260 | max_task_wait | 0.004642 | 0.008591 |
| static | 280 | starvation_count | -30.500000 | 14.259374 |
| static | 280 | max_task_wait | -0.001124 | 0.007297 |
| static | 300 | starvation_count | -128.400000 | 36.998589 |
| static | 300 | max_task_wait | -0.002253 | 0.008095 |
| static | 320 | starvation_count | -342.900000 | 96.039860 |
| static | 320 | max_task_wait | -0.011460 | 0.010885 |
| combined | 260 | starvation_count | -43.000000 | 34.183736 |
| combined | 260 | max_task_wait | 0.002624 | 0.010535 |
| combined | 280 | starvation_count | -165.600000 | 48.170156 |
| combined | 280 | max_task_wait | -0.018670 | 0.015475 |
| combined | 300 | starvation_count | -483.600000 | 123.217627 |
| combined | 300 | max_task_wait | -0.035674 | 0.014975 |
| combined | 320 | starvation_count | -1428.800000 | 696.788188 |
| combined | 320 | max_task_wait | -0.186592 | 0.145956 |

`no_additional_starvation = True`. Absolute starvation counts
reflect total queue wait above 100 ms and are already nonzero in FIFO; safety is therefore
attributed using paired increases, not an impossible zero-count requirement at high load.

## H. ResNet/BERT fairness

| scenario | arrival_rate_tasks_per_second | task_type | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- | --- |
| static | 260 | bert | violation_rate | 0.000093 | 0.000266 |
| static | 260 | bert | slo_goodput | -0.010000 | 0.028212 |
| static | 260 | bert | tasks_processed_in_batch_ratio | -0.001914 | 0.003442 |
| static | 260 | bert | mean_waiting_time | -0.000528 | 0.000760 |
| static | 260 | resnet | violation_rate | -0.006266 | 0.009116 |
| static | 260 | resnet | slo_goodput | 1.000000 | 1.443866 |
| static | 260 | resnet | tasks_processed_in_batch_ratio | 0.005858 | 0.006246 |
| static | 260 | resnet | mean_waiting_time | -0.000348 | 0.000626 |
| static | 280 | bert | violation_rate | -0.001109 | 0.000720 |
| static | 280 | bert | slo_goodput | 0.125000 | 0.081296 |
| static | 280 | bert | tasks_processed_in_batch_ratio | -0.003915 | 0.004744 |
| static | 280 | bert | mean_waiting_time | -0.000528 | 0.001036 |
| static | 280 | resnet | violation_rate | -0.024411 | 0.012553 |
| static | 280 | resnet | slo_goodput | 4.085000 | 2.098915 |
| static | 280 | resnet | tasks_processed_in_batch_ratio | 0.009792 | 0.006202 |
| static | 280 | resnet | mean_waiting_time | -0.001701 | 0.000640 |
| static | 300 | bert | violation_rate | -0.006594 | 0.003080 |
| static | 300 | bert | slo_goodput | 0.800000 | 0.376245 |
| static | 300 | bert | tasks_processed_in_batch_ratio | -0.006214 | 0.008773 |
| static | 300 | bert | mean_waiting_time | -0.002076 | 0.000931 |
| static | 300 | resnet | violation_rate | -0.056347 | 0.023824 |
| static | 300 | resnet | slo_goodput | 10.115000 | 4.239333 |
| static | 300 | resnet | tasks_processed_in_batch_ratio | 0.008962 | 0.009243 |
| static | 300 | resnet | mean_waiting_time | -0.003297 | 0.001172 |
| combined | 260 | bert | violation_rate | -0.002452 | 0.003141 |
| combined | 260 | bert | slo_goodput | 0.260000 | 0.335848 |
| combined | 260 | bert | tasks_processed_in_batch_ratio | -0.002703 | 0.003651 |
| combined | 260 | bert | mean_waiting_time | -0.000800 | 0.001010 |
| combined | 260 | resnet | violation_rate | -0.023143 | 0.018553 |
| combined | 260 | resnet | slo_goodput | 3.635000 | 2.926698 |
| combined | 260 | resnet | tasks_processed_in_batch_ratio | 0.010756 | 0.008905 |
| combined | 260 | resnet | mean_waiting_time | -0.001759 | 0.001226 |
| combined | 280 | bert | violation_rate | -0.020769 | 0.004936 |
| combined | 280 | bert | slo_goodput | 2.345000 | 0.560565 |
| combined | 280 | bert | tasks_processed_in_batch_ratio | 0.000164 | 0.009181 |
| combined | 280 | bert | mean_waiting_time | -0.003043 | 0.001361 |
| combined | 280 | resnet | violation_rate | -0.063042 | 0.029543 |
| combined | 280 | resnet | slo_goodput | 10.540000 | 4.894087 |
| combined | 280 | resnet | tasks_processed_in_batch_ratio | 0.011386 | 0.008043 |
| combined | 280 | resnet | mean_waiting_time | -0.004858 | 0.001360 |
| combined | 300 | bert | violation_rate | -0.063362 | 0.021862 |
| combined | 300 | bert | slo_goodput | 7.650000 | 2.626313 |
| combined | 300 | bert | tasks_processed_in_batch_ratio | 0.002919 | 0.012545 |
| combined | 300 | bert | mean_waiting_time | -0.009032 | 0.002880 |
| combined | 300 | resnet | violation_rate | -0.110826 | 0.032716 |
| combined | 300 | resnet | slo_goodput | 19.835000 | 5.775956 |
| combined | 300 | resnet | tasks_processed_in_batch_ratio | 0.006686 | 0.014471 |
| combined | 300 | resnet | mean_waiting_time | -0.010518 | 0.002584 |

`severe_task_type_sacrifice = False`. A sacrifice requires
repeated paired-CI evidence of higher violation for one task type, not merely a noisy mean.

## I. 320 tasks/s stress point

| scenario | arrival_rate_tasks_per_second | metric | pairs | fifo_mean | reorder_mean | mean_paired_difference | std_paired_difference | ci95_paired_difference | ci95_lower | ci95_upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 320 | slo_goodput | 10 | 193.065000 | 219.365000 | 26.300000 | 6.295325 | 4.503091 | 21.796909 | 30.803091 |
| static | 320 | violation_rate | 10 | 0.396369 | 0.314350 | -0.082019 | 0.018966 | 0.013567 | -0.095585 | -0.068452 |
| static | 320 | throughput | 10 | 320.035000 | 320.035000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 320 | mean_e2e | 10 | 0.116734 | 0.109190 | -0.007544 | 0.002346 | 0.001678 | -0.009222 | -0.005866 |
| static | 320 | p95_e2e | 10 | 0.166574 | 0.154402 | -0.012172 | 0.004376 | 0.003131 | -0.015302 | -0.009041 |
| static | 320 | p99_e2e | 10 | 0.191824 | 0.178617 | -0.013207 | 0.004672 | 0.003342 | -0.016549 | -0.009865 |
| static | 320 | mean_queue_wait | 10 | 0.062429 | 0.055836 | -0.006593 | 0.002033 | 0.001454 | -0.008047 | -0.005139 |
| static | 320 | max_queue_depth | 10 | 8.800000 | 7.600000 | -1.200000 | 1.229273 | 0.879308 | -2.079308 | -0.320692 |
| static | 320 | mean_utilization | 10 | 0.996288 | 0.995405 | -0.000883 | 0.001356 | 0.000970 | -0.001853 | 0.000087 |
| combined | 320 | slo_goodput | 10 | 119.800000 | 176.860000 | 57.060000 | 26.414609 | 18.894560 | 38.165440 | 75.954560 |
| combined | 320 | violation_rate | 10 | 0.625175 | 0.446988 | -0.178187 | 0.081836 | 0.058538 | -0.236725 | -0.119649 |
| combined | 320 | throughput | 10 | 320.035000 | 320.035000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 320 | mean_e2e | 10 | 0.184315 | 0.126176 | -0.058140 | 0.076932 | 0.055030 | -0.113170 | -0.003109 |
| combined | 320 | p95_e2e | 10 | 0.336801 | 0.200607 | -0.136194 | 0.168591 | 0.120594 | -0.256788 | -0.015600 |
| combined | 320 | p99_e2e | 10 | 0.396031 | 0.236754 | -0.159276 | 0.187070 | 0.133813 | -0.293089 | -0.025464 |
| combined | 320 | mean_queue_wait | 10 | 0.121508 | 0.065946 | -0.055562 | 0.076697 | 0.054862 | -0.110424 | -0.000701 |
| combined | 320 | max_queue_depth | 10 | 17.300000 | 9.700000 | -7.600000 | 9.535897 | 6.821096 | -14.421096 | -0.778904 |
| combined | 320 | mean_utilization | 10 | 0.997489 | 0.995548 | -0.001941 | 0.001521 | 0.001088 | -0.003029 | -0.000853 |
| static | 320 | batch1_count | 10 | 4826.200000 | 4825.400000 | -0.800000 | 26.309272 | 18.819212 | -19.619212 | 18.019212 |
| static | 320 | batch4_count | 10 | 394.100000 | 394.100000 | 0.000000 | 6.896054 | 4.932797 | -4.932797 | 4.932797 |
| static | 320 | fifo_batch_count | 10 | 394.100000 | 0.000000 | -394.100000 | 36.136931 | 25.849007 | -419.949007 | -368.250993 |
| static | 320 | reorder_batch_count | 10 | 0.000000 | 394.100000 | 394.100000 | 34.597527 | 24.747861 | 369.352139 | 418.847861 |
| static | 320 | tasks_processed_in_batch_ratio | 10 | 0.245810 | 0.245935 | 0.000125 | 0.004083 | 0.002920 | -0.002796 | 0.003045 |
| static | 320 | mean_actual_batch_size | 10 | 1.226656 | 1.226657 | 0.000001 | 0.004870 | 0.003483 | -0.003482 | 0.003484 |
| combined | 320 | batch1_count | 10 | 4284.600000 | 4309.000000 | 24.400000 | 40.125359 | 28.701959 | -4.301959 | 53.101959 |
| combined | 320 | batch4_count | 10 | 529.500000 | 523.200000 | -6.300000 | 10.133004 | 7.248211 | -13.548211 | 0.948211 |
| combined | 320 | fifo_batch_count | 10 | 529.500000 | 0.000000 | -529.500000 | 62.663564 | 44.823699 | -574.323699 | -484.676301 |
| combined | 320 | reorder_batch_count | 10 | 0.000000 | 523.200000 | 523.200000 | 59.411559 | 42.497516 | 480.702484 | 565.697516 |
| combined | 320 | tasks_processed_in_batch_ratio | 10 | 0.330324 | 0.326518 | -0.003806 | 0.006289 | 0.004499 | -0.008305 | 0.000693 |
| combined | 320 | mean_actual_batch_size | 10 | 1.331155 | 1.325837 | -0.005318 | 0.008368 | 0.005985 | -0.011303 | 0.000668 |
| static | 320 | mean_queue_length | 10 | 2.978391 | 2.692581 | -0.285810 | 0.086519 | 0.061887 | -0.347697 | -0.223922 |
| static | 320 | p95_queue_length | 10 | 5.500000 | 5.000000 | -0.500000 | 0.527046 | 0.377000 | -0.877000 | -0.123000 |
| static | 320 | max_queue_length | 10 | 8.700000 | 7.400000 | -1.300000 | 1.159502 | 0.829400 | -2.129400 | -0.470600 |
| static | 320 | measurement_queue_growth | 10 | -2.500000 | -0.900000 | 1.600000 | 4.477102 | 3.202503 | -1.602503 | 4.802503 |
| static | 320 | queue_growth_slope | 10 | -0.015470 | 0.001010 | 0.016481 | 0.102868 | 0.073583 | -0.057102 | 0.090063 |
| combined | 320 | mean_queue_length | 10 | 5.307534 | 3.105914 | -2.201619 | 3.005770 | 2.150049 | -4.351668 | -0.051571 |
| combined | 320 | p95_queue_length | 10 | 12.000000 | 6.100000 | -5.900000 | 7.752419 | 5.545361 | -11.445361 | -0.354639 |
| combined | 320 | max_queue_length | 10 | 17.300000 | 9.700000 | -7.600000 | 9.535897 | 6.821096 | -14.421096 | -0.778904 |
| combined | 320 | measurement_queue_growth | 10 | -0.300000 | -1.700000 | -1.400000 | 4.273952 | 3.057189 | -4.457189 | 1.657189 |
| combined | 320 | queue_growth_slope | 10 | 0.270070 | -0.237596 | -0.507666 | 1.921758 | 1.374647 | -1.882313 | 0.866982 |

The stress point is reported separately and cannot by itself establish mechanism validity.

## J. Causal chain and net benefit

- Effective Batch evidence: `True`.
- At least one primary service-quality/queue benefit with paired evidence: `True`.
- Safe behavior without starvation or severe task-type sacrifice: `True`.
- Cross-rate consistency: `True`.

The experiment stops here. No next-stage mechanism is implemented automatically.
