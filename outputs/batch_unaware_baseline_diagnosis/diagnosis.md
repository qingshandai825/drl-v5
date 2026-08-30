# Batch-unaware Opportunistic Batching Diagnosis

## Direct answers A-G

**A. Natural Batch-4 ratios.** Averaged over the six scenario-load cells, completed
task Batch-4 ratios are: Uniform Random **3.64%**, RR
**0.57%**, Greedy **0.018%**, and Least Queue
**0.002%**. Every non-empty FIFO-prefix opportunity was realized:
**True**.

**B. Load effect.** The 1.0-minus-0.6 Batch-ratio change is positive in
**8/8** scenario-policy pairs. Natural
batching therefore increases with load in every tested pair, although the absolute
increase for Least Queue and Greedy remains tiny.

**C. Policy effect.** The difference is material: Uniform Random creates by far the
most natural clustering, RR creates a smaller amount once queues build, and the two
load-spreading heuristics stay close to zero. Thus unchanged routing behavior alone
strongly changes Batch opportunity frequency.

**D. Dispersive heuristics.** Yes. Least Queue and Greedy spread arrivals sufficiently
well that their overall task Batch ratios are only **0.002%** and
**0.018%**, versus **0.57%** for RR and
**3.64%** for Random.

**E. RR pattern.** RR is exactly zero at static 0.6/0.8, then reaches
**0.34%**
at static 1.0. In Combined it rises from **0.00%**
to **0.73%** and
**2.36%**. At Combined 1.0,
observed mean Batch-4 counts occur on the slower T4 nodes (N3=17.3, N5=28.4, N6=22.0, N8=36.4, N9=23.3); the fixed
cycle is not itself a four-task same-type pattern, but accumulated FIFO queues create
opportunities under load.

**F. Task mix effect.** Pooling all policies/scenarios/loads, ResNet's empirical task
Batch ratio is **1.64%**, versus **0.59%** for BERT. The 60%
ResNet frequency produces clearly more four-item same-type prefixes than the 40% BERT
class; the detailed per-policy ratios remain in `task_type_summary.csv`.

**G. Backend sanity.** All **240** runs drained completely: **True**.
At Combined 1.0, violation rates are RR
**15.15%**, Least Queue
**0.26%**, Greedy
**0.13%**, and Uniform Random
**35.58%**. Throughput remains
**179.49–179.49
tasks/s** across these policies, while latency/queueing ranks consistently with their
routing behavior. The Batch backend therefore behaves coherently; these figures are
not a PPO performance claim.

## Frozen scope and calibration

The validated strict FIFO Batch executor is unchanged: one FIFO per node, B=4, only
Batch-1/Batch-4, no reordering, look-ahead extraction, active waiting, timeout, partial
batch, or parallel GPU execution. RR, Least Queue, Greedy, and Uniform Random retain
their original node-selection definitions. PPO was not run.

The formal synthetic calibration uses one moderate, preregistered efficiency parameter,
`efficiency_gain = 2.0`. These are mechanism-study values, not measured GPU benchmarks.

| task_type | gpu_type | T_batch1 | T_batch4 | efficiency_gain | source_type |
| --- | --- | --- | --- | --- | --- |
| resnet | A100 | 0.018000 | 0.036000 | 2.000000 | synthetic_batch_calibration |
| resnet | T4 | 0.035000 | 0.070000 | 2.000000 | synthetic_batch_calibration |
| bert | A100 | 0.032000 | 0.064000 | 2.000000 | synthetic_batch_calibration |
| bert | T4 | 0.060000 | 0.120000 | 2.000000 | synthetic_batch_calibration |

## A. Natural Batch-4 formation without Batch-aware routing

The table reports mean and 95% CI over ten paired environment seeds. Task batch ratio
is the fraction of completed measurement tasks executed in Batch-4.

| scenario | load_ratio | policy | tasks_processed_in_batch_ratio_mean | tasks_processed_in_batch_ratio_ci95 | batch4_execution_ratio_mean | batch4_count_mean | consecutive_same_type_prefix_opportunity_count_mean | batch_opportunity_realization_rate_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.600000 | rr | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| static | 0.600000 | least_queue | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| static | 0.600000 | greedy | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| static | 0.600000 | uniform_random | 0.006337 | 0.001099 | 0.001592 | 20.500000 | 20.500000 | 1.000000 |
| static | 0.800000 | rr | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| static | 0.800000 | least_queue | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| static | 0.800000 | greedy | 0.000023 | 0.000052 | 0.000006 | 0.100000 | 0.100000 | 1.000000 |
| static | 0.800000 | uniform_random | 0.023454 | 0.001200 | 0.005976 | 101.100000 | 101.100000 | 1.000000 |
| static | 1.000000 | rr | 0.003375 | 0.000804 | 0.000846 | 18.200000 | 18.200000 | 1.000000 |
| static | 1.000000 | least_queue | 0.000018 | 0.000042 | 0.000005 | 0.100000 | 0.100000 | 1.000000 |
| static | 1.000000 | greedy | 0.000074 | 0.000068 | 0.000019 | 0.400000 | 0.400000 | 1.000000 |
| static | 1.000000 | uniform_random | 0.066073 | 0.002309 | 0.017386 | 355.900000 | 355.900000 | 1.000000 |
| combined | 0.600000 | rr | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| combined | 0.600000 | least_queue | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| combined | 0.600000 | greedy | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| combined | 0.600000 | uniform_random | 0.009176 | 0.000880 | 0.002310 | 29.700000 | 29.700000 | 1.000000 |
| combined | 0.800000 | rr | 0.007309 | 0.002860 | 0.001840 | 31.500000 | 31.500000 | 1.000000 |
| combined | 0.800000 | least_queue | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |  |
| combined | 0.800000 | greedy | 0.000047 | 0.000070 | 0.000012 | 0.200000 | 0.200000 | 1.000000 |
| combined | 0.800000 | uniform_random | 0.033010 | 0.002728 | 0.008472 | 142.300000 | 142.300000 | 1.000000 |
| combined | 1.000000 | rr | 0.023642 | 0.008146 | 0.006040 | 127.400000 | 127.400000 | 1.000000 |
| combined | 1.000000 | least_queue | 0.000074 | 0.000092 | 0.000019 | 0.400000 | 0.400000 | 1.000000 |
| combined | 1.000000 | greedy | 0.000909 | 0.000622 | 0.000228 | 4.900000 | 4.900000 | 1.000000 |
| combined | 1.000000 | uniform_random | 0.080406 | 0.003549 | 0.021401 | 433.100000 | 433.100000 | 1.000000 |

Every observed FIFO-prefix opportunity was realized. This 100% realization rate is a
property of the frozen executor; policy differences appear in how often opportunities
arise, not whether the backend accepts them.

## B. Load trend

| scenario | policy | ratio_at_0.6 | ratio_at_1.0 | high_minus_low | increases |
| --- | --- | --- | --- | --- | --- |
| combined | greedy | 0.000000 | 0.000909 | 0.000909 | True |
| combined | least_queue | 0.000000 | 0.000074 | 0.000074 | True |
| combined | rr | 0.000000 | 0.023642 | 0.023642 | True |
| combined | uniform_random | 0.009176 | 0.080406 | 0.071230 | True |
| static | greedy | 0.000000 | 0.000074 | 0.000074 | True |
| static | least_queue | 0.000000 | 0.000018 | 0.000018 | True |
| static | rr | 0.000000 | 0.003375 | 0.003375 | True |
| static | uniform_random | 0.006337 | 0.066073 | 0.059736 | True |

The `high_minus_low` column directly states whether natural batching rises from load
0.6 to 1.0 for each scenario-policy pair; no monotonic trend is assumed in advance.

## C-D-E. Routing-induced differences

| policy | mean_task_batch_ratio | mean_batch4_execution_ratio |
| --- | --- | --- |
| greedy | 0.000176 | 0.000044 |
| least_queue | 0.000015 | 0.000004 |
| rr | 0.005721 | 0.001454 |
| uniform_random | 0.036409 | 0.009523 |

This comparison answers whether dispersive Least Queue/Greedy routing reduces natural
same-type aggregation relative to RR, and whether RR's fixed cycle creates a repeatable
pattern. Per-node evidence is retained in `node_batch_summary.csv`; fixed RR assignment
alone does not guarantee batching because network arrival order and GPU busy periods
still determine each FIFO prefix.

## F. ResNet 60% versus BERT 40%

| scenario | load_ratio | policy | task_type | tasks_processed_in_batch_ratio_mean | tasks_processed_in_batch_ratio_ci95 | completed_tasks_mean | batched_tasks_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.600000 | rr | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| static | 0.600000 | rr | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| static | 0.600000 | least_queue | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| static | 0.600000 | least_queue | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| static | 0.600000 | greedy | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| static | 0.600000 | greedy | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| static | 0.600000 | uniform_random | bert | 0.003343 | 0.001484 | 5168.700000 | 17.200000 |
| static | 0.600000 | uniform_random | resnet | 0.008340 | 0.001602 | 7771.000000 | 64.800000 |
| static | 0.800000 | rr | bert | 0.000000 | 0.000000 | 6881.500000 | 0.000000 |
| static | 0.800000 | rr | resnet | 0.000000 | 0.000000 | 10340.600000 | 0.000000 |
| static | 0.800000 | least_queue | bert | 0.000000 | 0.000000 | 6881.500000 | 0.000000 |
| static | 0.800000 | least_queue | resnet | 0.000000 | 0.000000 | 10340.600000 | 0.000000 |
| static | 0.800000 | greedy | bert | 0.000000 | 0.000000 | 6881.500000 | 0.000000 |
| static | 0.800000 | greedy | resnet | 0.000038 | 0.000087 | 10340.600000 | 0.400000 |
| static | 0.800000 | uniform_random | bert | 0.010819 | 0.001671 | 6881.500000 | 74.400000 |
| static | 0.800000 | uniform_random | resnet | 0.031869 | 0.001339 | 10340.600000 | 329.500000 |
| static | 1.000000 | rr | bert | 0.000975 | 0.000530 | 8589.500000 | 8.400000 |
| static | 1.000000 | rr | resnet | 0.004971 | 0.001130 | 12949.000000 | 64.400000 |
| static | 1.000000 | least_queue | bert | 0.000046 | 0.000104 | 8589.500000 | 0.400000 |
| static | 1.000000 | least_queue | resnet | 0.000000 | 0.000000 | 12949.000000 | 0.000000 |
| static | 1.000000 | greedy | bert | 0.000046 | 0.000104 | 8589.500000 | 0.400000 |
| static | 1.000000 | greedy | resnet | 0.000093 | 0.000107 | 12949.000000 | 1.200000 |
| static | 1.000000 | uniform_random | bert | 0.032714 | 0.003193 | 8589.500000 | 281.100000 |
| static | 1.000000 | uniform_random | resnet | 0.088188 | 0.003021 | 12949.000000 | 1142.100000 |
| combined | 0.600000 | rr | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| combined | 0.600000 | rr | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| combined | 0.600000 | least_queue | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| combined | 0.600000 | least_queue | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| combined | 0.600000 | greedy | bert | 0.000000 | 0.000000 | 5168.700000 | 0.000000 |
| combined | 0.600000 | greedy | resnet | 0.000000 | 0.000000 | 7771.000000 | 0.000000 |
| combined | 0.600000 | uniform_random | bert | 0.004652 | 0.001390 | 5168.700000 | 24.000000 |
| combined | 0.600000 | uniform_random | resnet | 0.012201 | 0.001593 | 7771.000000 | 94.800000 |
| combined | 0.800000 | rr | bert | 0.003130 | 0.001297 | 6881.500000 | 21.600000 |
| combined | 0.800000 | rr | resnet | 0.010096 | 0.003944 | 10340.600000 | 104.400000 |
| combined | 0.800000 | least_queue | bert | 0.000000 | 0.000000 | 6881.500000 | 0.000000 |
| combined | 0.800000 | least_queue | resnet | 0.000000 | 0.000000 | 10340.600000 | 0.000000 |
| combined | 0.800000 | greedy | bert | 0.000000 | 0.000000 | 6881.500000 | 0.000000 |
| combined | 0.800000 | greedy | resnet | 0.000077 | 0.000116 | 10340.600000 | 0.800000 |
| combined | 0.800000 | uniform_random | bert | 0.015811 | 0.001354 | 6881.500000 | 108.800000 |
| combined | 0.800000 | uniform_random | resnet | 0.044468 | 0.004178 | 10340.600000 | 459.900000 |
| combined | 1.000000 | rr | bert | 0.011067 | 0.004114 | 8589.500000 | 95.200000 |
| combined | 1.000000 | rr | resnet | 0.032003 | 0.010975 | 12949.000000 | 414.400000 |
| combined | 1.000000 | least_queue | bert | 0.000046 | 0.000104 | 8589.500000 | 0.400000 |
| combined | 1.000000 | least_queue | resnet | 0.000092 | 0.000106 | 12949.000000 | 1.200000 |
| combined | 1.000000 | greedy | bert | 0.000462 | 0.000515 | 8589.500000 | 4.000000 |
| combined | 1.000000 | greedy | resnet | 0.001201 | 0.000970 | 12949.000000 | 15.600000 |
| combined | 1.000000 | uniform_random | bert | 0.040164 | 0.002556 | 8589.500000 | 345.100000 |
| combined | 1.000000 | uniform_random | resnet | 0.107092 | 0.005303 | 12949.000000 | 1386.900000 |

The table reports the empirical difference directly; the more frequent ResNet class
has more chances to create four-task runs, but routing and service time can change the
realized ratio.

## Per-node Batch behavior

| scenario | load_ratio | policy | node_id | batch4_count_mean | batch4_count_ci95 | tasks_processed_in_batch_ratio_mean | tasks_processed_in_batch_ratio_ci95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.600000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | rr | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.600000 | uniform_random | N1 | 0.200000 | 0.301600 | 0.000556 | 0.000839 |
| static | 0.600000 | uniform_random | N2 | 0.100000 | 0.226200 | 0.000280 | 0.000633 |
| static | 0.600000 | uniform_random | N3 | 4.100000 | 1.524871 | 0.011457 | 0.004065 |
| static | 0.600000 | uniform_random | N4 | 0.200000 | 0.301600 | 0.000547 | 0.000825 |
| static | 0.600000 | uniform_random | N5 | 3.900000 | 1.734200 | 0.010712 | 0.004661 |
| static | 0.600000 | uniform_random | N6 | 3.300000 | 0.678600 | 0.009285 | 0.001859 |
| static | 0.600000 | uniform_random | N7 | 0.300000 | 0.345526 | 0.000826 | 0.000952 |
| static | 0.600000 | uniform_random | N8 | 4.500000 | 1.479455 | 0.012340 | 0.004148 |
| static | 0.600000 | uniform_random | N9 | 3.900000 | 1.236652 | 0.010942 | 0.003447 |
| static | 0.800000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | rr | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N1 | 0.100000 | 0.226200 | 0.000086 | 0.000195 |
| static | 0.800000 | greedy | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 0.800000 | uniform_random | N1 | 0.500000 | 0.695154 | 0.001030 | 0.001415 |
| static | 0.800000 | uniform_random | N2 | 0.900000 | 0.626319 | 0.001920 | 0.001328 |
| static | 0.800000 | uniform_random | N3 | 20.900000 | 3.098747 | 0.043697 | 0.006023 |
| static | 0.800000 | uniform_random | N4 | 1.200000 | 0.738766 | 0.002488 | 0.001537 |
| static | 0.800000 | uniform_random | N5 | 19.500000 | 3.651260 | 0.040303 | 0.007254 |
| static | 0.800000 | uniform_random | N6 | 17.000000 | 2.997091 | 0.036027 | 0.006142 |
| static | 0.800000 | uniform_random | N7 | 1.200000 | 0.738766 | 0.002473 | 0.001494 |
| static | 0.800000 | uniform_random | N8 | 21.000000 | 2.384357 | 0.043229 | 0.004940 |
| static | 0.800000 | uniform_random | N9 | 18.900000 | 2.889896 | 0.039552 | 0.006047 |
| static | 1.000000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | rr | N3 | 4.000000 | 1.168092 | 0.006677 | 0.001934 |
| static | 1.000000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | rr | N5 | 3.400000 | 1.438540 | 0.005679 | 0.002405 |
| static | 1.000000 | rr | N6 | 3.500000 | 1.479455 | 0.005834 | 0.002447 |
| static | 1.000000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | rr | N8 | 3.200000 | 1.340340 | 0.005335 | 0.002212 |
| static | 1.000000 | rr | N9 | 4.100000 | 0.711322 | 0.006853 | 0.001192 |
| static | 1.000000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | least_queue | N8 | 0.100000 | 0.226200 | 0.000295 | 0.000667 |
| static | 1.000000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N1 | 0.100000 | 0.226200 | 0.000085 | 0.000191 |
| static | 1.000000 | greedy | N2 | 0.300000 | 0.345526 | 0.000255 | 0.000293 |
| static | 1.000000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static | 1.000000 | uniform_random | N1 | 4.400000 | 1.398462 | 0.007334 | 0.002297 |
| static | 1.000000 | uniform_random | N2 | 2.800000 | 1.252639 | 0.004738 | 0.002110 |
| static | 1.000000 | uniform_random | N3 | 68.400000 | 8.424579 | 0.114021 | 0.012309 |
| static | 1.000000 | uniform_random | N4 | 3.600000 | 1.314644 | 0.005976 | 0.002160 |
| static | 1.000000 | uniform_random | N5 | 70.100000 | 6.773002 | 0.116130 | 0.010149 |
| static | 1.000000 | uniform_random | N6 | 65.100000 | 6.971545 | 0.108986 | 0.009810 |
| static | 1.000000 | uniform_random | N7 | 4.000000 | 1.011597 | 0.006642 | 0.001659 |
| static | 1.000000 | uniform_random | N8 | 68.100000 | 6.525041 | 0.113696 | 0.009914 |
| static | 1.000000 | uniform_random | N9 | 69.400000 | 6.228606 | 0.115630 | 0.008733 |
| combined | 0.600000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | rr | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.600000 | uniform_random | N1 | 0.200000 | 0.301600 | 0.000556 | 0.000839 |
| combined | 0.600000 | uniform_random | N2 | 0.100000 | 0.226200 | 0.000280 | 0.000633 |
| combined | 0.600000 | uniform_random | N3 | 5.100000 | 2.371207 | 0.014159 | 0.006228 |
| combined | 0.600000 | uniform_random | N4 | 0.400000 | 0.500147 | 0.001112 | 0.001396 |
| combined | 0.600000 | uniform_random | N5 | 6.000000 | 1.877445 | 0.016576 | 0.005171 |
| combined | 0.600000 | uniform_random | N6 | 5.000000 | 1.907486 | 0.014072 | 0.005319 |
| combined | 0.600000 | uniform_random | N7 | 0.300000 | 0.345526 | 0.000826 | 0.000952 |
| combined | 0.600000 | uniform_random | N8 | 7.200000 | 1.901516 | 0.019714 | 0.005169 |
| combined | 0.600000 | uniform_random | N9 | 5.400000 | 2.190497 | 0.015150 | 0.006170 |
| combined | 0.800000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | rr | N3 | 3.000000 | 4.635721 | 0.006260 | 0.009672 |
| combined | 0.800000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | rr | N5 | 7.900000 | 7.729511 | 0.016473 | 0.016104 |
| combined | 0.800000 | rr | N6 | 5.400000 | 6.364046 | 0.011362 | 0.013400 |
| combined | 0.800000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | rr | N8 | 9.000000 | 6.836082 | 0.018749 | 0.014244 |
| combined | 0.800000 | rr | N9 | 6.200000 | 7.308746 | 0.012948 | 0.015297 |
| combined | 0.800000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N1 | 0.200000 | 0.301600 | 0.000177 | 0.000267 |
| combined | 0.800000 | greedy | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 0.800000 | uniform_random | N1 | 0.900000 | 0.711322 | 0.001862 | 0.001461 |
| combined | 0.800000 | uniform_random | N2 | 1.500000 | 1.359293 | 0.003176 | 0.002817 |
| combined | 0.800000 | uniform_random | N3 | 25.800000 | 8.817610 | 0.053616 | 0.017314 |
| combined | 0.800000 | uniform_random | N4 | 1.300000 | 0.757761 | 0.002698 | 0.001580 |
| combined | 0.800000 | uniform_random | N5 | 28.000000 | 9.141764 | 0.057733 | 0.018383 |
| combined | 0.800000 | uniform_random | N6 | 23.700000 | 9.042029 | 0.050260 | 0.019187 |
| combined | 0.800000 | uniform_random | N7 | 1.900000 | 1.236652 | 0.003924 | 0.002524 |
| combined | 0.800000 | uniform_random | N8 | 34.200000 | 10.403014 | 0.070267 | 0.021163 |
| combined | 0.800000 | uniform_random | N9 | 25.000000 | 7.232114 | 0.052414 | 0.015357 |
| combined | 1.000000 | rr | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | rr | N2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | rr | N3 | 17.300000 | 19.516952 | 0.028969 | 0.032722 |
| combined | 1.000000 | rr | N4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | rr | N5 | 28.400000 | 23.524800 | 0.047442 | 0.039287 |
| combined | 1.000000 | rr | N6 | 22.000000 | 20.960658 | 0.036942 | 0.035259 |
| combined | 1.000000 | rr | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | rr | N8 | 36.400000 | 25.288130 | 0.060618 | 0.042062 |
| combined | 1.000000 | rr | N9 | 23.300000 | 22.003498 | 0.038806 | 0.036582 |
| combined | 1.000000 | least_queue | N1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | least_queue | N2 | 0.100000 | 0.226200 | 0.000098 | 0.000221 |
| combined | 1.000000 | least_queue | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | least_queue | N4 | 0.200000 | 0.301600 | 0.000263 | 0.000397 |
| combined | 1.000000 | least_queue | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | least_queue | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | least_queue | N7 | 0.100000 | 0.226200 | 0.000179 | 0.000404 |
| combined | 1.000000 | least_queue | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | least_queue | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N1 | 2.000000 | 1.752138 | 0.001698 | 0.001469 |
| combined | 1.000000 | greedy | N2 | 2.800000 | 1.960400 | 0.002399 | 0.001658 |
| combined | 1.000000 | greedy | N3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N4 | 0.100000 | 0.226200 | 0.000097 | 0.000219 |
| combined | 1.000000 | greedy | N5 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N6 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N7 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | greedy | N9 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| combined | 1.000000 | uniform_random | N1 | 6.600000 | 2.616282 | 0.011021 | 0.004380 |
| combined | 1.000000 | uniform_random | N2 | 4.100000 | 2.830263 | 0.006927 | 0.004745 |
| combined | 1.000000 | uniform_random | N3 | 77.900000 | 20.573149 | 0.129419 | 0.031958 |
| combined | 1.000000 | uniform_random | N4 | 5.600000 | 1.971966 | 0.009331 | 0.003307 |
| combined | 1.000000 | uniform_random | N5 | 87.200000 | 18.133034 | 0.144367 | 0.029164 |
| combined | 1.000000 | uniform_random | N6 | 76.000000 | 14.694297 | 0.127323 | 0.023982 |
| combined | 1.000000 | uniform_random | N7 | 6.100000 | 3.294385 | 0.010156 | 0.005478 |
| combined | 1.000000 | uniform_random | N8 | 88.900000 | 17.914285 | 0.148247 | 0.028935 |
| combined | 1.000000 | uniform_random | N9 | 80.700000 | 12.871334 | 0.134689 | 0.021608 |

## G. Backend performance sanity check

All performance fields are finite and within their physical ranges: **True**.
These values confirm the backend drains and produces coherent SLO/latency/throughput
metrics; they are not used as a PPO comparison conclusion.

| scenario | load_ratio | policy | violation_rate_mean | slo_goodput_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_wait_mean | throughput_mean | mean_utilization_mean | max_queue_depth_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.600000 | rr | 0.000293 | 107.799167 | 0.090000 | 0.093318 | 0.000634 | 107.830833 | 0.424921 | 1.500000 |
| static | 0.600000 | least_queue | 0.000000 | 107.830833 | 0.075000 | 0.090000 | 0.000085 | 107.830833 | 0.370136 | 1.200000 |
| static | 0.600000 | greedy | 0.000000 | 107.830833 | 0.057792 | 0.064701 | 0.004143 | 107.830833 | 0.306907 | 2.300000 |
| static | 0.600000 | uniform_random | 0.094195 | 97.674167 | 0.151443 | 0.215349 | 0.017031 | 107.830833 | 0.423392 | 7.600000 |
| static | 0.800000 | rr | 0.005919 | 142.667500 | 0.092379 | 0.116164 | 0.003024 | 143.517500 | 0.565693 | 2.800000 |
| static | 0.800000 | least_queue | 0.000006 | 143.516667 | 0.075000 | 0.090000 | 0.000516 | 143.517500 | 0.506590 | 2.000000 |
| static | 0.800000 | greedy | 0.000000 | 143.517500 | 0.064478 | 0.074931 | 0.006861 | 143.517500 | 0.432912 | 3.100000 |
| static | 0.800000 | uniform_random | 0.182314 | 117.352500 | 0.209701 | 0.304210 | 0.031521 | 143.517500 | 0.558650 | 11.200000 |
| static | 1.000000 | rr | 0.087868 | 163.705000 | 0.145099 | 0.196242 | 0.015259 | 179.487500 | 0.705963 | 6.200000 |
| static | 1.000000 | least_queue | 0.000241 | 179.444167 | 0.089853 | 0.090000 | 0.001835 | 179.487500 | 0.639771 | 3.500000 |
| static | 1.000000 | greedy | 0.000032 | 179.481667 | 0.073709 | 0.083572 | 0.010365 | 179.487500 | 0.573266 | 3.900000 |
| static | 1.000000 | uniform_random | 0.314132 | 123.097500 | 0.334730 | 0.504980 | 0.062704 | 179.487500 | 0.681756 | 20.800000 |
| combined | 0.600000 | rr | 0.011441 | 106.595000 | 0.095455 | 0.130677 | 0.001374 | 107.830833 | 0.442733 | 2.200000 |
| combined | 0.600000 | least_queue | 0.000872 | 107.736667 | 0.079900 | 0.102500 | 0.000136 | 107.830833 | 0.385998 | 1.700000 |
| combined | 0.600000 | greedy | 0.000000 | 107.830833 | 0.063684 | 0.073252 | 0.004696 | 107.830833 | 0.319179 | 2.900000 |
| combined | 0.600000 | uniform_random | 0.122563 | 94.610833 | 0.176076 | 0.293464 | 0.021247 | 107.830833 | 0.440237 | 9.700000 |
| combined | 0.800000 | rr | 0.049857 | 136.354167 | 0.147545 | 0.393254 | 0.012425 | 143.517500 | 0.585862 | 10.300000 |
| combined | 0.800000 | least_queue | 0.001255 | 143.337500 | 0.089000 | 0.106824 | 0.000749 | 143.517500 | 0.525306 | 2.300000 |
| combined | 0.800000 | greedy | 0.000041 | 143.511667 | 0.071538 | 0.084396 | 0.007798 | 143.517500 | 0.449991 | 3.600000 |
| combined | 0.800000 | uniform_random | 0.219099 | 112.068333 | 0.296817 | 0.958357 | 0.055501 | 143.517500 | 0.577556 | 29.600000 |
| combined | 1.000000 | rr | 0.151490 | 152.281667 | 1.244249 | 3.359530 | 0.162070 | 179.487500 | 0.722126 | 81.600000 |
| combined | 1.000000 | least_queue | 0.002564 | 179.027500 | 0.090000 | 0.110444 | 0.002536 | 179.487500 | 0.661447 | 4.400000 |
| combined | 1.000000 | greedy | 0.001346 | 179.245833 | 0.082715 | 0.098453 | 0.011921 | 179.487500 | 0.594719 | 4.500000 |
| combined | 1.000000 | uniform_random | 0.355793 | 115.618333 | 1.537272 | 4.012821 | 0.234703 | 179.487500 | 0.700274 | 98.600000 |

## Opportunity definition

`consecutive_same_type_prefix_opportunity_count` is counted at an idle-GPU dequeue
decision when the first four FIFO tasks have identical type. Under the strict executor
that decision immediately runs Batch-4, so `possible_batch4_opportunities` and
`realized_batch4_count` are equal, and the realization rate is defined only when the
denominator is non-zero.

This stage stops here: no PPO training, Batch-aware state, Reward/baseline modification,
MSL, formal load sweep, attention, or counterfactual reward was introduced.
