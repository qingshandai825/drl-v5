# Node-wise PPO Combined Diagnosis

## Verdict

**Combined 0.8 and 1.0 are normal - stop without adding mechanisms.**

- A. Node-wise PPO remains non-collapsed at both loads: **True**.
- B. Reliable dynamic response at 144 tasks/s: **True**.
- C. Dynamic response remains at 180 tasks/s: **True**.
- D. No erroneous avoidance or new concentration under simultaneous disturbances:
  **True**.
- E. PPO gaps versus Greedy and RR are shown below.

All interval columns are 95% confidence-interval half-widths. Deterministic baselines
have zero sampling CI; Uniform Random and stochastic PPO use ten seeds.

## Performance (mean and 95% CI)

| load_ratio | policy | violation_rate_mean | violation_rate_ci95 | slo_goodput_mean | slo_goodput_ci95 | mean_e2e_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_wait_mean | throughput_mean | mean_utilization_mean | max_queue_depth_mean | top1_assignment_ratio_mean | top2_assignment_ratio_mean | policy_entropy_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.800000 | rr | 0.042577 | 0.000000 | 141.666667 | 0.000000 | 0.069439 | 0.114346 | 0.480940 | 0.013749 | 147.966667 | 0.606943 | 9.000000 | 0.111286 | 0.222573 |  |
| 0.800000 | least_queue | 0.000000 | 0.000000 | 147.966667 | 0.000000 | 0.049091 | 0.090000 | 0.095000 | 0.001030 | 147.966667 | 0.548905 | 2.000000 | 0.212210 | 0.396260 |  |
| 0.800000 | greedy | 0.000000 | 0.000000 | 147.966667 | 0.000000 | 0.050701 | 0.079010 | 0.091082 | 0.009355 | 147.966667 | 0.482820 | 3.000000 | 0.264023 | 0.502365 |  |
| 0.800000 | uniform_random | 0.270106 | 0.012952 | 108.000000 | 1.916439 | 0.128723 | 0.402140 | 1.024622 | 0.072869 | 147.966667 | 0.609428 | 22.300000 | 0.117797 | 0.232868 |  |
| 0.800000 | ppo_nodewise | 0.013246 | 0.001222 | 146.006667 | 0.180820 | 0.057363 | 0.101736 | 0.138030 | 0.010857 | 147.966667 | 0.529229 | 4.800000 | 0.239626 | 0.449854 | 1.795438 |
| 1.000000 | rr | 0.218016 | 0.000000 | 143.233333 | 0.000000 | 0.238756 | 1.887124 | 2.736571 | 0.183090 | 183.166667 | 0.745678 | 62.000000 | 0.111192 | 0.222384 |  |
| 1.000000 | least_queue | 0.003822 | 0.000000 | 182.466667 | 0.000000 | 0.053321 | 0.090666 | 0.106966 | 0.003565 | 183.166667 | 0.685857 | 3.000000 | 0.191447 | 0.362147 |  |
| 1.000000 | greedy | 0.003276 | 0.000000 | 182.566667 | 0.000000 | 0.058345 | 0.090783 | 0.107326 | 0.013293 | 183.166667 | 0.629641 | 4.000000 | 0.213831 | 0.409463 |  |
| 1.000000 | uniform_random | 0.476215 | 0.013579 | 95.940000 | 2.487179 | 0.383103 | 2.239507 | 2.886316 | 0.327302 | 183.166667 | 0.746454 | 66.200000 | 0.118235 | 0.233612 |  |
| 1.000000 | ppo_nodewise | 0.046515 | 0.003039 | 174.646667 | 0.556600 | 0.066731 | 0.126598 | 0.166596 | 0.019278 | 183.166667 | 0.657998 | 6.800000 | 0.225041 | 0.421510 | 1.807023 |

## Combined response checks

| load_ratio | arrival_rate | collapse | network_before | network_during | network_after | compute_before | compute_during | compute_after | network_response | compute_response | recovery | normal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.800000 | 144.000000 | False | 0.287978 | 0.202043 | 0.291991 | 0.153876 | 0.112390 | 0.155441 | True | True | True | True |
| 1.000000 | 180.000000 | False | 0.294597 | 0.229754 | 0.295854 | 0.152267 | 0.109618 | 0.154168 | True | True | True | True |

## PPO gaps versus RR and Greedy

| load_ratio | baseline | violation_rate_gap | slo_goodput_gap | p99_e2e_gap |
| --- | --- | --- | --- | --- |
| 0.800000 | rr | -0.029331 | 4.340000 | -0.342910 |
| 0.800000 | greedy | 0.013246 | -1.960000 | 0.046948 |
| 1.000000 | rr | -0.171501 | 31.413333 | -2.569974 |
| 1.000000 | greedy | 0.043239 | -7.920000 | 0.059271 |

The network and compute disturbance windows exactly overlap from
12.0s to
22.0s. Detailed probability, assignment, and
committed-backlog statistics for that overlap are saved in overlap_behavior.csv.

No training, algorithm, model, reward, state, normalization, simulator, topology,
workload, or disturbance parameter was changed. This evaluation stops here.
