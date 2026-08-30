# PPO Dynamic Training Diagnosis

## Verdict

**INSUFFICIENT DYNAMIC RESPONSE - stopped without new mechanisms**

- A. PPO remains non-collapsed: **True**.
- B. PPO significantly outperforms Uniform Random (paired violation-rate 95% CI): **True**.
- C. Backlog increase decreases target probability meaningfully: **False**.
- D. Network disturbance decreases affected-center probability: **False**.
- E. Compute slowdown decreases affected-node probability: **False**.
- F. Probabilities recover after both disturbances: **False**.

Stochastic PPO is the primary PPO metric. Deterministic argmax is diagnostic only.

## Primary evaluation

| scenario | policy | violation_rate_mean | violation_rate_ci95 | slo_goodput_mean | slo_goodput_ci95 | top1_assignment_ratio_mean | top2_assignment_ratio_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| static | rr | 0.007885 | 0.000000 | 146.800000 | 0.000000 | 0.111286 | 0.222573 |
| static | greedy | 0.000000 | 0.000000 | 147.966667 | 0.000000 | 0.261545 | 0.523091 |
| static | uniform_random | 0.224713 | 0.012545 | 114.716667 | 1.856237 | 0.117797 | 0.232868 |
| static | ppo | 0.066839 | 0.007688 | 138.076667 | 1.137574 | 0.238725 | 0.424037 |
| network | rr | 0.010588 | 0.000000 | 146.400000 | 0.000000 | 0.111286 | 0.222573 |
| network | greedy | 0.000000 | 0.000000 | 147.966667 | 0.000000 | 0.266501 | 0.531201 |
| network | uniform_random | 0.232057 | 0.012286 | 113.630000 | 1.817974 | 0.117797 | 0.232868 |
| network | ppo | 0.071818 | 0.007847 | 137.340000 | 1.161084 | 0.239153 | 0.424825 |
| compute | rr | 0.039874 | 0.000000 | 142.066667 | 0.000000 | 0.111286 | 0.222573 |
| compute | greedy | 0.000000 | 0.000000 | 147.966667 | 0.000000 | 0.260419 | 0.497635 |
| compute | uniform_random | 0.260982 | 0.013467 | 109.350000 | 1.992623 | 0.117797 | 0.232868 |
| compute | ppo | 0.117301 | 0.012817 | 130.610000 | 1.896494 | 0.234264 | 0.418090 |

## Training-state distribution

| feature | samples | p10 | p50 | p90 | p95 | p99 |
| --- | --- | --- | --- | --- | --- | --- |
| network_delay | 102954.000000 | 0.005000 | 0.015000 | 0.030000 | 0.030000 | 0.050000 |
| committed_backlog | 308862.000000 | 0.000000 | 0.014612 | 0.077740 | 0.107429 | 0.235823 |
| slowdown_factor | 308862.000000 | 1.000000 | 1.000000 | 1.000000 | 1.500000 | 1.500000 |

## In-distribution sensitivity

| feature | low_value | low_probability | high_value | high_probability | probability_change | expected_decrease | practically_significant |
| --- | --- | --- | --- | --- | --- | --- | --- |
| committed_backlog | 0.000000 | 0.161333 | 0.107429 | 0.158436 | -0.002896 | True | False |
| network_delay | 0.015000 | 0.161333 | 0.035000 | 0.162686 | 0.001353 | False | False |
| slowdown_factor | 1.000000 | 0.161333 | 1.500000 | 0.165542 | 0.004210 | False | False |

## Disturbance behavior

| scenario | target | phase | mean_action_probability_mean | mean_action_probability_ci95 | assignment_ratio_mean | assignment_ratio_ci95 |
| --- | --- | --- | --- | --- | --- | --- |
| network | C2 | before | 0.293405 | 0.001745 | 0.295005 | 0.012910 |
| network | C2 | during | 0.293551 | 0.000554 | 0.294500 | 0.007349 |
| network | C2 | after | 0.293327 | 0.000743 | 0.287513 | 0.006825 |
| compute | N2 | before | 0.179655 | 0.001595 | 0.178322 | 0.007026 |
| compute | N3 | before | 0.053349 | 0.000951 | 0.055985 | 0.003947 |
| compute | N4 | before | 0.181593 | 0.001760 | 0.182564 | 0.009519 |
| compute | N2 | during | 0.162819 | 0.001081 | 0.170571 | 0.006243 |
| compute | N3 | during | 0.052858 | 0.000995 | 0.054929 | 0.005038 |
| compute | N4 | during | 0.187318 | 0.001022 | 0.186643 | 0.004309 |
| compute | N2 | after | 0.178953 | 0.000499 | 0.184075 | 0.005432 |
| compute | N3 | after | 0.052761 | 0.000278 | 0.055865 | 0.002430 |
| compute | N4 | after | 0.183099 | 0.000685 | 0.177856 | 0.006048 |

Network affected center `C2`: before 0.293405, during 0.293551, after
0.293327. Compute affected node `N4`: before 0.181593, during 0.187318, after 0.183099.

No PPO algorithm, reward, state, simulator, or architecture mechanism was changed. If the
verdict reports insufficient response, this experiment intentionally stops here.
