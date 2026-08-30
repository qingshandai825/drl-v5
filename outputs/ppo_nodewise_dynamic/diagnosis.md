# Node-wise PPO Dynamic Diagnosis

## Verdict

**RELIABLE DYNAMIC RESPONSE ESTABLISHED - stop without new mechanisms.**

- A. Node-wise PPO remains non-collapsed: **True**.
- B. Backlog sensitivity is materially stronger than flat PPO: **True**.
- C. Affected-center probability decreases during network disturbance: **True**.
- D. Affected-node probability decreases during slowdown: **True**.
- E. Probabilities recover after disturbances: **True**.
- F. Dynamic violation and tail-latency changes are reported below.

Only the Actor representation changed. Reward, Critic architecture, PPO update,
continuous-time GAE, rollout/bootstrap, stochastic sampling, hyperparameters, state,
normalization, simulator, traces, and seeds remain unchanged.

## Flat PPO vs node-wise PPO

| scenario | metric | flat_ppo | nodewise_ppo | nodewise_minus_flat |
| --- | --- | --- | --- | --- |
| static | violation_rate | 0.066839 | 0.005632 | -0.061207 |
| static | p95_e2e | 0.132493 | 0.090338 | -0.042156 |
| static | p99_e2e | 0.197004 | 0.128741 | -0.068263 |
| static | mean_queue_wait | 0.023028 | 0.008796 | -0.014232 |
| static | top1_assignment_ratio | 0.238725 | 0.223924 | -0.014801 |
| static | top2_assignment_ratio | 0.424037 | 0.443996 | 0.019959 |
| network | violation_rate | 0.071818 | 0.006488 | -0.065330 |
| network | p95_e2e | 0.134216 | 0.095223 | -0.038993 |
| network | p99_e2e | 0.198106 | 0.131102 | -0.067004 |
| network | mean_queue_wait | 0.023141 | 0.009389 | -0.013752 |
| network | top1_assignment_ratio | 0.239153 | 0.232395 | -0.006758 |
| network | top2_assignment_ratio | 0.424825 | 0.460802 | 0.035977 |
| compute | violation_rate | 0.117301 | 0.009642 | -0.107659 |
| compute | p95_e2e | 0.180508 | 0.097553 | -0.082954 |
| compute | p99_e2e | 0.301400 | 0.133542 | -0.167857 |
| compute | mean_queue_wait | 0.032186 | 0.010101 | -0.022085 |
| compute | top1_assignment_ratio | 0.234264 | 0.233161 | -0.001104 |
| compute | top2_assignment_ratio | 0.418090 | 0.438747 | 0.020658 |

## State sensitivity

| feature | flat_probability_change | nodewise_probability_change | absolute_response_gain |
| --- | --- | --- | --- |
| committed_backlog | -0.002896 | -0.061359 | 0.058462 |
| network_delay | 0.001353 | -0.043412 | 0.042058 |
| slowdown_factor | 0.004210 | -0.053469 | 0.049260 |

## Real disturbance response

- Network center C2: before 0.287978, during 0.195102, after 0.291953.
- Compute affected-node mean (N2, N3, N4): before
  0.153876, during 0.118336, after
  0.155403.

## Node-wise stochastic PPO aggregate

| scenario | violation_rate_mean | slo_goodput_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_wait_mean | top1_assignment_ratio_mean | top2_assignment_ratio_mean | policy_entropy_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 0.005632 | 147.133333 | 0.090338 | 0.128741 | 0.008796 | 0.223924 | 0.443996 | 1.798477 |
| network | 0.006488 | 147.006667 | 0.095223 | 0.131102 | 0.009389 | 0.232395 | 0.460802 | 1.790202 |
| compute | 0.009642 | 146.540000 | 0.097553 | 0.133542 | 0.010101 | 0.233161 | 0.438747 | 1.802206 |

This experiment stops here and does not add or tune another mechanism.
