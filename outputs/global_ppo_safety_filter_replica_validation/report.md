# Global PPO + SLO-normalized backlog safety gate — cross-replica go/no-go

## Verdict

- `all_replicas_explosion_free = True`
- `max_queue_le_1.5x_greedy = True`
- `p99_le_1.25x_greedy = True`
- `goodput_gt_greedy = True`
- `violation_lt_greedy = True`
- `intervention_rate_lt_15pct = True`
- `GO = True`
- per-replica explosion-free: {"1": true, "2": true, "3": true}

**GO = True**

## Frozen protocol

- Threshold: `committed_backlog / task_slo >= 1.0` (`max_normalized_backlog = 1.0`).
- Fallback: lowest `BatchAwareGreedy` cost among safe candidates (no safe node ->
  full greedy). Existing `QueueLyapunovSafetyFilter`, unmodified.
- Scenario `combined`, arrival rate `260.0` tasks/s, warmup 5s / measurement 20s.
- Checkpoints: replica 1/2/3 from `global_ppo_training_horizon_scan` (Static-260 trained).
- 10 fresh environment seeds: `[150001, 150002, 150003, 150004, 150005, 150006, 150007, 150008, 150009, 150010]` (absent from every code
  constant / config / output in the repo).

```json
{
  "arrival_rate": 260.0,
  "checkpoints": {
    "1": "outputs\\global_ppo_training_horizon_scan\\replica_1_horizon_72.pt",
    "2": "outputs\\global_ppo_training_horizon_scan\\replica_2_horizon_72.pt",
    "3": "outputs\\global_ppo_training_horizon_scan\\replica_3_horizon_72.pt"
  },
  "fallback": "lowest_batch_aware_greedy_cost_safe_node",
  "fresh_environment_seeds": [
    150001,
    150002,
    150003,
    150004,
    150005,
    150006,
    150007,
    150008,
    150009,
    150010
  ],
  "go_nogo_criteria": {
    "goodput_degrade_limit": 0.05,
    "intervention_limit": 0.15,
    "p99_ratio_limit": 1.25,
    "queue_explosion_depth": 50.0,
    "queue_ratio_limit": 1.5,
    "second_level_p99_s": 1.0
  },
  "scenario": "combined",
  "threshold": 1.0
}
```

## Cross-replica pooled summary (3 replicas x 10 seeds = 30 samples/policy)

| policy | slo_goodput_mean | violation_rate_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_depth_mean | max_queue_depth_mean | intervention_rate_mean | max_normalized_backlog_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 222.815000 | 0.139437 | 0.141520 | 0.166676 | 1.050254 | 6.700000 | 0.000000 | 1.935581 |
| off | 245.478333 | 0.052144 | 0.142421 | 0.187307 | 0.730520 | 10.900000 | 0.042085 | 3.319064 |
| enforce | 244.240000 | 0.056918 | 0.140431 | 0.174662 | 0.736037 | 7.100000 | 0.046114 | 2.263823 |

## Per-replica summary

| replica | policy | slo_goodput_mean | violation_rate_mean | p99_e2e_mean | max_queue_depth_mean | intervention_rate_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | greedy | 222.815000 | 0.139437 | 0.166676 | 6.700000 | 0.000000 |
| 1 | off | 242.820000 | 0.062382 | 0.211782 | 16.300000 | 0.064005 |
| 1 | enforce | 244.080000 | 0.057528 | 0.171629 | 7.900000 | 0.058136 |
| 2 | greedy | 222.815000 | 0.139437 | 0.166676 | 6.700000 | 0.000000 |
| 2 | off | 245.060000 | 0.053733 | 0.176423 | 8.600000 | 0.037173 |
| 2 | enforce | 241.840000 | 0.066147 | 0.181558 | 7.200000 | 0.045211 |
| 3 | greedy | 222.815000 | 0.139437 | 0.166676 | 6.700000 | 0.000000 |
| 3 | off | 248.555000 | 0.040315 | 0.173716 | 7.800000 | 0.025077 |
| 3 | enforce | 246.800000 | 0.047078 | 0.170800 | 6.200000 | 0.034994 |

## Disaster / second-level tail counts (per seed, absolute markers)

- second-level P99 = `p99_e2e >= 1.0s`; queue explosion =
  `max_queue_depth >= 50.0`; disaster = either.

| replica | policy | seeds | second_level_p99_seeds | queue_explosion_seeds | disaster_seeds | worst_p99_s | worst_max_queue_depth |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | greedy | 10 | 0 | 0 | 0 | 0.190960 | 8.000000 |
| 1 | off | 10 | 0 | 0 | 0 | 0.327148 | 31.000000 |
| 1 | enforce | 10 | 0 | 0 | 0 | 0.192565 | 9.000000 |
| 2 | greedy | 10 | 0 | 0 | 0 | 0.190960 | 8.000000 |
| 2 | off | 10 | 0 | 0 | 0 | 0.186436 | 11.000000 |
| 2 | enforce | 10 | 0 | 0 | 0 | 0.192605 | 9.000000 |
| 3 | greedy | 10 | 0 | 0 | 0 | 0.190960 | 8.000000 |
| 3 | off | 10 | 0 | 0 | 0 | 0.200384 | 8.000000 |
| 3 | enforce | 10 | 0 | 0 | 0 | 0.198982 | 7.000000 |

## Enforce vs off (paired, per replica + pooled)

| replica | metric | mean_paired_difference | ci95 |
| --- | --- | --- | --- |
| 1.000000 | slo_goodput | 1.260000 | 1.584997 |
| 1.000000 | violation_rate | -0.004854 | 0.006133 |
| 1.000000 | p95_e2e | -0.008315 | 0.007206 |
| 1.000000 | p99_e2e | -0.040152 | 0.029320 |
| 1.000000 | mean_queue_wait | -0.001348 | 0.000992 |
| 1.000000 | mean_queue_depth | -0.038622 | 0.028471 |
| 1.000000 | max_queue_depth | -8.400000 | 3.877056 |
| 1.000000 | intervention_rate | -0.005869 | 0.007162 |
| 1.000000 | mean_continuous_intervention | 0.002730 | 0.118311 |
| 1.000000 | max_continuous_intervention | 1.000000 | 4.898099 |
| 1.000000 | positive_lyapunov_drift_ratio | 0.000477 | 0.002965 |
| 1.000000 | max_normalized_backlog | -2.247023 | 1.155171 |
| 1.000000 | over_threshold_decision_fraction | -0.055217 | 0.015173 |
| 1.000000 | mean_delta_L_chosen | 0.007848 | 0.004954 |
| 1.000000 | max_delta_L_chosen | 0.096559 | 0.058074 |
| 2.000000 | slo_goodput | -3.220000 | 1.990132 |
| 2.000000 | violation_rate | 0.012413 | 0.007676 |
| 2.000000 | p95_e2e | 0.004645 | 0.002667 |
| 2.000000 | p99_e2e | 0.005135 | 0.003270 |
| 2.000000 | mean_queue_wait | 0.001288 | 0.000768 |
| 2.000000 | mean_queue_depth | 0.036999 | 0.022000 |
| 2.000000 | max_queue_depth | -1.400000 | 0.839619 |
| 2.000000 | intervention_rate | 0.008038 | 0.005560 |
| 2.000000 | mean_continuous_intervention | 0.163336 | 0.108499 |
| 2.000000 | max_continuous_intervention | 0.600000 | 1.076927 |
| 2.000000 | positive_lyapunov_drift_ratio | -0.000913 | 0.002843 |
| 2.000000 | max_normalized_backlog | -0.249821 | 0.279449 |
| 2.000000 | over_threshold_decision_fraction | 0.011658 | 0.007587 |
| 2.000000 | mean_delta_L_chosen | 0.003732 | 0.002142 |
| 2.000000 | max_delta_L_chosen | 0.066309 | 0.047304 |
| 3.000000 | slo_goodput | -1.755000 | 1.854323 |
| 3.000000 | violation_rate | 0.006763 | 0.007171 |
| 3.000000 | p95_e2e | -0.002299 | 0.001645 |
| 3.000000 | p99_e2e | -0.002917 | 0.005442 |
| 3.000000 | mean_queue_wait | 0.000649 | 0.000769 |
| 3.000000 | mean_queue_depth | 0.018173 | 0.022257 |
| 3.000000 | max_queue_depth | -1.600000 | 0.369383 |
| 3.000000 | intervention_rate | 0.009917 | 0.005889 |
| 3.000000 | mean_continuous_intervention | 0.128969 | 0.043310 |
| 3.000000 | max_continuous_intervention | 1.600000 | 0.965591 |
| 3.000000 | positive_lyapunov_drift_ratio | -0.000525 | 0.002763 |
| 3.000000 | max_normalized_backlog | -0.668878 | 0.229276 |
| 3.000000 | over_threshold_decision_fraction | -0.011544 | 0.013101 |
| 3.000000 | mean_delta_L_chosen | 0.004823 | 0.002613 |
| 3.000000 | max_delta_L_chosen | 0.097998 | 0.064186 |
| nan | slo_goodput | -1.238333 | 1.280255 |
| nan | violation_rate | 0.004774 | 0.004942 |
| nan | p95_e2e | -0.001990 | 0.003367 |
| nan | p99_e2e | -0.012645 | 0.012718 |
| nan | mean_queue_wait | 0.000197 | 0.000668 |
| nan | mean_queue_depth | 0.005517 | 0.019169 |
| nan | max_queue_depth | -3.800000 | 1.873473 |
| nan | intervention_rate | 0.004029 | 0.004565 |
| nan | mean_continuous_intervention | 0.098345 | 0.060837 |
| nan | max_continuous_intervention | 1.066667 | 1.651694 |
| nan | positive_lyapunov_drift_ratio | -0.000320 | 0.001611 |
| nan | max_normalized_backlog | -1.055240 | 0.531059 |
| nan | over_threshold_decision_fraction | -0.018368 | 0.013533 |
| nan | mean_delta_L_chosen | 0.005467 | 0.002063 |
| nan | max_delta_L_chosen | 0.086955 | 0.032314 |

## Enforce vs greedy (paired, per replica + pooled)

| replica | metric | mean_paired_difference | ci95 |
| --- | --- | --- | --- |
| 1.000000 | slo_goodput | 21.265000 | 7.147229 |
| 1.000000 | violation_rate | -0.081908 | 0.027262 |
| 1.000000 | p95_e2e | -0.001900 | 0.005815 |
| 1.000000 | p99_e2e | 0.004953 | 0.007174 |
| 1.000000 | mean_queue_wait | -0.011694 | 0.002051 |
| 1.000000 | mean_queue_depth | -0.336962 | 0.060736 |
| 1.000000 | max_queue_depth | 1.200000 | 0.564242 |
| 1.000000 | intervention_rate | 0.058136 | 0.018922 |
| 1.000000 | mean_continuous_intervention | 1.650535 | 0.138568 |
| 1.000000 | max_continuous_intervention | 9.700000 | 4.422967 |
| 1.000000 | positive_lyapunov_drift_ratio | -0.039991 | 0.004613 |
| 1.000000 | max_normalized_backlog | 0.331370 | 0.092026 |
| 1.000000 | over_threshold_decision_fraction | 0.095051 | 0.016615 |
| 1.000000 | mean_delta_L_chosen | nan | nan |
| 1.000000 | max_delta_L_chosen | nan | nan |
| 2.000000 | slo_goodput | 19.025000 | 5.481514 |
| 2.000000 | violation_rate | -0.073290 | 0.020823 |
| 2.000000 | p95_e2e | 0.001372 | 0.004315 |
| 2.000000 | p99_e2e | 0.014882 | 0.006890 |
| 2.000000 | mean_queue_wait | -0.009796 | 0.001432 |
| 2.000000 | mean_queue_depth | -0.282490 | 0.043141 |
| 2.000000 | max_queue_depth | 0.500000 | 0.607894 |
| 2.000000 | intervention_rate | 0.045211 | 0.019771 |
| 2.000000 | mean_continuous_intervention | 1.568923 | 0.189624 |
| 2.000000 | max_continuous_intervention | 7.600000 | 2.084097 |
| 2.000000 | positive_lyapunov_drift_ratio | -0.040143 | 0.004546 |
| 2.000000 | max_normalized_backlog | 0.369650 | 0.183262 |
| 2.000000 | over_threshold_decision_fraction | 0.092983 | 0.020072 |
| 2.000000 | mean_delta_L_chosen | nan | nan |
| 2.000000 | max_delta_L_chosen | nan | nan |
| 3.000000 | slo_goodput | 23.985000 | 8.421678 |
| 3.000000 | violation_rate | -0.092359 | 0.032128 |
| 3.000000 | p95_e2e | -0.002740 | 0.007016 |
| 3.000000 | p99_e2e | 0.004124 | 0.010929 |
| 3.000000 | mean_queue_wait | -0.011191 | 0.002545 |
| 3.000000 | mean_queue_depth | -0.323200 | 0.075414 |
| 3.000000 | max_queue_depth | -0.500000 | 0.607894 |
| 3.000000 | intervention_rate | 0.034994 | 0.011645 |
| 3.000000 | mean_continuous_intervention | 1.329141 | 0.068766 |
| 3.000000 | max_continuous_intervention | 5.300000 | 1.170523 |
| 3.000000 | positive_lyapunov_drift_ratio | -0.012134 | 0.003629 |
| 3.000000 | max_normalized_backlog | 0.283706 | 0.124760 |
| 3.000000 | over_threshold_decision_fraction | 0.210522 | 0.020480 |
| 3.000000 | mean_delta_L_chosen | nan | nan |
| 3.000000 | max_delta_L_chosen | nan | nan |
| nan | slo_goodput | 21.425000 | 4.056535 |
| nan | violation_rate | -0.082519 | 0.015468 |
| nan | p95_e2e | -0.001089 | 0.003327 |
| nan | p99_e2e | 0.007986 | 0.005177 |
| nan | mean_queue_wait | -0.010894 | 0.001196 |
| nan | mean_queue_depth | -0.314217 | 0.035452 |
| nan | max_queue_depth | 0.400000 | 0.441878 |
| nan | intervention_rate | 0.046114 | 0.010360 |
| nan | mean_continuous_intervention | 1.516200 | 0.097355 |
| nan | max_continuous_intervention | 7.533333 | 1.784509 |
| nan | positive_lyapunov_drift_ratio | -0.030756 | 0.006024 |
| nan | max_normalized_backlog | 0.328242 | 0.078604 |
| nan | over_threshold_decision_fraction | 0.132852 | 0.025415 |
| nan | mean_delta_L_chosen | nan | nan |
| nan | max_delta_L_chosen | nan | nan |

## Stable-PPO goodput degradation from the gate

Fraction = (off_goodput - enforce_goodput) / off_goodput; positive = gate reduced
goodput. `exceeds_5pct_degradation` flags a >5% loss.

| replica | off_goodput_mean | enforce_goodput_mean | goodput_degradation_fraction | exceeds_5pct_degradation |
| --- | --- | --- | --- | --- |
| 1 | 242.820000 | 244.080000 | -0.005189 | False |
| 2 | 245.060000 | 241.840000 | 0.013140 | False |
| 3 | 248.555000 | 246.800000 | 0.007061 | False |
| aggregate | 245.478333 | 244.240000 | 0.005045 | False |

## Questions

1. **Per-checkpoint x seed full metrics** -> `per_checkpoint_seed_runs.csv`.
2. **Per-replica paired 95% CI** -> `paired_enforce_vs_off_by_replica.csv`,
   `paired_enforce_vs_greedy_by_replica.csv`.
3. **Cross-replica summary** -> `cross_replica_summary.csv`.
4. **Second-level P99 / max queue over-limit / disaster seed count** -> `disaster_counts.csv`
   (also in table above).
5. **Intervention rate** (enforce) = 0.0461 pooled,
   off would-be-dangerous rate = 0.0421.
6. **Enforce differences** vs off (goodput -1.238,
   p99 -0.0126s) and vs greedy (goodput
   +21.425, p99
   +0.0080s).
7. **Stable-PPO goodput degradation** = 0.5045%
   (>5% threshold flagged in table above).

## Stop

No PPO retraining, no checkpoint rewrite, no reward/observation/weight/
network-structure/Local-Controller/safety-gate change. Only inference-time
routing interception at a single frozen threshold, evaluated on fresh seeds.
