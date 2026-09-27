# Frozen PPO + Queue/Lyapunov Safety Filter — Combined-260

## Verdict

- `FILTER_REDUCES_P99 = True`
- `FILTER_REDUCES_MAX_QUEUE = True`
- `ENFORCE_JUST_MIMICS_GREEDY = False`
- `PPO_GOODPUT_GAIN_SURVIVES_FILTER = False`
- `CONSECUTIVE_MISROUTING_POSITIVE_FEEDBACK_SUPPORTED = True`

Frozen checkpoint: `outputs\global_ppo_gradient_clipping_isolation\joint_clip_current_replica_3_horizon_72.pt`. No PPO retraining, no checkpoint
modification, no reward/observation/weight change. The filter only intercepts
routing actions at inference time.

```json
{
  "bootstrap_margin_s": 1.0,
  "clip_range": 0.2,
  "entropy_coef": 0.0025,
  "gae_lambda": 0.95,
  "gae_time_unit_s": 1.0,
  "hidden_sizes": [
    128,
    128
  ],
  "learning_rate": 0.0006,
  "max_grad_norm": 0.5,
  "minibatch_size": 256,
  "rho": 1.0,
  "rollout_duration_s": 8.0,
  "train_rollouts": 24,
  "train_seed_start": 20001,
  "update_epochs": 6,
  "value_coef": 0.5
}
```

## Methodology

- Scenario: `combined`, rate `260` tasks/s, warmup 5.0s / measurement
  20.0s, disturbance window [8.0, 16.0].
- Lyapunov: `L(s) = 0.5 * sum_i (committed_backlog_i / slo_s)^2`; one-step drift
  `delta_L(a) = nb_a*(t1_a/slo) + 0.5*(t1_a/slo)^2`. `committed_backlog` is in
  seconds, so `normalized_backlog` is SLO-windows of committed drain time.
- Fallback: PPO safe -> execute PPO; unsafe -> lowest-greedy-cost safe candidate;
  no safe candidate -> full greedy.
- Threshold scan seeds [73001, 73002, 73003, 73004, 73005]; paired ablation seeds [73006, 73007, 73008, 73009, 73010];
  held-out final seeds [100001, 100002, 100003, 100004, 100005, 100006, 100007, 100008, 100009, 100010]. Operating threshold = `medium`
  (declared a priori as the 1-SLO-window boundary).

## Threshold scan (development seeds)

| threshold | p99_e2e_mean | slo_goodput_mean | intervention_rate_mean | max_normalized_backlog_mean |
| --- | --- | --- | --- | --- |
| 0.500000 | 0.158484 | 236.280000 | 0.476083 | 1.857429 |
| 1.000000 | 0.189443 | 238.620000 | 0.056603 | 2.317803 |
| 2.000000 | 0.212039 | 230.310000 | 0.012657 | 3.624276 |

## Paired ablation (development seeds)

| policy | slo_goodput_mean | violation_rate_mean | p99_e2e_mean | mean_queue_depth_mean | max_queue_depth_mean | intervention_rate_mean | positive_lyapunov_drift_ratio_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 225.540000 | 0.132016 | 0.162705 | 1.017697 | 6.600000 | 0.000000 | 0.553768 |
| off | 173.120000 | 0.334250 | 6.292190 | 24.904188 | 324.600000 | 0.315300 | 0.468856 |
| observe | 173.120000 | 0.334250 | 6.292190 | 24.904188 | 324.600000 | 0.315300 | 0.468856 |
| enforce | 239.260000 | 0.079344 | 0.188012 | 0.918717 | 6.800000 | 0.067898 | 0.524043 |

## Held-out final evaluation

| policy | slo_goodput_mean | violation_rate_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_depth_mean | max_queue_depth_mean | intervention_rate_mean | max_continuous_intervention_mean | positive_lyapunov_drift_ratio_mean | max_normalized_backlog_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| greedy | 224.555000 | 0.139853 | 0.140612 | 0.168888 | 1.075985 | 6.900000 | 0.000000 | 0.000000 | 0.548748 | 2.029680 |
| off | 193.825000 | 0.257581 | 5.424611 | 6.281288 | 17.691023 | 305.200000 | 0.244164 | 8.700000 | 0.459650 | 73.795760 |
| observe | 193.825000 | 0.257581 | 5.424611 | 6.281288 | 17.691023 | 305.200000 | 0.244164 | 8.700000 | 0.459650 | 73.795760 |
| enforce | 239.100000 | 0.084322 | 0.149109 | 0.190443 | 0.945870 | 6.600000 | 0.067921 | 7.200000 | 0.522262 | 2.343806 |

## Paired enforce-vs-off differences (final seeds)

| metric | mean_paired_difference | ci95 |
| --- | --- | --- |
| slo_goodput | 45.275000 | 13.558025 |
| violation_rate | -0.173259 | 0.051635 |
| p95_e2e | -5.275502 | 2.280295 |
| p99_e2e | -6.090845 | 2.436208 |
| mean_queue_wait | -0.811541 | 0.390853 |
| mean_queue_depth | -16.745153 | 7.764316 |
| max_queue_depth | -298.600000 | 115.966180 |
| intervention_rate | -0.176244 | 0.049364 |
| mean_continuous_intervention | -0.017996 | 0.197063 |
| max_continuous_intervention | -1.500000 | 3.833554 |
| positive_lyapunov_drift_ratio | 0.062612 | 0.021667 |
| max_normalized_backlog | -71.451954 | 28.137360 |
| over_threshold_decision_fraction | -0.363266 | 0.075336 |
| mean_delta_L_chosen | 0.022408 | 0.010260 |
| max_delta_L_chosen | 0.187266 | 0.076340 |

## Questions

1. **Does the filter reduce P99 / max queue?** P99 reduction vs off = +6.090845s,
   max-queue reduction = +298.600 tasks. `FILTER_REDUCES_P99=True`.
2. **Is enforce just falling back to greedy?** Intervention rate = 0.0679;
   goodput gap vs greedy = +14.545000, P99 gap = +0.021555s.
   `ENFORCE_JUST_MIMICS_GREEDY=False`.
3. **Which states trigger mis-routing?** 279 intervened decisions:
   PPO routed into a node with mean normalized backlog 1.1538 (SLO-windows) vs the
   safe greedy fallback at 0.3793; mean PPO confidence on the dangerous node = 0.3133.
   Most-over-routed nodes: [{'ppo_node': 'N1', 'interventions': 151}, {'ppo_node': 'N2', 'interventions': 46}, {'ppo_node': 'N7', 'interventions': 40}].
4. **What PPO gains survive?** Off goodput vs greedy = -30.730000,
   enforce goodput vs greedy = +14.545000.
   `PPO_GOODPUT_GAIN_SURVIVES_FILTER=False`.
5. **Consecutive-mis-routing -> queue positive feedback?** Enforce drift ratio 0.5223
   vs off 0.4597; supported: `True`.

## Stop

No PPO retraining, no checkpoint rewrite, no reward/observation/weight/local-controller
change. Only inference-time routing interception, plus threshold interpretation.
