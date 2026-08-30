# Global PPO Training Horizon / Update Sufficiency Scan

## Verdict

- `TRAINING_HORIZON_INSUFFICIENT = False`
- `OPTIMIZATION_PLATEAU_REACHED = False`
- `LONGER_TRAINING_DESTABILIZES_POLICY = False`
- `NETWORK_SENSITIVITY_IMPROVES_WITH_TRAINING = False`
- `BATCH_SENSITIVITY_IMPROVES_WITH_TRAINING = True`
- `GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE = False`
- `GLOBAL_PPO_STATIC260_AFTER_LONGER_TRAINING = FAIL`
- `NEXT_RECOMMENDED_DIRECTION = FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`

Three independent replicas were run (`SINGLE_REPLICA_DIAGNOSTIC=False`). Each replica followed one
continuous 0→72 trajectory and saved fixed checkpoints at 24/48/72. Best-validation-so-far files
are auxiliary only. Frozen PPO config loaded from the prior checkpoint:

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

## A-D. Validation, performance, and specialization trend

| horizon | replicas | validation_episodic_return_mean | validation_slo_goodput_mean | validation_violation_rate_mean | validation_p99_e2e_mean | normalized_entropy_mean | max_action_probability_mean_mean | max_node_assignment_fraction_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | 3 | -489.760544 | 225.388889 | 0.144097 | 0.218120 | 0.919165 | 0.228742 | 0.179336 |
| 48 | 3 | -265.887169 | 250.611111 | 0.048317 | 0.176115 | 0.733518 | 0.398160 | 0.205983 |
| 72 | 3 | -167.869470 | 260.763889 | 0.009756 | 0.151969 | 0.619548 | 0.484375 | 0.203858 |

A. Validation return improves monotonically: **True**.
B. Development goodput improves monotonically: **True**.
C. Violation and P99 both decline monotonically: **True**.
D. Normalized entropy declines and max action probability rises, while performance also improves;
therefore the specialization change is meaningful rather than entropy-only.

## E. Collapse and update stability

Maximum node assignment fraction across all fixed checkpoints was **22.27%**; no node
collapse occurred. Maximum horizon-window mean KL was 0.00683, and maximum clip fraction was
8.25%; longer training did not destabilize PPO.

## F-I. Queue, Network, and Batch sensitivity

Synthetic mean Delta P(target):

| horizon | A_network | B_queue | D_batch |
| --- | --- | --- | --- |
| 24 | -0.000136 | -0.072758 | 0.025798 |
| 48 | -0.017104 | -0.108550 | 0.351156 |
| 72 | 0.163274 | -0.111080 | 0.522114 |

In-distribution mean Delta P(target), averaged across the three replicas:

| horizon | batch | network | queue |
| --- | --- | --- | --- |
| 24 | 0.016562 | -0.000990 | -0.032975 |
| 48 | 0.223212 | -0.012836 | -0.079204 |
| 72 | 0.321079 | 0.016599 | -0.132362 |

F. Queue remains strongly correct at 72: **True**.
G. Network sensitivity improves with training: **False**. It improves at 48 but reverses
at 72 on average; in-distribution 72 results are correct for only one of three replicas.
H. Batch sensitivity improves strongly: **True**; all three replicas are positive at 72
in both synthetic and real-state probes.
I. Synthetic and in-distribution probes agree on Queue and Batch, and agree that Network is not
reliably used at 72. The resulting policy is queue+Batch dominant, not fully multidimensional.

## J-L. Has 72 converged, and should budget simply be increased?

| policy | horizon | runs | replicas | slo_goodput_mean | slo_goodput_ci95 | violation_rate_mean | violation_rate_ci95 | p99_e2e_mean | p99_e2e_ci95 | mean_queue_wait_mean | mean_queue_depth_mean | max_queue_depth_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uniform_random | nan | 5 | 0 | 111.925000 | 1.662754 | 0.568429 | 0.013705 | 2.502453 | 0.791337 | 0.562952 | 13.919496 | 65.800000 |
| original_greedy | nan | 5 | 0 | 244.750000 | 6.554380 | 0.056323 | 0.034724 | 0.139193 | 0.014665 | 0.031989 | 0.926261 | 5.800000 |
| batch_aware_greedy | nan | 5 | 0 | 248.200000 | 4.826313 | 0.043187 | 0.025133 | 0.132138 | 0.009850 | 0.029854 | 0.864379 | 5.400000 |
| ppo | 24.000000 | 15 | 3 | 223.725000 | 4.528901 | 0.137513 | 0.019515 | 0.212204 | 0.035615 | 0.039217 | 1.135853 | 10.266667 |
| ppo | 48.000000 | 15 | 3 | 247.083333 | 4.352699 | 0.047812 | 0.013936 | 0.174719 | 0.009798 | 0.028795 | 0.830868 | 9.733333 |
| ppo | 72.000000 | 15 | 3 | 256.900000 | 3.842392 | 0.010194 | 0.003838 | 0.150685 | 0.005854 | 0.020696 | 0.598159 | 7.933333 |

| horizon | goodput_gap_closure | violation_gap_closure | p99_gap_closure |
| --- | --- | --- | --- |
| 24 | 0.820400 | 0.820415 | 0.966221 |
| 48 | 0.991806 | 0.991196 | 0.982035 |
| 72 | 1.063841 | 1.062815 | 0.992175 |

J. Aggregate performance has not plateaued: 48→72 adds
9.817 tasks/s goodput and
reduces violation by 3.76%.
K. There is evidence that more training improves aggregate performance, but not evidence that it
repairs Network awareness. Blindly extending to 144/288 is therefore not justified by the full
success definition.
L. This is a mixed outcome: neither a scalar-performance plateau nor Case-A training insufficiency.
The remaining failure is closer to PPO optimization/feature-use imbalance—especially Network—than
to insufficient horizon alone. Hence `FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`.

## Stop

Only Static-260 and the frozen lower_entropy_plus_lr configuration were used. No combined,
280/300/320, formal frozen-test, MSL, Local PPO, entropy/LR tuning, architecture, observation,
reward, workload, topology, SLO, or simulator change was performed. No next stage was started.
